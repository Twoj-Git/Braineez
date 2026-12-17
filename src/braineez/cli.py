#!/usr/bin/env python3
"""I/O front-end for the PET/CT brain segmentation tool.

Every scan is a (PET, CT) pair. Pairs can be given as:
  --pet P [P ...] --ct C [C ...]   paired by sorted order (counts must match)
  --input PET CT [-i PET CT ...]   explicit pairs
  --list FILE                      one "pet,ct" pair per line (comma or tab separated)

Each PET / CT is a NIfTI file or a DICOM series folder. With --pet/--ct a folder
may also be a root that is scanned recursively.
The actual work is delegated to BrainSegmentor.BrainSegmentor via `process_job`.
"""
from __future__ import annotations
import os
os.environ["MKL_THREADING_LAYER"] = "GNU"
import argparse
import csv
import hashlib
import json
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (BarColumn, MofNCompleteColumn, Progress,
                           SpinnerColumn, TaskProgressColumn, TextColumn,
                           TimeElapsedColumn, TimeRemainingColumn)
from rich.table import Table

console = Console()
log = logging.getLogger("brainseg")

RESULT_FILE = "result.json"
SUMMARY_COLUMNS = ["ID", "PET_PATH", "CT_PATH", "QC_STATUS", "QC_SOURCE", "QC_FLAGS",
                   "QC_BRAIN", "BRAIN_CROPPED", "BRAIN_VOLUME",
                   "SUV_MEAN_BRAIN","ERROR"]



# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Job:
    id: str
    pet: str        # NIfTI file, or DICOM series directory
    ct: str         # NIfTI file, or DICOM series directory
    pet_kind: str   # "nifti" | "dicom"
    ct_kind: str    # "nifti" | "dicom"


def _is_nifti(name: str) -> bool:
    n = name.lower()
    return n.endswith(".nii") or n.endswith(".nii.gz")


def _is_dicom_file(p: Path) -> bool:
    suffix = p.suffix.lower()
    if suffix in {".dcm", ".ima"}:
        return True
    if suffix == "":  # many exports have no extension -> sniff the DICM magic
        try:
            with open(p, "rb") as f:
                f.seek(128)
                return f.read(4) == b"DICM"
        except OSError:
            return False
    return False


def _inside(path: Path, parent: Path | None) -> bool:
    if parent is None:
        return False
    try:
        path.resolve().relative_to(parent)
        return True
    except ValueError:
        return False


def _scan_dir(root: Path, exclude: Path | None) -> Iterator[tuple[Path, str]]:
    """Yield (path, kind). A directory directly containing DICOM files = one series."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        d = Path(dirpath)
        if _inside(d, exclude):
            dirnames[:] = []
            continue
        dirnames.sort()
        files = sorted(filenames)
        for f in files:
            if _is_nifti(f):
                yield d / f, "nifti"
        if any(_is_dicom_file(d / f) for f in files):
            yield d, "dicom"


def _strip_ext(name: str) -> str:
    for ext in (".nii.gz", ".nii"):
        if name.lower().endswith(ext):
            return name[: -len(ext)]
    return name


def _resolve_one(item: str, exclude: Path | None) -> tuple[Path, str]:
    """One explicit image (file or series folder) -> (path, kind). Raises ValueError."""
    p = Path(item).expanduser()
    if not p.exists():
        raise ValueError(f"does not exist: {p}")
    p = p.resolve()
    if p.is_dir():
        found = list(_scan_dir(p, exclude))
        if len(found) != 1:
            raise ValueError(f"expected exactly 1 NIfTI/DICOM series in {p}, found {len(found)}")
        return found[0][0].resolve(), found[0][1]
    if _is_nifti(p.name):
        return p, "nifti"
    if _is_dicom_file(p):
        return p.parent, "dicom"  # single DICOM file -> its series folder
    raise ValueError(f"unsupported file type: {p}")


def _resolve_many(items: Iterable[str], exclude: Path | None) -> list[tuple[Path, str]]:
    """Files / series folders / root folders -> sorted, de-duplicated [(path, kind)]."""
    found: dict[Path, str] = {}
    for item in items:
        p = Path(item).expanduser()
        if not p.exists():
            log.warning("Input does not exist, skipped: %s", p)
            continue
        p = p.resolve()
        if p.is_dir():
            for path, kind in _scan_dir(p, exclude):
                found[path.resolve()] = kind
        elif _is_nifti(p.name):
            found[p] = "nifti"
        elif _is_dicom_file(p):
            found[p.parent] = "dicom"
        else:
            log.warning("Unsupported file type, skipped: %s", p)
    return sorted(found.items())


def _valid_id(s: str) -> bool:
    """IDs become output folder names: no path separators, no '.'/'..'."""
    return s not in {".", ".."} and not any(c in s for c in "/\\")


def _read_list_pairs(list_file: str) -> list[tuple[str, str, str | None]]:
    """Lines of 'pet,ct' or 'pet,ct,id' (comma or tab separated). '#' starts a comment."""
    entries = []
    with open(list_file) as f:
        for n, ln in enumerate(f, 1):
            ln = ln.strip()
            if not ln or ln.startswith("#"):
                continue
            raw = ln.split("\t") if "\t" in ln else ln.split(",")
            parts = [s.strip().strip('"\'') for s in raw]
            while parts and not parts[-1]:  # tolerate trailing separators
                parts.pop()
            if len(parts) not in (2, 3) or not all(parts):
                log.warning("%s line %d: expected 'pet,ct' or 'pet,ct,id' -> skipped", list_file, n)
                continue
            if len(parts) == 3 and not _valid_id(parts[2]):
                log.warning("%s line %d: invalid ID %r (no '/' or '\\' allowed) -> skipped",
                            list_file, n, parts[2])
                continue
            entries.append((parts[0], parts[1], parts[2] if len(parts) == 3 else None))
    return entries


def discover(pet_args: list[str], ct_args: list[str], pair_args: list[list[str]],
             list_file: str | None, exclude: Path | None) -> list[Job]:
    """Resolve every accepted input form into a flat, de-duplicated list of PET/CT jobs."""
    pairs: dict[tuple[Path, Path], tuple[str, str]] = {}  # (pet, ct) -> (pet_kind, ct_kind)
    custom_ids: dict[tuple[Path, Path], str] = {}         # (pet, ct) -> user-given ID (list mode)

    # 1) --pet / --ct : pair by sorted order
    if pet_args or ct_args:
        pets = _resolve_many(pet_args, exclude)
        cts = _resolve_many(ct_args, exclude)
        if len(pets) != len(cts):
            raise ValueError(f"--pet resolved to {len(pets)} image(s) but --ct to {len(cts)}; "
                             "counts must match (paired by sorted order). Use --input/--list for explicit pairs.")
        for (pp, pk), (cp, ck) in zip(pets, cts):
            log.info("Paired  PET %s  <->  CT %s", pp.name, cp.name)
            pairs[(pp, cp)] = (pk, ck)

    # 2) --input PET CT ... and 3) --list (optionally with a custom ID)
    explicit: list[tuple[str, str, str | None]] = [(p[0], p[1], None) for p in (pair_args or [])]
    if list_file:
        explicit += _read_list_pairs(list_file)
    for pet_s, ct_s, cid in explicit:
        try:
            pp, pk = _resolve_one(pet_s, exclude)
            cp, ck = _resolve_one(ct_s, exclude)
        except ValueError as e:
            log.warning("Pair skipped (%s | %s): %s", pet_s, ct_s, e)
            continue
        pairs[(pp, cp)] = (pk, ck)
        if cid is not None:
            if custom_ids.setdefault((pp, cp), cid) != cid:
                log.warning("Pair %s | %s listed with several IDs; keeping %r", pp.name, cp.name,
                            custom_ids[(pp, cp)])

    # Custom IDs must be unique, otherwise two scans would write into the same folder
    seen: dict[str, tuple[Path, Path]] = {}
    for key, cid in custom_ids.items():
        if cid in seen:
            raise ValueError(f"ID {cid!r} is assigned to more than one PET/CT pair "
                             f"({seen[cid][0].name} and {key[0].name})")
        seen[cid] = key

    # Readable, unique IDs from the PET name (hash suffix only on collision)
    def base(pp: Path, pk: str) -> str:
        return _strip_ext(pp.name) if pk == "nifti" else pp.name

    counts: dict[str, int] = {}
    for key, (pk, _) in pairs.items():
        if key not in custom_ids:
            b = base(key[0], pk)
            counts[b] = counts.get(b, 0) + 1
    reserved = set(custom_ids.values())  # auto IDs must not steal a user-given ID

    jobs = []
    for (pp, cp), (pk, ck) in sorted(pairs.items()):
        jid = custom_ids.get((pp, cp))
        if jid is None:
            jid = base(pp, pk)
            if counts[jid] > 1 or jid in reserved:
                jid = f"{jid}_{hashlib.sha1(f'{pp}|{cp}'.encode()).hexdigest()[:6]}"
        jobs.append(Job(id=jid, pet=str(pp), ct=str(cp), pet_kind=pk, ct_kind=ck))
    return jobs

# --------------------------------------------------------------------------- #
# Resume bookkeeping
# --------------------------------------------------------------------------- #
def params_hash(params: dict) -> str:
    return hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]


def _result_path(out_root: Path, job_id: str) -> Path:
    return out_root / job_id / RESULT_FILE


def _write_result(out_root: Path, job_id: str, record: dict) -> None:
    path = _result_path(out_root, job_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, default=str))
    os.replace(tmp, path)  # atomic: a killed run never leaves a half-written marker


def _read_result(out_root: Path, job_id: str) -> dict | None:
    try:
        return json.loads(_result_path(out_root, job_id).read_text())
    except (OSError, json.JSONDecodeError):
        return None


def is_done(out_root: Path, job: Job, phash: str) -> bool:
    """Done = succeeded earlier with the same parameters AND the same PET/CT pair.
    Failures are retried."""
    rec = _read_result(out_root, job.id)
    return bool(rec and rec.get("status") == "done"
                and rec.get("params_hash") == phash
                and rec.get("PET_PATH") == job.pet
                and rec.get("CT_PATH") == job.ct)


# --------------------------------------------------------------------------- #
# Worker (runs in a child process)
# --------------------------------------------------------------------------- #
def _init_worker(threads: int) -> None:
    # Avoid N workers x all-cores BLAS/OpenMP oversubscription.
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(threads)


def process_job(job: Job, out_root: str, params: dict, phash: str) -> dict:
    t0 = time.time()
    scan_out = Path(out_root) / job.id
    scan_out.mkdir(parents=True, exist_ok=True)
    try:
        from braineez.BrainSegmentor import BrainSegmentor  # lazy: keeps parent light

        ns = argparse.Namespace(
            input=(job.pet, job.ct),  # BrainSegmentor unpacks: PET, CT = args.input
            out=str(scan_out),
            viz_path=str(scan_out),
            **params,
        )
        radiomics = BrainSegmentor(ns)  # big arrays dropped here, never pickled back
        record = dict(radiomics)
        record.setdefault("ID", job.id)
        record.setdefault("PET_PATH", job.pet)
        record.setdefault("CT_PATH", job.ct)
        status = "failed" if record.get("ERROR") else "done"
    except Exception:
        record = {"ID": job.id, "PET_PATH": job.pet, "CT_PATH": job.ct,
                  "ERROR": traceback.format_exc(limit=5)}
        status = "failed"

    record.update(status=status, params_hash=phash, pet_kind=job.pet_kind, ct_kind=job.ct_kind,
                  duration_s=round(time.time() - t0, 1))
    _write_result(Path(out_root), job.id, record)
    return record


def _crash_record(job: Job, out_root: Path, phash: str, exc: BaseException) -> dict:
    rec = {"ID": job.id, "PET_PATH": job.pet, "CT_PATH": job.ct, "status": "failed",
           "params_hash": phash,
           "ERROR": f"Worker crashed ({type(exc).__name__}: {exc}). Possible OOM kill."}
    _write_result(out_root, job.id, rec)
    return rec


def run_jobs(todo: list[Job], args, params: dict, phash: str) -> Iterator[tuple[Job, dict]]:
    out_root = Path(args.out)
    if args.workers <= 1:  # in-process: easy debugging
        for j in todo:
            yield j, process_job(j, args.out, params, phash)
        return

    ex = ProcessPoolExecutor(
        max_workers=args.workers,
        mp_context=mp.get_context("spawn"),  # fork + torch/CUDA = pain
        initializer=_init_worker,
        initargs=(args.threads_per_worker,),
        **({"max_tasks_per_child": args.recycle} if args.recycle else {}),
    )
    try:
        futures = {ex.submit(process_job, j, args.out, params, phash): j for j in todo}
        for fut in as_completed(futures):
            job = futures[fut]
            try:
                yield job, fut.result()
            except Exception as exc:  # BrokenProcessPool, unpicklable result, ...
                yield job, _crash_record(job, out_root, phash, exc)
    except KeyboardInterrupt:
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        ex.shutdown(wait=True, cancel_futures=True)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def write_summary(out_root: Path, jobs: list[Job]) -> Path:
    """Aggregate every per-scan result.json (including earlier runs) into one CSV."""
    path = out_root / "radiomics_summary.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS + ["status", "duration_s"],
                           extrasaction="ignore")
        w.writeheader()
        for j in jobs:
            rec = _read_result(out_root, j.id)
            if rec:
                rec = dict(rec)
                if isinstance(rec.get("QC_FLAGS"), (list, tuple)):
                    rec["QC_FLAGS"] = ";".join(map(str, rec["QC_FLAGS"]))
                w.writerow(rec)
    return path


def make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TextColumn("[green]{task.fields[ok]} ok[/] [red]{task.fields[fail]} failed[/]"),
        TimeElapsedColumn(),
        TextColumn("ETA"),
        TimeRemainingColumn(),
        console=console,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Brain Segmentation Tool (PET + CT)",
        epilog="Every scan needs BOTH a PET and a CT. Provide pairs with --pet/--ct, "
               "-i PET CT (repeatable) and/or --list.")
    g_in = p.add_argument_group("inputs (PET/CT pairs, at least one form required)")
    g_in.add_argument("--pet", nargs="+", default=[], metavar="PET",
                      help="PET NIfTI file(s) / DICOM series folder(s) / root folder(s) to scan. "
                           "Paired with --ct by sorted order (counts must match)")
    g_in.add_argument("--ct", nargs="+", default=[], metavar="CT",
                      help="CT NIfTI file(s) / DICOM series folder(s) / root folder(s) to scan")
    g_in.add_argument("-i", "--input", nargs=2, action="append", default=[], metavar=("PET", "CT"),
                      help="One explicit PET/CT pair; repeat for several: -i pet1 ct1 -i pet2 ct2")
    g_in.add_argument("-l", "--list", dest="list_file", default=None,
                      help="Text file with one 'pet,ct' or 'pet,ct,id' line per pair (comma or tab "
                           "separated, # for comments). With 3 columns, the 3rd is used as the scan ID")
    p.add_argument("-o", "--out", required=True, help="Output directory")

    g = p.add_argument_group("segmentation parameters")
    g.add_argument("-thr", "--threshold", type=float, default=2.5, help="SUV lower bound for brain")
    g.add_argument("-ext", "--head_extent_mm", type=float, default=270, help="Scanned portion of the FOV (mm)")
    g.add_argument("-oitr", "--open_iter", type=int, default=3, help="Opening iterations")

    r = p.add_argument_group("execution")
    r.add_argument("-w", "--workers", type=int, default=2, help="Parallel processes (1 = in-process)")
    r.add_argument("--threads-per-worker", type=int, default=1, help="BLAS/OpenMP threads per worker")
    r.add_argument("--recycle", type=int, default=None,
                   help="Restart a worker after N scans (leak control; Python>=3.11)")
    r.add_argument("--resume", action="store_true",
                   help="Skip scans already processed successfully with identical parameters and PET/CT pair")
    r.add_argument("--dry-run", action="store_true", help="List the PET/CT pairs that would be processed and exit")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()


    from braineez.aesthetic.logo import print_logo
    print_logo()

    if not (args.pet or args.ct or args.input or args.list_file):
        parser.error("provide PET/CT pairs via --pet/--ct, -i PET CT, and/or --list")
    if bool(args.pet) != bool(args.ct):
        parser.error("--pet and --ct must be given together (a CT is mandatory for every PET)")

    out_root = Path(args.out).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    args.out = str(out_root)

    logging.basicConfig(
        level=logging.INFO, format="%(message)s", datefmt="[%X]",
        handlers=[RichHandler(console=console, show_path=False),
                  logging.FileHandler(out_root / "run.log")],
    )

    try:  # never re-ingest our own outputs
        jobs = discover(args.pet, args.ct, args.input, args.list_file, exclude=out_root)
    except ValueError as e:
        log.error("%s", e)
        return 2
    if not jobs:
        log.error("No valid PET/CT pairs found.")
        return 2

    params = dict(threshold=args.threshold, head_extent_mm=args.head_extent_mm, open_iter=args.open_iter)
    phash = params_hash(params)

    todo = [j for j in jobs if not (args.resume and is_done(out_root, j, phash))]
    skipped = len(jobs) - len(todo)
    log.info("Found %d PET/CT pair(s): %d to process, %d skipped (resume)", len(jobs), len(todo), skipped)

    if args.dry_run:
        for j in todo:
            console.print(f"[bold]{j.id}[/]\n  [cyan]PET {j.pet_kind:5}[/] {j.pet}\n  [magenta]CT  {j.ct_kind:5}[/] {j.ct}")
        return 0

    ok = fail = 0
    failures: list[tuple[str, str]] = []
    if todo:
        with make_progress() as progress:
            task = progress.add_task("Segmenting", total=len(todo), ok=0, fail=0)
            try:
                for job, rec in run_jobs(todo, args, params, phash):
                    if rec.get("status") == "done":
                        ok += 1
                    else:
                        fail += 1
                        failures.append((job.id, str(rec.get("ERROR", "")).strip().splitlines()[-1]))
                        log.error("FAILED %s", job.id)
                    progress.update(task, advance=1, ok=ok, fail=fail)
            except KeyboardInterrupt:
                console.print("\n[yellow]Interrupted. Re-run with --resume to continue.[/]")
                write_summary(out_root, jobs)
                return 130

    summary = write_summary(out_root, jobs)

    table = Table(title="Run summary")
    table.add_column("Total"); table.add_column("Processed ok", style="green")
    table.add_column("Failed", style="red"); table.add_column("Skipped (resume)")
    table.add_row(str(len(jobs)), str(ok), str(fail), str(skipped))
    console.print(table)
    for jid, err in failures:
        console.print(f"[red]x[/] {jid}: {err}")
    console.print(f"Summary CSV: {summary}")
    return 1 if fail else 0

