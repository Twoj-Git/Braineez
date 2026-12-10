"""Leak-safe TotalSegmentator wrapper (CT brain / heart / skull)."""
import os
# Reduces CUDA allocator fragmentation. Only effective if set before CUDA is initialised,
# so ideally also put it at the very top of main.py.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import ctypes
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import nibabel as nib

import warnings

# Suppress specific UserWarnings or DeprecationWarnings from MONAI/NiBabel
warnings.filterwarnings("ignore", category=FutureWarning, module="torch.jit.interface")
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")

ROI_SUBSET = ("heart", "brain", "skull")  # labels 51 / 90 / 91


def _release_memory() -> None:
    """Drop Python garbage, return cached CUDA blocks and hand freed heap pages back to the OS."""
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()
    try:  # glibc keeps freed heap fragments; without this RSS creeps up scan after scan
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _run_totalseg(data: np.ndarray, affine: np.ndarray, device: str,
                  roi_subset: list, fast: bool):
    """Does the actual work. Returns only plain numpy arrays (no torch / nibabel handles)."""
    from totalsegmentator.python_api import totalsegmentator  # lazy: keeps import side effects local

    img = nib.Nifti1Image(data, affine)
    seg = None
    try:
        seg = totalsegmentator(input=img,
                               output=None,          # nothing written to disk
                               task="total",
                               ml=True,              # single multilabel image
                               fast=fast,
                               roi_subset=roi_subset,
                               device=device,
                               quiet=True,
                               verbose=False)
        # Copy into fresh, owned arrays so nothing references TotalSegmentator's buffers
        out = np.array(np.asanyarray(seg.dataobj), dtype=np.uint8, copy=True)
        out_aff = np.array(seg.affine, dtype=np.float64, copy=True)
    finally:
        del seg, img          # drop references BEFORE collecting, even on error
        _release_memory()
    return out, out_aff


def _get_totalseg_ct(nifti_ct: nib.Nifti1Image, *, isolate: bool = False, device: str = "gpu",
                     roi_subset=ROI_SUBSET, fast: bool = True) -> nib.Nifti1Image:
    """
    Multilabel TotalSegmentator mask (51 heart, 90 brain, 91 skull) on the CT grid.

    isolate=False : in-process, with explicit cleanup after every call.
    isolate=True  : segmentation runs in a one-shot spawned process; the OS reclaims ALL
                    GPU/CPU memory when it exits, whatever the library leaks. Costs a few
                    seconds of start-up per scan (TotalSegmentator reloads the weights on
                    every call anyway). Use this if memory still grows in-process.

    Exceptions are deliberately NOT swallowed: an error must not look like "no brain on CT",
    because the QC step treats an empty CT mask as evidence that the PET mask is wrong.
    """
    data = np.asanyarray(nifti_ct.dataobj)
    affine = np.array(nifti_ct.affine, dtype=np.float64)
    roi = list(roi_subset)

    try:
        if isolate:
            with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
                out, out_aff = ex.submit(_run_totalseg, data, affine, device, roi, fast).result()
        else:
            out, out_aff = _run_totalseg(data, affine, device, roi, fast)
    finally:
        del data
        _release_memory()

    res = nib.Nifti1Image(out, out_aff)
    res.set_data_dtype(np.uint8)
    return res