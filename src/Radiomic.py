"""Radiomics / QC collection for PET brain segmentation (numpy in, plain dict out).

Conventions
-----------
* Arrays are 3-D, RAS-oriented, axis 2 pointing towards the head.
  A leading channel axis of size 1 (C, X, Y, Z) is accepted and squeezed.
* `spacing` is in mm and follows the array axis order.
* Volumes are returned in millilitres (ml), areas in mm^2.
* Masks may be bool / int / float; anything > 0.5 is foreground.
* Torch tensors / MONAI MetaTensors are accepted too (converted via .numpy()),
  but torch is not imported here.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

EDGE_MARGIN = 1  # voxels

FIRST_ORDER_KEYS = ["SUV_MEAN_BRAIN"]
SHAPE_KEYS = ["BRAIN_VOLUME", "TMTV"]
QC_KEYS = ["PET_EMPTY", "PET_CROP_BOTTOM", "PET_CROP_TOP", "PET_CROP_LATERAL",
           "BRAIN_CROPPED", "QC_BRAIN_VOLUME", "QC_BRAIN"]


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def _to_volume(x, name: str) -> np.ndarray:
    if hasattr(x, "detach"):  # torch.Tensor / MetaTensor
        x = x.detach().cpu().numpy()
    a = np.asarray(x)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3:
        raise ValueError(f"{name}: expected a 3-D array (or (1,X,Y,Z)), got shape {a.shape}")
    return a


def _to_mask(x, name: str) -> np.ndarray:
    return _to_volume(x, name) > 0.5


def _check_spacing(spacing: Sequence[float]) -> tuple[float, float, float]:
    sp = tuple(float(s) for s in spacing)
    if len(sp) != 3 or any(s <= 0 for s in sp):
        raise ValueError(f"spacing must be 3 positive values in mm, got {spacing}")
    return sp


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def voxel_volume_ml(mask: np.ndarray, spacing: Sequence[float]) -> float:
    """Volume = (#foreground voxels) x (voxel volume). Exact for any number of components."""
    return float(mask.sum()) * float(np.prod(spacing)) / 1000.0


def edge_flags(mask: np.ndarray, margin: int = EDGE_MARGIN) -> dict[str, bool]:
    """Does the mask touch the volume border (= possibly cut by the FOV)?"""
    if not mask.any():
        return {"top": False, "bottom": False, "lateral": False}
    k = margin
    return {
        "top": bool(mask[..., -k:].any()),
        "bottom": bool(mask[..., :k].any()),
        "lateral": bool(mask[:k].any() or mask[-k:].any()
                        or mask[:, :k].any() or mask[:, -k:].any()),
    }


def mesh_surface_area_mm2(mask: np.ndarray, spacing: Sequence[float]) -> float:
    """Surface area of the marching-cubes mesh (level 0.5), summed over all components.

    Use for shape features (surface area, sphericity). Do NOT use the mesh for volume,
    see the note in the module hand-over: it under-estimates small objects.
    """
    from skimage.measure import marching_cubes  # lazy: only needed if requested

    if not mask.any():
        return 0.0
    box = tuple(slice(int(i.min()), int(i.max()) + 1) for i in np.nonzero(mask))
    padded = np.pad(mask[box].astype(np.float32), 1)  # pad -> every surface is closed
    verts, faces, _, _ = marching_cubes(padded, level=0.5, spacing=spacing)
    tri = verts[faces]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    return float(0.5 * np.linalg.norm(cross, axis=1).sum())


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def compute_radiomics(
    pet,
    brain_mask,
    spacing: Sequence[float],
    params: Mapping,
    edge_margin: int = EDGE_MARGIN,
) -> dict:
    """Return a flat dict of QC flags and radiomics for one scan.

    params must contain 'vol_range_ml': (min_ml, max_ml) for the plausible brain volume.
    """
    pet = _to_volume(pet, "pet").astype(np.float64, copy=False)
    brain = _to_mask(brain_mask, "brain_mask")
    sp = _check_spacing(spacing)


    row: dict = {}

    # 1) QC: is the brain mask cut by the PET field of view?
    row["PET_EMPTY"] = not brain.any()
    flags = edge_flags(brain, edge_margin)
    for k, v in flags.items():
        row[f"PET_CROP_{k.upper()}"] = v
    row["BRAIN_CROPPED"] = any(flags.values())

    # 2) Brain: volume + mean SUV (finite voxels inside the mask only)
    row["BRAIN_VOLUME"] = voxel_volume_ml(brain, sp)
    vals = pet[brain]
    vals = vals[np.isfinite(vals)]
    row["SUV_MEAN_BRAIN"] = float(vals.mean()) if vals.size else None


    # 5) Volume plausibility + global QC flag
    lo, hi = params["vol_range_ml"]
    row["QC_BRAIN_VOLUME"] = not (lo <= row["BRAIN_VOLUME"] <= hi)
    row["QC_BRAIN"] = bool(row["PET_EMPTY"] or row["BRAIN_CROPPED"] or row["QC_BRAIN_VOLUME"])
    return row