"""
QC_Merge.py
Quality control + merge of the TotalSegmentator (CT) brain mask and the PET brain mask.

Both inputs are NIfTI images, each on its OWN grid (no prior resampling needed).
Output mask lives on the PET grid (same as your current brain_seg.nii.gz).

Assumption: world +z is superior (true for both RAS and LPS conventions).
"""
from dataclasses import dataclass, field
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to


# --------------------------------------------------------------------------- #
# Config / result containers
# --------------------------------------------------------------------------- #
@dataclass
class QCConfig:
    brain_label: int = 90            # TotalSegmentator "brain"
    heart_label: int = 51            # TotalSegmentator "heart"
    min_brain_ml: float = 50.0       # below this a mask is considered "empty"
    vol_range_ml: tuple = (500, 2500)  # plausible adult brain volume (same as pipeline)
    fov_tol_mm: float = 10.0         # tolerance on z-extent comparison
    fov_cover_frac: float = 0.90     # CT "sees" the PET mask if >= this fraction lies in CT FOV
    top_slices: int = 5              # a mask "touches top" if it is present in the last N slices
    heart_overlap_frac: float = 0.05  # PET mask overlapping heart > 5% -> PET is wrong
    min_dice_common_fov: float = 0.5  # CT/PET agreement inside the common FOV
    same_fov_min_dice: float = 0.30           # DSC below this => PET and CT aren't the same object
    same_fov_max_vol_rel_diff: float = 0.20   # |V_pet - V_ct| / V_ct above this => keep CT


@dataclass
class QCResult:
    mask: nib.Nifti1Image            # merged mask on PET grid (uint8)
    status: str                      # "OK" | "WARN" | "FAIL"
    source: str                      # "union" | "ct_only" | "pet_only" | "none"
    flags: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _vox_ml(img):
    return abs(np.linalg.det(img.affine[:3, :3])) / 1000.0


def _world_z_extent(shape, affine):
    """(z_min, z_max) in mm of the FOV (voxel corners -> world)."""
    corners = np.array([[i, j, k, 1.0] for i in (-0.5, shape[0] - 0.5)
                        for j in (-0.5, shape[1] - 0.5)
                        for k in (-0.5, shape[2] - 0.5)])
    z = (affine @ corners.T)[2]
    return float(z.min()), float(z.max())


def _touches_top(mask, affine, n_slices=1):
    """True if the mask is present in the most superior n slices of its own grid."""
    if not mask.any():
        return False
    k = int(np.argmax(np.abs(affine[2, :3])))      # voxel axis most aligned with world z
    sl = [slice(None)] * 3
    sl[k] = slice(-n_slices, None) if affine[2, k] > 0 else slice(0, n_slices)
    return bool(mask[tuple(sl)].any())


def _fov_on_grid(src_shape, src_affine, dst_img):
    """Binary map (dst grid) of where the src FOV exists."""
    ones = nib.Nifti1Image(np.ones(src_shape, dtype=np.float32), src_affine)
    out = resample_from_to(ones, (dst_img.shape[:3], dst_img.affine), order=0, cval=0)
    return np.asanyarray(out.dataobj) > 0.5


def _resample_mask(mask_bool, src_affine, dst_img):
    src = nib.Nifti1Image(mask_bool.astype(np.uint8), src_affine)
    out = resample_from_to(src, (dst_img.shape[:3], dst_img.affine), order=0, cval=0)
    return np.asanyarray(out.dataobj) > 0


def _dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else 1.0


def _out(pet_img, mask, status, source, flags, metrics):
    return QCResult(nib.Nifti1Image(mask.astype(np.uint8), pet_img.affine),
                    status, source, flags, metrics)


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def merge_brain_masks(pet_mask_img, totalseg_img, cfg: QCConfig = QCConfig()) -> QCResult:
    """
    pet_mask_img : Nifti1Image, binary brain mask from PET (PET grid)
    totalseg_img : Nifti1Image, multilabel TotalSegmentator mask (CT grid)
    """
    flags, m = [], {}

    pet = np.asanyarray(pet_mask_img.dataobj) > 0
    ts = np.rint(np.asanyarray(totalseg_img.dataobj)).astype(np.int32)
    ct_brain = ts == cfg.brain_label
    ct_heart = ts == cfg.heart_label

    # ---- volumes / emptiness ------------------------------------------------
    m["pet_ml"] = float(pet.sum() * _vox_ml(pet_mask_img))
    m["ct_ml"] = float(ct_brain.sum() * _vox_ml(totalseg_img))
    pet_present = m["pet_ml"] >= cfg.min_brain_ml
    ct_present = m["ct_ml"] >= cfg.min_brain_ml

    # ---- FOV comparison -----------------------------------------------------
    pz = _world_z_extent(pet_mask_img.shape[:3], pet_mask_img.affine)
    cz = _world_z_extent(totalseg_img.shape[:3], totalseg_img.affine)
    m["pet_z_mm"], m["ct_z_mm"] = pz, cz
    m["z_top_diff_mm"] = cz[1] - pz[1]       # >0: CT reaches higher than PET
    m["z_bottom_diff_mm"] = cz[0] - pz[0]
    fov_differs = (abs(m["z_top_diff_mm"]) > cfg.fov_tol_mm or
                   abs(m["z_bottom_diff_mm"]) > cfg.fov_tol_mm)
    m["fov_differs"] = fov_differs
    if fov_differs:
        flags.append("FOV_DIFFERENT")

    ct_fov_on_pet = _fov_on_grid(totalseg_img.shape[:3], totalseg_img.affine, pet_mask_img)
    m["pet_mask_in_ct_fov_frac"] = float((pet & ct_fov_on_pet).sum() / pet.sum()) if pet.any() else 0.0
    ct_sees_pet_mask = m["pet_mask_in_ct_fov_frac"] >= cfg.fov_cover_frac

    # ---- top-cropping (each on its own native grid) ------------------------
    pet_top = _touches_top(pet, pet_mask_img.affine, cfg.top_slices)
    ct_top = _touches_top(ct_brain, totalseg_img.affine, cfg.top_slices)
    m["pet_top_cropped"], m["ct_top_cropped"] = pet_top, ct_top
    if pet_top:
        flags.append("PET_TOP_CROPPED")
    if ct_top:
        flags.append("CT_TOP_CROPPED")

    # ---- Case: nothing anywhere --------------------------------------------
    if not pet_present and not ct_present:
        flags.append("NO_BRAIN_FOUND")
        return _out(pet_mask_img, np.zeros_like(pet), "FAIL", "none", flags, m)

    # ---- Case: CT empty, PET not -------------------------------------------
    if pet_present and not ct_present:
        if ct_sees_pet_mask:
            # CT covers the area the PET "brain" is in, but CT finds no brain -> PET is wrong
            flags.append("PET_FALSE_POSITIVE_CT_EMPTY_SAME_FOV")
            return _out(pet_mask_img, np.zeros_like(pet), "FAIL", "none", flags, m)
        flags.append("CT_BLIND_TO_HEAD_PET_ONLY")
        mask, source = pet, "pet_only"

    # ---- Case: PET empty, CT not -------------------------------------------
    elif ct_present and not pet_present:
        flags.append("PET_EMPTY_CT_ONLY")
        mask, source = _resample_mask(ct_brain, totalseg_img.affine, pet_mask_img), "ct_only"
        if m["ct_ml"] and not ct_fov_on_pet.any():
            flags.append("CT_OUTSIDE_PET_GRID")

    # ---- Case: both present -------------------------------------------------
    else:
        ct_on_pet = _resample_mask(ct_brain, totalseg_img.affine, pet_mask_img)

        # (a) heart contamination of PET mask
        heart_on_pet = _resample_mask(ct_heart, totalseg_img.affine, pet_mask_img)
        m["pet_in_heart_frac"] = float((pet & heart_on_pet).sum() / pet.sum())
        pet_bad = m["pet_in_heart_frac"] > cfg.heart_overlap_frac
        if pet_bad:
            flags.append("PET_OVERLAPS_HEART")

        # (b) agreement restricted to the common FOV (outside CT FOV, CT can't have a mask)
        dice = _dice(pet & ct_fov_on_pet, ct_on_pet)
        m["dice_common_fov"] = dice
        if dice < cfg.min_dice_common_fov:
            flags.append("CT_PET_DISAGREE")
            pet_bad = True if m["pet_in_heart_frac"] > 0 else pet_bad

        # (c) CT brain lost because the PET grid is smaller than the CT FOV
        pet_fov_on_ct = _fov_on_grid(pet_mask_img.shape[:3], pet_mask_img.affine, totalseg_img)
        m["ct_brain_outside_pet_grid_frac"] = float((ct_brain & ~pet_fov_on_ct).sum() / ct_brain.sum())
        if m["ct_brain_outside_pet_grid_frac"] > 0.01:
            flags.append("CT_BRAIN_CLIPPED_BY_PET_GRID")

        # (d) SAME FOV: the CT is a reliable reference for *where* the brain is, so
        #     check that the PET mask is the same object, and of a similar size.
        same_fov = (not fov_differs) and ct_sees_pet_mask
        m["same_fov"] = same_fov
        m["ct_on_pet_ml"] = float(ct_on_pet.sum() * _vox_ml(pet_mask_img))
        if same_fov and m["ct_on_pet_ml"] >= cfg.min_brain_ml:   # CT mask must actually exist on the PET grid
            # (d1) overlap: low DSC => PET segmented something else (shoulder uptake, lesions)
            dsc_same = _dice(pet, ct_on_pet)
            m["dice_same_fov"] = dsc_same
            if dsc_same < cfg.same_fov_min_dice:
                flags.append("PET_CT_DISJOINT_SAME_FOV")
                pet_bad = True
            else:
                # (d2) same object but very different size => trust the CT
                rel = abs(m["pet_ml"] - m["ct_on_pet_ml"]) / m["ct_on_pet_ml"]
                m["vol_rel_diff_same_fov"] = rel
                if rel > cfg.same_fov_max_vol_rel_diff:
                    flags.append("VOLUME_MISMATCH_SAME_FOV")
                    pet_bad = True

        # ---- decision -----------------------------------------------------
        if pet_bad:
            mask, source = ct_on_pet, "ct_only"      # trust the CT model
        elif not pet_top:
            mask, source = pet, "pet_only"
        else:
            mask, source = pet | ct_on_pet, "union"

    # ---- Final sanity -------------------------------------------------------
    final_ml = float(mask.sum() * _vox_ml(pet_mask_img))
    m["final_ml"] = final_ml
    if not (cfg.vol_range_ml[0] <= final_ml <= cfg.vol_range_ml[1]):
        flags.append("VOLUME_OUT_OF_RANGE")

    # Brain is truncated only if every source we used is top-cropped
    used_cropped = {"union": [pet_top, ct_top], "pet_only": [pet_top], "ct_only": [ct_top]}[source]
    if all(used_cropped):
        flags.append("BRAIN_TRUNCATED")

    hard = {"NO_BRAIN_FOUND", "PET_FALSE_POSITIVE_CT_EMPTY_SAME_FOV"}
    status = "FAIL" if hard & set(flags) else ("WARN" if (set(flags) - {"FOV_DIFFERENT"}) else "OK")
    return _out(pet_mask_img, mask, status, source, flags, m)