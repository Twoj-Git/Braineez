import cc3d
import numpy as np
import scipy.ndimage as ndi


# --------------------------------------------------------------------------- #
# Segmentation Logic
# --------------------------------------------------------------------------- #

def segment_pet_brain(pet,dz_mm, thr, head_extent_mm, open_iter,vox_ml):
    """PET brain mask from the top `head_extent_mm` of the volume."""
    nz = pet.shape[2]
    z0 = nz - min(nz, int(np.ceil(head_extent_mm / dz_mm)))

    crop = pet[:, :, z0:] > thr  # NaNs -> False

    #Given a lesion mask, remove the volume segmented by the AI algorithm
    # mask_crop = mask[:, :, z0:]>0
    # crop = crop & ~mask_crop

    if not crop.any():
        raise ValueError(f"No voxel > {thr} in the head region (is the PET in SUV?)")

    st = ndi.generate_binary_structure(3, 2)
    seed = ndi.binary_opening(crop, st, iterations=open_iter) if open_iter else crop
    if not seed.any():
        raise ValueError("Mask empty after opening")

    # Largest component = brain (opening first cuts thin bridges to neck/glands)
    core = cc3d.largest_k(seed.astype(np.uint8), k=1, connectivity=26, return_N=False).astype(bool)
    if open_iter:  # give back the voxels the opening ate, without re-adding leaks
        core = ndi.binary_dilation(core, st, iterations=open_iter) & crop
    core = ndi.binary_fill_holes(core)  # ventricles / low-uptake white matter
    core = ndi.binary_fill_holes(core,
    structure=np.ones((5,5,5)))

    if core.sum()*vox_ml > 200:
        #smoothing 
        #Maybe check volume here, and if its big enough apply corrections 
        core = ndi.binary_opening(core, st, iterations=2) 
        core = ndi.binary_closing(core, st, iterations=2) 


    out = np.zeros(pet.shape, dtype=bool)
    out[:, :, z0:] = core
    return out
