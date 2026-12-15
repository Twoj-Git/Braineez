import logging
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import nibabel as nib
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    Orientationd,
    ResampleToMatchd,
    Flipd,
    ScaleIntensityRanged,
    Transposed,
    SqueezeDimd
)
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from monai.visualize import blend_images
import matplotlib.pyplot as plt 
import glob
import numpy as np
import pydicom 
import os 
import re
import warnings

# Suppress specific UserWarnings or DeprecationWarnings from MONAI/NiBabel
warnings.filterwarnings("ignore", category=UserWarning, module="monai.transforms.spatial.array")
warnings.filterwarnings("ignore", category=DeprecationWarning, module="monai")

# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def build_transform() -> Compose:
    keys = ["Image"]
    t = [
        LoadImaged(keys=keys, image_only=False,force=True),
        EnsureChannelFirstd(keys=keys),
        # After RAS, the last array axis points towards the head (superior).
        Orientationd(keys=keys, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
    ]
    return Compose(t)



_NSRE = re.compile(r"(\d+)")


def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in _NSRE.split(s)]


def read_first_dicom(folder: str, modality: str | None = None) -> pydicom.Dataset:
    """Return the header of the first valid DICOM image file in `folder`.

    Works whatever the file extension is (.dcm, .DCM, .IMA, none, ...) and ignores
    non-DICOM files (txt, json, .DS_Store, ...), sub-folders and DICOMDIR.
    Pixel data is not loaded, so this is fast even on large series.

    modality: if given (e.g. "PT"), skip valid DICOM files of another modality,
              useful when several series share the same folder.
    """
    for name in sorted(os.listdir(folder), key=natural_sort_key):
        path = os.path.join(folder, name)
        if name.startswith(".") or name.upper() == "DICOMDIR" or not os.path.isfile(path):
            continue
        try:
            # force=False (default): files without the 'DICM' marker raise InvalidDicomError
            ds = pydicom.dcmread(path, stop_before_pixels=True)
        except Exception:  # probing arbitrary files: unreadable/non-DICOM -> try the next one
            continue
        if "Modality" not in ds:  # not an image object (e.g. structured report, directory record)
            continue
        if modality is not None and ds.Modality != modality:
            continue
        return ds
    what = f"{modality} " if modality else ""
    raise AssertionError(f"No readable {what}DICOM file found in {folder}")