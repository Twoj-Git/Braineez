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
        LoadImaged(keys=keys, image_only=False),
        EnsureChannelFirstd(keys=keys),
        # After RAS, the last array axis points towards the head (superior).
        Orientationd(keys=keys, axcodes="RAS", labels=(("L", "R"), ("P", "A"), ("I", "S"))),
    ]
    return Compose(t)


