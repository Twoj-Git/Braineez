# BRAINEEZ
<p align="center"><img src="fig/Braineez Logo.png" alt="Description of image"  center width="400"></p>

Braineez is a tool for the brain region segmentation on [18F]-FDG PET images. The package comes as a supplement on top of TotalSegmentator, to allow for crisper outlines, and enabling segmentation when PET and CT FOV volumes differ.




## Installation

### Step 1 - Properly install PyTorch

Braineez requires TotalSegmentator to run, make sure torch is properly installed on your machine and matches your CUDA version.

Example (Use your actual torch and cuda version via nvidia-smi // https://pytorch.org/get-started/locally/):

```bash
pip3 install torch torchvision
```

### Step 2 - Install Braineez (On PyPi test for now)

```bash
pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ braineez 
```

## How it works

Braineez uses a dual branch PET/CT pipeline to segment images on both modalities respectively, and then combines them with quality control in mind, in order to ensure proper segmentation of the brain region.

| Case | Description |
|---|---|
|PET and CT have the full FOV region | Given a QC pass of the PET, a PET only segmentation will be provided, as it yields the optimal contours|
| Brain FOV is cropped on either scan |  PET and CT segmentations are combined to ensure a proper brain segmentation.|

<img src="fig/Segmentation_Pipeline.png" alt="Description of image" style="property: value; property2: value2;">

## Usage

Braineez installs a `braineez` command (also available as `python -m braineez`).
**Every scan needs both a PET and a CT image.** Each of them can be a NIfTI file (`.nii`, `.nii.gz`) or a DICOM series folder.

```bash
braineez --help
braineez -i PET CT -o OUT_DIR [options]
braineez -l LIST -o OUT_DIR -v OUT_DIR [options]
```

> **Important:** Dicom PET files in BQML will automatically be converted to  **SUV-normalised** volumes, given the proper dicom tags are present. Input nifti [18F]FDG-PET files must be **SUV-normalised**. The `--threshold` is expressed in SUV.

### Providing the inputs

At least one of the following forms is required. They can be combined, and all resulting PET/CT pairs are processed.

| Form | Description |
|---|---|
| `-i PET CT` | One explicit PET/CT pair. Repeat the option for several pairs. |
| `--pet ... --ct ...` | Lists of PET and CT files, DICOM series folders, or root folders to scan. PET and CT are paired **by sorted order**, so both lists must have the same length. |
| `-l, --list FILE` | Text file with one `pet,ct,[id]` pair per line. The id column in optional (comma or tab separated, `#` for comments). |

### Providing the output folder

| Form | Description |
|---|---|
| `-o folder/` | Results will be generated in the folder directory. Due to varying folder name termination, a hash may be created and provided to match inputs and outputs. |
| `-v folder/ -` | Optional figures/visualisations will be provided in the the folder/ directory. You can provide the same folder as the output. |


**Single scan**

```bash
braineez -i /data/pet.nii.gz /data/ct.nii.gz -o results/ 
```
> **Optional:** Providing -v 

**Several explicit pairs** (NIfTI and DICOM can be mixed)

```bash
braineez -i pet1.nii.gz ct1.nii.gz -i /dicom/pet2 /dicom/ct2 -o results/
```

**Whole folders**

```bash
braineez --pet /data/PET --ct /data/CT -o results/
```

> PET and CT are matched by sorted order. Make sure both folders sort in the same patient order
> (for example `sub-001`, `sub-002`, ... in both), and use `--dry-run` to check the pairs first.

**Pair list**

```text
# pet,ct
/data/sub-001/pet.nii.gz,/data/sub-001/ct.nii.gz
/data/sub-002/pet_dicom,/data/sub-002/ct_dicom
```

```bash
braineez -l pairs.txt -o results/
```

### Options

**General**

| Option | Default | Description |
|---|---|---|
| `-o, --out` | *(required)* | Output directory. |
| `-v, --viz_path` | `None` | Opt in: write visualisations to this folder. |

**Segmentation parameters**

| Option | Default | Description |
|---|---|---|
| `-thr, --threshold` | `2.5` | SUV lower bound used for the brain. |
| `-ext, --head_extent_mm` | `270` | Portion of the field of view (in mm, from the top) searched for the head. |
| `-oitr, --open_iter` | `3` | Number of morphological opening iterations (cuts thin bridges such as neck or glands). |

**Execution**

| Option | Default | Description |
|---|---|---|
| `-w, --workers` | `2` | Number of scans processed in parallel (`1` runs in-process, handy for debugging). |
| `--threads-per-worker` | `1` | BLAS/OpenMP threads per worker. |
| `--recycle N` | `None` | Restart a worker after `N` scans (guards against memory leaks; Python >= 3.11). |
| `--resume` | off | Skip scans already processed successfully with identical parameters and the same PET/CT pair. Failed scans are retried. |
| `--dry-run` | off | List the PET/CT pairs that would be processed and exit. |

> **GPU note:** each worker loads its own copy of the models. If you run out of GPU memory, lower `--workers`.

### Resuming a run

Processing a large cohort? Re-launch the same command with `--resume` after an interruption (Ctrl-C, crash, reboot)
and only the missing or failed scans are processed. Changing a segmentation parameter (e.g. `--threshold`)
invalidates earlier results, so those scans are processed again.

```bash
braineez --pet /data/PET --ct /data/CT -o results/ -w 4 --resume
```

### Outputs

```text
results/
├── <scan_id>/               # masks (and result.json) for each scan
├── radiomics_summary.csv    # one row per scan
└── run.log
```

`radiomics_summary.csv` contains:

| Column | Description |
|---|---|
| `ID`, `PET_PATH` | Scan identifier and input path. |
| `BRAIN_VOLUME` | Brain volume (ml). |
| `SUV_MEAN_BRAIN` | Mean SUV inside the brain mask. |
| `TMTV` | Total metabolic tumour volume of the lesion mask (ml), 0 if none. |
| `DMAX` | Maximum distance between lesions. |
| `BRAIN_CROPPED` | `True` if the brain mask touches the PET field-of-view border. |
| `QC_BRAIN` | `True` if the scan needs a visual check (empty or cropped brain, or volume outside the plausible range). |
| `ERROR` | Error message if the scan failed. |

### Exit codes

| Code | Meaning |
|---|---|
| `0` | All scans processed (or skipped by `--resume`). |
| `1` | At least one scan failed (see `ERROR` column and `run.log`). |
| `2` | No valid PET/CT input found. |
| `130` | Interrupted by the user; re-run with `--resume`. |