# BRAINEEZ
<p align="center"><img src="fig/Braineez Logo.png" alt="Description of image"  center width="400"></p>

Braineez is a tool for the brain region segmentation on [18F]-FDG PET images. The package comes as a supplement on top of TotalSegmentator, to allow for crisper outlines, and enabling segmentation when PET and CT FOV volumes differ.




## Installation


### Step 1 - Create and activate a Python environment

Braineez requires Python>=3.12 and [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) to run.

Choose your preferred environment manager:

**Option A - Conda**
```bash
conda create -n braineez python=3.12
conda activate braineez
```

**Option B - uv**
```bash
uv venv --python 3.12
source .venv/bin/activate
```

> **Important:** PyTorch 2.16 and later are currently not supported due to compatibility issues with MONAI (`torch.jit.interface`).
>
> Make sure to use PyTorch 2.15 or earlier, and select a PyTorch build compatible with your CUDA version.

### Step 2 - Install Braineez

```bash
pip3 install braineez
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
braineez -l LIST -o OUT_DIR [options]
```

> **Important:** Dicom PET files in BQML will automatically be converted to  **SUV-normalised** volumes, given the proper dicom tags are present. Input nifti [18F]FDG-PET files must be **SUV-normalised**.

### Providing the inputs

At least one of the following forms is required. They can be combined, and all resulting PET/CT pairs are processed.

| Form | Description |
|---|---|
| `-i PET CT` | One explicit PET/CT pair. Repeat the option for several pairs. |
| `--pet ... --ct ...` | Lists of PET and CT files, DICOM series folders, or root folders to scan. PET and CT are paired **by sorted order**, so both lists must have the same length. |
| `-l, --list FILE` | Text file with one `pet,ct,[id]` pair/trio per line. The id column in optional and will create files with given id. (comma or tab separated files only accepted). |

### Providing the output folder

| Form | Description |
|---|---|
| `-o folder/` | Results will be generated in the folder directory. Due to varying folder name termination, a hash may be created and provided to match inputs and outputs. |



**Single scan**

```bash
braineez -i /data/pet.nii.gz /data/ct.nii.gz -o results/ 
```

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

**List Mode**

```text
# pet,ct,[id]
/data/sub-001/pet.nii.gz,/data/sub-001/ct.nii.gz,patientA
/data/sub-002/pet_dicom,/data/sub-002/ct_dicom,patientB
```

```bash
braineez -l pairs.txt -o results/
```

### Options

**General**

| Option | Default | Description |
|---|---|---|
| `-o, --out` | *(required)* | Output directory. |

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
braineez --pet /data/PET --ct /data/CT -o results/ -w 2 --resume
```

### Outputs

```text
results/
├── <scan_id>/   # masks (and result.json) for each scan
      ├── brain_seg.nii.gz  # Nifti of the brain mask segmentation
      ├── figure.png # Visualisation
      └── result.json # Individual result file   
├── radiomics_summary.csv    # Summary of the run, one row per scan
└── run.log
```

`radiomics_summary.csv` contains:

| Column | Description |
|---|---|
| `ID`, `PET_PATH` | Scan identifier and input path. |
| `BRAIN_VOLUME` | Brain volume (ml). |
| `SUV_MEAN_BRAIN` | Mean SUV inside the brain mask. |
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