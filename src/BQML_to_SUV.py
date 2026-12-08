import os
import numpy as np
import pydicom
from datetime import datetime, timedelta
import nibabel as nib
import re


def load_first_dicom(folder_path):
    """Load the first PT DICOM file for metadata extraction"""
    for filename in os.listdir(folder_path):
        filepath = os.path.join(folder_path, filename)
        if os.path.isfile(filepath):
            try:
                ds = pydicom.dcmread(filepath)
                if ds.Modality == "PT":
                    return ds
            except Exception as e:
                print(f"Skipped {filename}: {e}")
    raise ValueError("No valid PT DICOM files found.")

def get_series_datetime(ds):
    """Get Series Date/Time (0008,0021 / 0008,0031) as datetime, if available."""
    date_str = _normalize_dicom_value(getattr(ds, "SeriesDate", None))
    time_str = _normalize_dicom_value(getattr(ds, "SeriesTime", None))
    if not date_str or not time_str:
        return None
    try:
        return datetime.strptime(date_str[:8] + time_str[:6], "%Y%m%d%H%M%S")
    except ValueError:
        return None


def get_decay_correction_reference_time(ds, info, acquisition_datetime, injection_datetime):
    """
    Estimate the scan reference time (ts) to which the image is decay-corrected,
    following DecayCorrection (0054,1102) and the priority order:
      1. private vendor scan-start tags (GE/Siemens)
      2. AcquisitionDateTime, when equal to SeriesDateTime
      3. vendor-specific back-computation formula
    """
    half_life = float(info.RadionuclideHalfLife)
    decay_constant = np.log(2) / half_life
    decay_correction = getattr(ds, 'DecayCorrection', None)
    manufacturer = str(getattr(ds, 'Manufacturer', '')).upper()

    frt = float(getattr(ds, 'FrameReferenceTime', 0.0)) / 1000.0
    actual_frame_duration = float(getattr(ds, 'ActualFrameDuration', 0.0)) / 1000.0

    def compute_tave(t_frame_s):
        if t_frame_s <= 0:
            return 0.0
        return (1.0 / decay_constant) * np.log(
            decay_constant * t_frame_s / (1.0 - np.exp(-decay_constant * t_frame_s))
        )

    tave = compute_tave(actual_frame_duration)

    if decay_correction == 'ADMIN':
        return injection_datetime

    if decay_correction == 'NONE':
        # Dose decay-corrected to the measurement time of the frame: tacq + Tave
        return acquisition_datetime + timedelta(seconds=tave)

    if decay_correction != 'START':
        # Genuinely unknown/missing value — cannot determine reference time reliably
        raise ValueError(
            f"Unrecognized or missing DecayCorrection value: {decay_correction!r}"
        )

    # --- START ---

    # 1. Private vendor "reliable" scan-start tags
    if 'SIEMENS' in manufacturer:
        elem = ds.get((0x0071, 0x1022))
        if elem is not None and elem.value:
            return _parse_dicom_dt(elem.value)
    if 'GE' in manufacturer:
        elem = ds.get((0x0009, 0x100d))
        if elem is not None and elem.value:
            return _parse_dicom_dt(elem.value)

    # 2. AcquisitionDateTime, when identical to SeriesDateTime
    series_dt = get_series_datetime(ds)
    if series_dt is not None and series_dt == acquisition_datetime:
        return acquisition_datetime

    # 3. Vendor-specific back-computation (last resort)
    if 'GE' in manufacturer:
        return acquisition_datetime - timedelta(seconds=frt)
    elif 'SIEMENS' in manufacturer or 'PHILIPS' in manufacturer:
        return acquisition_datetime + timedelta(seconds=tave - frt)
    else:
        raise ValueError(
            f"Cannot reliably determine scan start time for manufacturer "
            f"'{manufacturer}': no private tag available, AcquisitionDateTime "
            f"differs from SeriesDateTime, and no vendor-confirmed "
            f"back-computation formula exists for this manufacturer."
        )

def _parse_dicom_dt(raw_value):
    """Parse a DICOM DT-formatted (or private tag) value into a datetime."""
    dt_str = _normalize_dicom_value(raw_value)
    if not dt_str or len(dt_str) < 14:
        raise ValueError(f"Malformed datetime value: {raw_value!r} -> {dt_str!r}")
    return datetime.strptime(dt_str[:14], "%Y%m%d%H%M%S") 


def _normalize_dicom_value(value):
    """
    Convert a DICOM value to a clean numeric date/time string.
    Robust to bytes objects, str(bytes) repr artifacts (b'...', b"...",
    asymmetric/truncated quoting), and stray whitespace - regardless of
    how the malformed wrapping was introduced upstream.
    """
    if value is None:
        return None

    if isinstance(value, bytes):
        value = value.decode("ascii", errors="ignore")

    value = str(value)

    # Extract the numeric core: digits, optional fractional seconds,
    # optional +/- UTC offset. This ignores any surrounding b'...'/b"..."
    # quoting or other junk characters entirely, instead of trying to
    # symmetrically strip matched quote pairs.
    match = re.search(r"\d{4,14}(\.\d+)?([+-]\d{2,4})?", value)
    if not match:
        return None

    return match.group(0)

def get_acquisition_datetime(ds):
    """
    Get acquisition datetime, preferring AcquisitionDateTime (combined tag),
    falling back to AcquisitionDate/AcquisitionTime, then SeriesDate/StudyDate.
    """
    dt_combined = getattr(ds, "AcquisitionDateTime", None)

    if dt_combined:
        dt_str = _normalize_dicom_value(dt_combined)
        if not dt_str or len(dt_str) < 14:
            raise ValueError(f"Malformed AcquisitionDateTime: {dt_combined!r} -> {dt_str!r}")
        return datetime.strptime(dt_str[:14], "%Y%m%d%H%M%S")

    time_str = getattr(ds, "AcquisitionTime", None)
    if not time_str:
        raise ValueError("No AcquisitionDateTime or AcquisitionTime found in DICOM.")
    time_str = _normalize_dicom_value(time_str)

    date_str = (
        getattr(ds, "AcquisitionDate", None)
        or getattr(ds, "SeriesDate", None)
        or getattr(ds, "StudyDate", None)
    )
    date_str = _normalize_dicom_value(date_str)

    if not date_str or not time_str:
        raise ValueError(
            f"Malformed acquisition date/time: date={date_str!r}, time={time_str!r}"
        )

    combined = (date_str[:8] + time_str[:6])
    return datetime.strptime(combined, "%Y%m%d%H%M%S")


def get_injection_datetime(info, reference_date):
    """
    Get radiopharmaceutical injection datetime, preferring the combined
    RadiopharmaceuticalStartDateTime tag.
    """
    dt_combined = getattr(info, "RadiopharmaceuticalStartDateTime", None)
    if dt_combined:
        dt_str = _normalize_dicom_value(dt_combined)
        if not dt_str or len(dt_str) < 14:
            raise ValueError(
                f"Malformed RadiopharmaceuticalStartDateTime: {dt_combined!r} -> {dt_str!r}"
            )
        return datetime.strptime(dt_str[:14], "%Y%m%d%H%M%S")

    time_str = getattr(info, "RadiopharmaceuticalStartTime", None)
    if not time_str:
        raise ValueError(
            "No RadiopharmaceuticalStartDateTime or RadiopharmaceuticalStartTime found."
        )
    time_str = _normalize_dicom_value(time_str)
    if not time_str or len(time_str) < 6:
        raise ValueError(f"Malformed RadiopharmaceuticalStartTime: {time_str!r}")

    inj_time = datetime.strptime(time_str[:6], "%H%M%S")
    return datetime.combine(reference_date, inj_time.time())


def extract_suv_metadata(ds):
    """Extract all metadata needed for SUV conversion"""
    acquisition_datetime = get_acquisition_datetime(ds)
    info = ds.RadiopharmaceuticalInformationSequence[0]

    # Check pixel value units
    units = getattr(ds, 'Units', 'UNKNOWN')
    if units != 'BQML':
        raise ValueError(f"Pixel units are '{units}', expected 'BQML'. Additional calibration may be needed.")

    # Check if decay correction has already been applied to the image
    corrected_image = getattr(ds, 'CorrectedImage', [])
    if isinstance(corrected_image, str):
        corrected_image = [corrected_image]
    is_decay_corrected = 'DECY' in corrected_image

    injected_dose = float(info.RadionuclideTotalDose)  # in Bq
    half_life = float(info.RadionuclideHalfLife)  # in seconds
    patient_weight_kg = float(ds.PatientWeight)

    #Ensure weight wasn't wrongfully entered in grams 
    if patient_weight_kg >= 1000 :
        patient_weight_g = patient_weight_kg 
    else :
        patient_weight_g = patient_weight_kg * 1000

    # Injection time, using acquisition date as fallback reference for date rollover
    inj_datetime = get_injection_datetime(info, reference_date=acquisition_datetime.date())
    if inj_datetime > acquisition_datetime:
        inj_datetime -= timedelta(days=1)
    

    ts = get_decay_correction_reference_time(ds, info, acquisition_datetime, inj_datetime)
    delta_seconds = (ts - inj_datetime).total_seconds()
    if delta_seconds < 0:
        raise ValueError(
            f"Negative injection-to-acquisition interval ({delta_seconds}s). "
            f"Check AcquisitionDateTime / RadiopharmaceuticalStartDateTime tags."
        )

    decay_constant = np.log(2) / half_life #FDG18 
    decay_corrected_dose = injected_dose * np.exp(-decay_constant * delta_seconds)

    return {
        'patient_weight_g': patient_weight_g,
        'decay_corrected_dose': decay_corrected_dose,
        'acquisition_datetime': acquisition_datetime,
        'injection_datetime': inj_datetime,
        'delta_seconds': delta_seconds,
        'is_decay_corrected': is_decay_corrected,  # kept for logging/QA, not used to skip dose correction
        'units': units
    }

def convert_bq_to_suv(nifti_path, suv_metadata, output_path):
    """Load NIfTI, convert from Bq to SUV, and save"""
    # Load the NIfTI file
    img = nib.load(nifti_path)
    bq_data = img.get_fdata()
    
    # Apply SUV conversion: SUV = (Bq/ml * patient_weight_g) / decay_corrected_dose
    suv_data = (bq_data * suv_metadata['patient_weight_g']) / suv_metadata['decay_corrected_dose']
    
    # Create new NIfTI with SUV data
    suv_img = nib.Nifti1Image(suv_data, img.affine, img.header)
    nib.save(suv_img, output_path)
    
    return suv_data.shape


