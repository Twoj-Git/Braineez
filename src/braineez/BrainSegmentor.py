from .Loading import build_transform
from .BQML_to_SUV import * 
from .Loading import *
from .Models import _get_totalseg_ct
from .Segment_Logic import segment_pet_brain
from .Visualisation import _get__visu_transfo,_get_views,plot_mips
from .Radiomic import compute_radiomics
from .QC_PETvsCT import merge_brain_masks, QCConfig

from torch import from_numpy
import pydicom 
import os,glob

def BrainSegmentor(args):
    
    PET,CT = args.input #Input can be a dicom folder or a nifti file 

    out_path = args.out
    figure_path = args.viz_path

    #Read image
    x = build_transform()({"Image": PET})
    img = x['Image']
    pet = img[0].cpu().numpy()
    affine = np.asarray(img.affine, dtype=float)
    dz = float(np.linalg.norm(affine[:3, 2]))
    vox_ml = abs(np.linalg.det(affine[:3, :3])) / 1000.0
    spacing = np.linalg.norm(img.affine[:3, :3], axis=0)

    #PET BQML to SUV conversion if needed
    if os.path.isdir(PET):
        #get first slice of dicom
        slice0 = glob.glob(PET+'/*.dcm')
        if slice0 : #IF A DCM FILE WAS FOUND
            slice0 = os.path.join(PET,slice0[0])
            ds = pydicom.dcmread(slice0)
        else : 
            try : 
                slice0 = sorted(os.listdir(PET))[0]
                ds = pydicom.dcmread(os.path.join(PET,slice0))
            except:
                raise AssertionError("Malformed Dicom file, couldn't read metadata")

      

        if ds.Modality == "PT":
            #Extract metadata from the first dicom slice
            suv_metadata = extract_suv_metadata(ds)
            # Apply SUV conversion: SUV = (Bq/ml * patient_weight_g) / decay_corrected_dose        
            pet = (pet * suv_metadata['patient_weight_g']) / suv_metadata['decay_corrected_dose']
        else :
            raise(AssertionError(f'Dicom modality isnt PET : {str(ds.Modality)} type'))

    #Use Totalsegmentator to segment the brain on the CT file 
    y = build_transform()({"Image": CT})
    CT_img = y['Image']
    ct = CT_img[0].cpu().numpy()
    ct = nib.Nifti1Image(ct.astype(np.float32), CT_img.affine)
    totalsegmentator_mask = _get_totalseg_ct(ct) #TotalSegmentator Mask is a multilabel nifti file with indices 51 heart,90 brain,91 skull 
    
    #Segment brain
    params = dict(
        thr=args.threshold,               # in SUV! 
        head_extent_mm=args.head_extent_mm,  # only search the top X mm of the FOV (270 is large on purpose)
        open_iter=args.open_iter,           # cuts thin bridges (neck, glands) before CC
        vol_range_ml=(500, 2000),  # outside -> qc_check=True
    )

    pet_mask = segment_pet_brain(pet, dz, params["thr"], params["head_extent_mm"], params["open_iter"],vox_ml)
    suv_pet_brain = nib.Nifti1Image(pet_mask.astype(np.uint8), img.affine) # Create new NIfTI with SUV data

    #QC PET vs CT / FOV / Location / Is the heart segmented ? 
    qc = merge_brain_masks(suv_pet_brain, totalsegmentator_mask, QCConfig())
    # print(qc.status, qc.source, qc.flags)

    final_mask = qc.mask                      # Nifti1Image on PET grid
    pet_mask = np.asanyarray(final_mask.dataobj).astype(np.uint8)  # reuse for viz + radiomics

    #Once ints done 
    out_brain_path = os.path.join(out_path,'brain_seg.nii.gz')   
    nib.save(final_mask, out_brain_path)

    # Visualisation 
    if figure_path:

        visu_dict = {"PET":from_numpy(pet).unsqueeze(0),"MASK":from_numpy(pet_mask).unsqueeze(0)}
        keys=visu_dict.keys()
        pet_max = 10
        visu_transfo =  _get__visu_transfo(keys,pet_max)
        y = visu_transfo(visu_dict)
        y = _get_views(y)

        fig = plot_mips(y, spacing=tuple(spacing), pet_display_max=8.0,
                    suptitle=f"QC: {qc.status} ({qc.source})")
        fig.savefig(os.path.join(figure_path, "figure.png"), dpi=300)
        plt.close(fig)


    #Radiomics 
    Radiomics = compute_radiomics(pet,
    pet_mask,
    tuple(spacing),
    params)

    return Radiomics