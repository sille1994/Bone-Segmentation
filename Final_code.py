#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
@author: cecilieandre

Make sure Python is installed before running the script.

The following Python packages and versions are required:

Windows:
    Install packages in Terminal:
    py -m pip install numpy==2.4.6 matplotlib==3.11.0 SimpleITK==2.5.6 scikit-image==0.26.0 bm3d==4.0.3 scipy==1.18.0

    Check installed versions:
    py -m pip show numpy matplotlib SimpleITK scikit-image bm3d scipy


Linux / Mac:
    Install packages in Terminal:
    python -m pip install numpy==2.4.6 matplotlib==3.11.0 SimpleITK==2.5.6 scikit-image==0.26.0 bm3d==4.0.3 scipy==1.18.0

    Check installed versions:
    python -m pip show numpy matplotlib SimpleITK scikit-image bm3d scipy
"""

import sys
import importlib.metadata

# Required packages and versions
required_packages = {
    "numpy": "2.4.6",
    "matplotlib": "3.11.0",
    "SimpleITK": "2.5.6",
    "scikit-image": "0.26.0",
    "bm3d": "4.0.3",
    "scipy": "1.18.0"
}

print("Checking Python packages...\n")

missing_packages = []
wrong_versions = []

for package, required_version in required_packages.items():
    try:
        installed_version = importlib.metadata.version(package)

        if installed_version != required_version:
            wrong_versions.append(
                f"{package}: installed {installed_version}, "
                f"required {required_version}"
            )
        else:
            print(f"[OK] {package} {installed_version}")

    except importlib.metadata.PackageNotFoundError:
        missing_packages.append(package)
        print(f"[MISSING] {package}")

# Stop execution if packages are missing or versions are incorrect
if missing_packages or wrong_versions:
    print("\nERROR: Python environment is not correctly configured.")

    if missing_packages:
        print("\nMissing packages:")
        for package in missing_packages:
            print(f"  - {package}")

    if wrong_versions:
        print("\nIncorrect package versions:")
        for error in wrong_versions:
            print(f"  - {error}")

    print("\nPlease install the required packages before running the script.")
    sys.exit(1)

print("\nAll required packages are installed with the correct versions.")
print("Starting CBCT segmentation...\n")

# CBCT segmentation code starts here
import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
import SimpleITK as sitk
from skimage.restoration import denoise_nl_means, estimate_sigma
from bm3d import bm3d
from skimage.filters import threshold_otsu, threshold_multiotsu
from scipy import ndimage
from skimage import exposure
import warnings
from scipy.interpolate import interp1d
warnings.filterwarnings("ignore")

bugs = False
plots = False
niigz = False
cpp = True


if niigz:
    filename = Path("./Data/...../00001.nii.gz")

    itkimage = sitk.ReadImage(filename)
    cbct_scan = sitk.GetArrayFromImage(itkimage).astype(np.float32)

    original_shape = np.asarray(cbct_scan.shape, dtype=np.int64)
    original_size = np.asarray(itkimage.GetSize(), dtype=np.int64)
    original_spacing = np.asarray(itkimage.GetSpacing(), dtype=np.float64)
    original_origin = np.asarray(itkimage.GetOrigin(), dtype=np.float64)
    original_direction = np.asarray(itkimage.GetDirection(), dtype=np.float64)


elif cpp: 
    
    ###########  cbct_scan and metadata from C++ ######################
    
    
    """
    C++ skal sende følgende data til Python:

    **1. CBCT volume (`cbct_scan`)
    - Datatype: `float32` (`float` i C++)
    - Dimensioner: `(Z, Y, X)`
    - Shape: `(751, 753, 753)` – for den oprindelige CBCT
        
    **2. Spacing (`spacing`)
    - Datatype: `float64` (`double` i C++)
    - Shape: `(3,)`
    - Akserækkefølge: `(X, Y, Z)`
    - Værdierne er voxelafstanden i mm langs hver akse.
    
    **3. Origin (`origin`)
    - Datatype: `float64` (`double` i C++)
    - Shape: `(3,)`
    - Akserækkefølge: `(X, Y, Z)`
    
    **4. Direction (`direction`)
    - Datatype: `float64` (`double` i C++)
    - Shape: `(9,)`
    - Format: 3×3 direction-matrix i row-major order.
    
    
    **Eksempel på metadata fra den nuværende CBCT:**
    
    ```python
    spacing = (0.08, 0.08, 0.08)
    
    origin = (0.0, 0.0, 0.0)
    
    direction = (
        -1.0, 0.0, 0.0,
         0.0,-1.0, 0.0,
         0.0, 0.0, 1.0
    )
    ```
  
    """
    
    
    cbct_scan = np.asarray(cbct_scan, dtype=np.float32)

    original_spacing = np.asarray(spacing, dtype=np.float64)
    original_origin = np.asarray(origin, dtype=np.float64)
    original_direction = np.asarray(direction, dtype=np.float64)
    
    ##########################################################################

    original_shape = np.asarray(cbct_scan.shape, dtype=np.int64)
    original_size = np.asarray(original_shape[::-1], dtype=np.int64)


    itkimage = sitk.GetImageFromArray(cbct_scan)
    itkimage.SetSpacing(tuple(original_spacing))
    itkimage.SetOrigin(tuple(original_origin))
    itkimage.SetDirection(tuple(original_direction))
    

def normalize_CBCT_scan(CBCT_scans):
    
    #Normalising scans
    CBCT_norm = (CBCT_scans - CBCT_scans.min()) / (CBCT_scans.max() - CBCT_scans.min())
    
    return CBCT_norm


def OUTSU_more_than_3_var(CBCT_scans, classes = 3):

    noisy = CBCT_scans
    flat = noisy.flatten()
    thresh_field = threshold_otsu(flat)

    # Get the background
    field_mask = noisy < thresh_field

    # Voxels which belong to the scan
    scan_voxels = noisy[~field_mask]

    # Multi-Otsu on scan
    thresh_scan = threshold_multiotsu(scan_voxels, classes=3)
    regions = np.digitize(scan_voxels, bins=thresh_scan)

    # Reconstruct 3D label map
    regions_volume_noisy = np.zeros_like(noisy, dtype=np.uint8)
    regions_volume_noisy[~field_mask] = regions
    
    return regions_volume_noisy, field_mask


# DOWNSAMPLE CBCT WITH SIMPLEITK
downsample_factor = 2
downsampled_size = np.ceil(
    original_size / downsample_factor
).astype(np.int64)


downsampled_spacing = original_spacing.copy()
valid = downsampled_size > 1
downsampled_spacing[valid] = (
    original_spacing[valid]
    * (original_size[valid] - 1)
    / (downsampled_size[valid] - 1)
)

itkimage_downsampled = sitk.Resample(
    itkimage,
    [int(v) for v in downsampled_size],
    sitk.Transform(),
    sitk.sitkLinear,
    original_origin,
    tuple(downsampled_spacing),
    original_direction,
    0.0,
    sitk.sitkFloat32
)

cbct_scan = sitk.GetArrayFromImage(itkimage_downsampled).astype(np.float32)


if bugs:
    # Find coordinates (z, y, x) where mask is True
    z_indices, y_indices, x_indices = np.where(cbct_scan)
    
    print("Original shape (z,y,x):", original_shape)
    print("Downsampled shape (z,y,x):", cbct_scan.shape)
    print("Original spacing (x,y,z):", original_spacing)
    print("Downsampled spacing (x,y,z):", downsampled_spacing)
    print("z min:", z_indices.min())
    print("z max:", z_indices.max())
    

# Dimensions of the downsampled CBCT-volume
Z, Y, X = cbct_scan.shape

z_min = 0
z_max = Z - 1

slice_step = 2

processed_z = np.arange(z_min, z_max + 1, slice_step)

n_slices = len(processed_z)

final_mask = np.zeros((n_slices, Y, X), dtype=np.uint8)


if bugs:
    print("Original CBCT shape:", original_shape)
    print("Downsampled CBCT shape:", cbct_scan.shape)
    print("Number of segmented slices:", n_slices)

# Segmenter every other slice
for idx, i in enumerate(processed_z):
    if bugs or plots:
        if i % 25 == 0:
            print(f"Processing downsampled slice: {i}/{Z-1}")

    Slide_nr = i

    cbct_scan_slide = cbct_scan[Slide_nr, :, :]

    # Continue with your existing segmentation code below...
    CBCT_norm = normalize_CBCT_scan(cbct_scan_slide)
    CBCT_norm = (CBCT_norm).astype(np.float32)

    NLM = np.zeros_like(cbct_scan_slide)
    bm4d_output = np.zeros_like(cbct_scan_slide)

    sigma_est = np.mean(estimate_sigma(CBCT_norm))
    NLM = denoise_nl_means(CBCT_norm, h=0.8 * sigma_est, fast_mode=True, sigma=sigma_est)

    bm4d_output = bm3d(NLM,sigma_psd = 0.08)


    # ---------- NONE FILTERED ----------
    regions_volume_noisy, field_mask = OUTSU_more_than_3_var(CBCT_norm, classes = 3)
    

    # ---------- FILTERED ----------
    regions_volume, field_mask_NLM = OUTSU_more_than_3_var(NLM, classes = 3)

    # ---------- BM4D MASK ----------
    regions_volume_bm4d, field_mask_BM4D  = OUTSU_more_than_3_var(bm4d_output, classes = 3)
       

    downsample_factor = 0.45
    
    # Convert to binary
    regions_volume_bm4d_dil = regions_volume_bm4d > 1
    
    # Downsample binary mask
    regions_volume_bm4d_small = ndimage.zoom(
        regions_volume_bm4d_dil.astype(np.uint8),
        zoom=downsample_factor,
        order=0  # Nearest neighbor, preserves binary values
    ).astype(bool)
    
    
    structure_2d = np.ones((10, 10), dtype=bool)
    
    for n in range(5):
    
        regions_volume_bm4d_small = ndimage.binary_dilation(
            regions_volume_bm4d_small,
            structure=structure_2d
        )
        regions_volume_bm4d_small = ndimage.binary_closing(
            regions_volume_bm4d_small
        )
        regions_volume_bm4d_small = ndimage.binary_fill_holes(
            regions_volume_bm4d_small
        )
        regions_volume_bm4d_small = ndimage.binary_closing(
            regions_volume_bm4d_small
        )
        regions_volume_bm4d_small = ndimage.binary_fill_holes(
            regions_volume_bm4d_small
        )
        
        regions_volume_bm4d_small = ndimage.binary_erosion(
            regions_volume_bm4d_small,
            structure=structure_2d
        )
        
        
    regions_volume_bm4d_dil = ndimage.zoom(
        regions_volume_bm4d_small.astype(np.uint8),
        zoom=(
            regions_volume_bm4d.shape[0] / regions_volume_bm4d_small.shape[0],
            regions_volume_bm4d.shape[1] / regions_volume_bm4d_small.shape[1]
        ),
        order=0
    ).astype(bool)
    
    # Ensure exactly the original dimensions
    regions_volume_bm4d_dil = regions_volume_bm4d_dil[
        :regions_volume_bm4d.shape[0],
        :regions_volume_bm4d.shape[1]
    ]
    
    # NLM +  bm4d -filtered CBCT-volume
    volume = bm4d_output.astype(np.float32)
    
    # Bone according to BM4D segmentation
    bone_bm4d = regions_volume_bm4d_dil > 0
    
    
    # Remove everything OUTSIDE the bone
    volume[~bone_bm4d] = 0
        
    # 3D CLAHE
    volume = np.clip(volume,0,1).astype(np.float32)
        
    clahe_3d = exposure.equalize_adapthist(
        volume,
        clip_limit  = 0.01,
        nbins=256
    )
     

    clahe_bm4d_output = bm3d(clahe_3d, sigma_psd=0.02)
    
    valid_mask = bone_bm4d.astype(bool)
    
    clahe_voxels = clahe_bm4d_output[valid_mask]
    
    thresholds = threshold_multiotsu(clahe_voxels, classes=3)
    
    clahe_contour = np.digitize(clahe_bm4d_output, bins=thresholds)
    
    segmented_clahe = np.where(valid_mask, clahe_contour + 1, 0)
    
    bone_clahe = segmented_clahe > 1
    
    segmented_clahe_overlap = bone_clahe & valid_mask
    
    segmented_clahe_overlap = segmented_clahe_overlap.astype(np.uint8)
        
    
    
    final_mask[idx, :, :] = segmented_clahe_overlap
    
    if plots and i % 25 == 0:
        plt.figure(figsize=(12,5))
        plt.subplot(1,3,1)
        plt.imshow(CBCT_norm, cmap="gray")
        plt.title("Non-filtered slice")
        plt.axis("off")
            
        plt.subplot(1,3,2)
        plt.imshow(NLM, cmap="gray")
        plt.title("NLM")
        plt.axis("off")
            
        plt.subplot(1,3,3)
        plt.imshow(bm4d_output, cmap="gray")
        plt.title("NLM + BM3")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
    
    

    
        plt.figure(figsize=(12,5))
        plt.subplot(1,3,1)
        plt.imshow(regions_volume_noisy, cmap="gray")
        plt.title("Label map (noisy)")
        plt.axis("off")
            
        plt.subplot(1,3,2)
        plt.imshow(regions_volume, cmap="gray")
        plt.title("Label map (filtered)")
        plt.axis("off")
        
        plt.subplot(1,3,3)
        plt.imshow(regions_volume_bm4d, cmap="gray")
        plt.title("Label map (Multi-Otsu on NLM + BM4D)")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
        
        
        

        plt.figure(figsize=(12,5))   
        plt.subplot(1,2,1)
        plt.imshow(regions_volume_bm4d, cmap="gray")
        plt.title("Label map (Multi-Otsu on NLM + BM4D)")
        plt.axis("off")
            
        plt.subplot(1,2,2)
        plt.imshow(regions_volume_bm4d_dil, cmap="gray")
        plt.title("Bianary + fill the holes on region volume BM4D")
        plt.axis("off")
        plt.tight_layout()
        plt.show()
        



        plt.figure(figsize=(12, 5))        
        plt.subplot(1, 4, 1)
        plt.imshow(segmented_clahe, cmap="gray", vmin=0, vmax=1)
        plt.title("CLAHE")
        plt.axis("off")
        
        plt.subplot(1, 4, 2)
        plt.imshow(clahe_3d, cmap="gray")
        plt.title("3D CLAHE")
        plt.axis("off")
        
        plt.subplot(1, 4, 3)
        plt.imshow(clahe_bm4d_output, cmap="gray")
        plt.title("clahe_bm4d_output")
        plt.axis("off")
        
        
        plt.subplot(1, 4, 4)
        plt.imshow(segmented_clahe_overlap, cmap="gray")
        plt.title("Multi-Otsu segmentation CLAHE")
        plt.axis("off")
        
        plt.tight_layout()
        plt.show()
        
        

# INTERPOLATE BETWEEN EVERY SECOND SLICE
mask = final_mask.astype(np.float32)
z_old = processed_z
z_new = np.arange(cbct_scan.shape[0])

interp = interp1d(
    z_old,
    mask,
    axis=0,
    kind="linear",
    bounds_error=False,
    fill_value=(mask[0], mask[-1])
)

mask_interp = interp(z_new)
bone_m = (mask_interp >= 0.5).astype(np.uint8)

if bugs:
    print("Mask before interpolation:", final_mask.shape)
    print("Mask after interpolation:", bone_m.shape)

if plots:
    z_test = cbct_scan.shape[0] // 2

    plt.figure(figsize=(10, 10))
    plt.imshow(cbct_scan[z_test], cmap="gray")
    plt.imshow(
        bone_m[z_test],
        cmap="autumn",
        alpha=0.4,
        interpolation="nearest"
    )
    plt.title(f"Downsampled CBCT + mask, slice {z_test}")
    plt.axis("off")
    plt.show()

mask_downsampled_image = sitk.GetImageFromArray(bone_m)
mask_downsampled_image.CopyInformation(itkimage_downsampled)

mask_image = sitk.Resample(
        mask_downsampled_image,
        itkimage,
        sitk.Transform(),
        sitk.sitkNearestNeighbor,
        0,
        sitk.sitkUInt8
)
    

bone_mask = sitk.GetArrayFromImage(mask_image)


###########  bone_mask is the mask that should go back to C++ ############

"""

Python returnerer den færdige bone_mask som uint8 i (Z,Y,X)-rækkefølge med den 
oprindelige CBCT-geometri. Værdierne er 0 for baggrund og 1 for knogle.

"""

bone_mask = np.ascontiguousarray(bone_mask, dtype=np.uint8)
##########################################################################

if bugs:
    print("Original CBCT shape:", original_shape)
    print("Final mask shape:", bone_mask.shape)
    print("Unique mask values:", np.unique(bone_mask))
    print("Number of foreground voxels:", np.count_nonzero(bone_mask))



if niigz:
    output_path = ("Segmented_bone_mask.nii.gz")
    sitk.WriteImage(mask_image, str(output_path))

