import nibabel as nib
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import nibabel
import numpy as np
import mne
from mne.io.constants import FIFF
from mne.transforms import apply_trans
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import os
import math
import argparse
import tempfile
import shutil
from multiprocessing import Pool, cpu_count
import nibabel as nib
import numpy as np

def xyz_to_vox_coord_float(Torig, xyz):
    vox_coord = apply_trans(np.linalg.inv(Torig), xyz)
    return vox_coord


def bm_to_Torig_data(brainmask_file):
    """
    Load a brain-mask volume and return its transform matrix together with
    the image data.
    """
    def _looks_like_uncompressed_nifti(file_path):
        with open(file_path, 'rb') as f:
            header = f.read(4)
        if len(header) < 4:
            return False
        sizeof_hdr_le = int.from_bytes(header, byteorder='little')
        sizeof_hdr_be = int.from_bytes(header, byteorder='big')
        return sizeof_hdr_le == 348 or sizeof_hdr_be == 348

    temp_nifti_path = None
    try:
        brainmask = nib.load(brainmask_file)
        brainmask_data = brainmask.get_fdata()
    except nib.filebasedimages.ImageFileError as e:
        if brainmask_file.lower().endswith('.nii.gz') and _looks_like_uncompressed_nifti(brainmask_file):
            fd, temp_nifti_path = tempfile.mkstemp(suffix='.nii')
            os.close(fd)
            shutil.copyfile(brainmask_file, temp_nifti_path)
            brainmask = nib.load(temp_nifti_path)
            brainmask_data = brainmask.get_fdata()
        else:
            raise nib.filebasedimages.ImageFileError(
                f"Failed to load image: {brainmask_file}. Original error: {e}"
            ) from e
    finally:
        if temp_nifti_path and os.path.exists(temp_nifti_path):
            os.remove(temp_nifti_path)
    if brainmask_file.lower().endswith('.mgz'):
        Torig = brainmask.header.get_vox2ras_tkr()
    else:
        Torig = brainmask.affine.copy()
    
    return Torig, brainmask_data

def ras_sample(start_ras, end_ras, num_samples):
    """
    Sample evenly spaced RAS coordinates between the start and end points.
    """
    vector = end_ras - start_ras  
    step = vector / (num_samples - 1)  
    ras_sample_points = []  
    for i in range(num_samples):  
        ras_point = start_ras + i * step  
        ras_sample_points.append(ras_point)  
    
    return ras_sample_points
def get_vox_value(brainmask_data, vox_coord):  
    return brainmask_data[vox_coord[0], vox_coord[1], vox_coord[2]]

def trilinear_interpolation(brainmask_data, vox_coord):  
    x = vox_coord[0]
    y = vox_coord[1]
    z = vox_coord[2]
    x_floor, y_floor, z_floor = int(x), int(y), int(z)  
    coords = [  
        (x_floor,     y_floor,     z_floor),  
        (x_floor + 1, y_floor,     z_floor),  
        (x_floor,     y_floor + 1, z_floor),  
        (x_floor + 1, y_floor + 1, z_floor),  
        (x_floor,     y_floor,     z_floor + 1),  
        (x_floor + 1, y_floor,     z_floor + 1),  
        (x_floor,     y_floor + 1, z_floor + 1),  
        (x_floor + 1, y_floor + 1, z_floor + 1)  
    ]  
    values = [get_vox_value(brainmask_data, coord) for coord in coords] 
    val00 = values[0] + (x - x_floor) * (values[1] - values[0]) / 1  
    val01 = values[2] + (x - x_floor) * (values[3] - values[2]) / 1  
    val_z0 = val00 + (y - y_floor) * (val01 - val00) / 1  
    val10 = values[4] + (x - x_floor) * (values[5] - values[4]) / 1  
    val11 = values[6] + (x - x_floor) * (values[7] - values[6]) / 1  
    val_z1 = val10 + (y - y_floor) * (val11 - val10) / 1  
    result = val_z0 + (z - z_floor) * (val_z1 - val_z0) / 1  
      
    return result  

def vox_value_sample(T2_Torig, brainmask_data, ras_sample_points):
    vox_values = []
    for point in ras_sample_points:
        vox_coord = xyz_to_vox_coord_float(T2_Torig, point)
        vox_value = trilinear_interpolation(brainmask_data, vox_coord)
        vox_values.append(vox_value)
    # num_samples = len(vox_values)

    return vox_values

def find_key_points(data):
    """
    Find the key transition indices in a sampled intensity profile.

    Args:
        data: Sequence of sampled intensity values.

    Returns:
        A pair of indices. The first marks the strongest negative transition
        before the peak rise, and the second marks the strongest positive
        transition after trimming the first and last five samples.
    """
    data = np.array(data)
    
    max_positive_idx = None
    min_negative_idx = None
    if len(data) < 11:
        return [None, None]
    trim = 5
    middle_data = data[trim:-trim]
    derivative = np.diff(middle_data)
    if len(derivative) > 0:
        max_deriv_value = np.max(derivative)
        if max_deriv_value > 0:
            max_positive_idx_in_middle = np.argmax(derivative)
            max_positive_idx = max_positive_idx_in_middle + trim
    if max_positive_idx is not None and max_positive_idx > trim:
        segment = np.diff(data[trim:max_positive_idx])
        if len(segment) > 0:
            min_deriv_value = np.min(segment)
            if min_deriv_value < 0:
                min_negative_idx_in_segment = np.argmin(segment)
                min_negative_idx = min_negative_idx_in_segment + trim

    return min_negative_idx, max_positive_idx


# def find_key_points(data):
#     """
#     """
#     data = np.array(data)
#     max_positive_idx = None
#     min_negative_idx = None
#     if len(data) < 3:
#         return [None, None]
#     middle_data = data[1:-1]
#     derivative = np.diff(middle_data)
#     if len(derivative) > 0:
#         max_deriv_value = np.max(derivative)
#         if max_deriv_value > 0:
#             max_positive_idx_in_middle = np.argmax(derivative)
#             max_positive_idx = max_positive_idx_in_middle + 1
#         # else:
#         segment = np.diff(data[1:max_positive_idx])
#         if len(segment) > 0:
#             min_deriv_value = np.min(segment)
#             if min_deriv_value < 0:
#                 min_negative_idx_in_segment = np.argmin(segment)
#                 min_negative_idx = min_negative_idx_in_segment + 1
#     # if max_positive_idx is None:
    
#     # if min_negative_idx is None:
#     #     min_negative_idx = int(0.5 * max_positive_idx) if max_positive_idx > 0 else 1

#     return min_negative_idx, max_positive_idx



# def process_index(index, lh_w_v1, lh_p_v1, T2_Torig, T2_brainmask_data, num_samples, png_save_path_fold):
#     """
#     """
#     vox_coords = np.arange(num_samples)
#     T2_white_ras = lh_w_v1[index]
#     T2_pial_ras = lh_p_v1[index]
#     ras_sample_points = ras_sample(T2_white_ras, T2_pial_ras, num_samples)
#     vox_value_sample_points = vox_value_sample(T2_Torig, T2_brainmask_data, ras_sample_points, png_save_path)

#     data = vox_value_sample_points
#     split_points_index = find_key_points(data)
#     hypointense_layer_inner = ras_sample_points[split_points_index[0]]
#     hypointense_layer_outer = ras_sample_points[split_points_index[1]]

#     return hypointense_layer_inner, hypointense_layer_outer



# def find_mesh_point_ras_coord(lh_w_v1, lh_p_v1, T2_Torig, T2_brainmask_data, 
#                               num_samples=100):
#     """
#     """
#     length = len(lh_w_v1)
#     indices = range(length)

#     hypointense_layer_inner_list = []
#     hypointense_layer_outer_list = []
#     for index in indices:
#         hypointense_layer_inner, hypointense_layer_outer = process_index(
#             index, lh_w_v1, lh_p_v1, T2_Torig, T2_brainmask_data, num_samples
#         )
#         hypointense_layer_inner_list.append(hypointense_layer_inner)
#         hypointense_layer_outer_list.append(hypointense_layer_outer)
#     return (
#         np.array(hypointense_layer_inner_list),
#         np.array(hypointense_layer_outer_list)
#     )


def process_all_vertices_refined(lh_w_v1, lh_p_v1, T2_Torig, T2_brainmask_data, num_samples):
    n_vertices = len(lh_w_v1)
    inner_coords = np.full((n_vertices, 3), np.nan)
    outer_coords = np.full((n_vertices, 3), np.nan)
    all_ras_profiles = []
    valid_outer_rel = []          # max_idx / (N-1)
    valid_inner_local_rel = []    # min_idx / max_idx, only when both are valid.
    for i in range(n_vertices):
        ras_profile = ras_sample(lh_w_v1[i], lh_p_v1[i], num_samples)
        all_ras_profiles.append(ras_profile)

        vox_values = vox_value_sample(T2_Torig, T2_brainmask_data, ras_profile)
        min_idx, max_idx = find_key_points(vox_values)
        if max_idx is not None:
            outer_rel = max_idx / (num_samples - 1)
            valid_outer_rel.append(outer_rel)
            outer_coords[i] = ras_profile[max_idx]
        if min_idx is not None and max_idx is not None and max_idx > 0:
            inner_local_rel = min_idx / max_idx
            valid_inner_local_rel.append(inner_local_rel)
            inner_coords[i] = ras_profile[min_idx]
    if valid_outer_rel:
        median_outer_rel = np.median(valid_outer_rel)
    else:
        median_outer_rel = 0.7  # Fallback value.
        print("⚠️ Warning: No valid outer points! Using fallback=0.7")

    for i in range(n_vertices):
        if np.isnan(outer_coords[i, 0]):
            fill_outer_idx = int(round(median_outer_rel * (num_samples - 1)))
            fill_outer_idx = np.clip(fill_outer_idx, 1, num_samples - 2)
            outer_coords[i] = all_ras_profiles[i][fill_outer_idx]
    if valid_inner_local_rel:
        median_inner_local_rel = np.median(valid_inner_local_rel)
    else:
        median_inner_local_rel = 0.5  # Fallback: halfway to the outer index.
        print("⚠️ Warning: No valid inner points! Using local fallback=0.5")

    for i in range(n_vertices):
        if np.isnan(inner_coords[i, 0]):
            outer_ras = outer_coords[i]
            ras_profile = all_ras_profiles[i]
            distances = np.linalg.norm(ras_profile - outer_ras, axis=1)
            outer_idx = np.argmin(distances)
            fill_inner_idx = int(round(median_inner_local_rel * outer_idx))
            fill_inner_idx = np.clip(fill_inner_idx, 1, outer_idx-2)  # Keep the inner index inside the valid range.
            inner_coords[i] = ras_profile[fill_inner_idx]

    return inner_coords, outer_coords


def extract_signal_surfaces(white_file, pial_file, T2_file, num_samples, \
                                init_hypo_inner, init_hypo_outer):
    """
    Build the initial hypointense-band meshes from the white/pial surfaces
    and the T2 image.

    The method samples intensity profiles between paired surface vertices,
    detects key transition points, and reconstructs inner and outer meshes
    from those sampled locations.
    """
    # lh_w_v1, lh_w_f1 = nib.freesurfer.io.read_geometry(white_file)
    # lh_p_v1, lh_p_f1 = nib.freesurfer.io.read_geometry(pial_file)
    lh_w_v1, lh_w_f1, volume_info, create_stamp = nib.freesurfer.io.read_geometry(white_file,read_metadata=True, read_stamp=True)
    lh_p_v1, lh_p_f1, _, _ = nib.freesurfer.io.read_geometry(pial_file,read_metadata=True, read_stamp=True)
    T2_Torig, T2_brainmask_data = bm_to_Torig_data(T2_file)
    hypointense_layer_inner_list, hypointense_layer_outer_list = process_all_vertices_refined(
        lh_w_v1, lh_p_v1, T2_Torig, T2_brainmask_data, num_samples
    )
    # os.makedirs(output_file_path, exist_ok=True)
    # nib.freesurfer.io.write_geometry(init_hypo_inner, hypointense_layer_inner_list, lh_w_f1)
    # nib.freesurfer.io.write_geometry(init_hypo_outer, hypointense_layer_outer_list, lh_w_f1)
    nib.freesurfer.io.write_geometry(init_hypo_inner, hypointense_layer_inner_list, lh_w_f1, create_stamp, volume_info)
    nib.freesurfer.io.write_geometry(init_hypo_outer, hypointense_layer_outer_list, lh_w_f1, create_stamp, volume_info)

    print(f"Saved inner surface to: {init_hypo_inner}")
    print(f"Saved outer surface to: {init_hypo_outer}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process some freesurfer data.")
    parser.add_argument('--white', required=True, help='Path to the left hemisphere white matter surface file.')
    parser.add_argument('--pial', required=True, help='Path to the left hemisphere pial surface file.')
    parser.add_argument('--T2flair', required=True, help='Path to the T2 MRI file.')
    parser.add_argument('--init_hypo_inner', required=True, help='Output inner directory path.')
    parser.add_argument('--init_hypo_outer', required=True, help='Output outer directory path.')
    parser.add_argument('--num_samples', default=100, help='number of the sample points along the line')
    args = parser.parse_args()
    extract_signal_surfaces(args.white, args.pial, args.T2flair, args.num_samples, \
        args.init_hypo_inner, args.init_hypo_outer)
