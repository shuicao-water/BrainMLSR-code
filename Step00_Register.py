import os
import ants
import argparse
import shutil
import numpy as np
import pandas as pd

def copy_transform_files(transform_paths, output_dir):
    """
    Copies transformation files to a specified directory.
    
    Parameters:
    transform_paths (list of str): List of file paths to be copied.
    output_dir (str): Directory to copy files to.
    """
    for i, transform_path in enumerate(transform_paths):
        # Generate output filename
        transform_filename = os.path.basename(transform_path)
        output_path = os.path.join(output_dir, transform_filename)
        
        # Copy the file
        if os.path.exists(transform_path):
            shutil.copy(transform_path, output_path)
            print(f"Copied {transform_path} to {output_path}")
        else:
            print(f"File does not exist: {transform_path}")


def ensure_output_dir_exists(output_dir):
    """
    Ensure that the output directory exists, creating it if needed.
    """
    if not os.path.exists(output_dir):
        print(f"Output directory '{output_dir}' does not exist. Creating it...")
        try:
            os.makedirs(output_dir, exist_ok=True)
            print(f"Output directory '{output_dir}' was created successfully.")
        except Exception as e:
            print(f"Failed to create output directory '{output_dir}': {e}")
    else:
        print(f"Output directory '{output_dir}' already exists.")


def main():
    parser = argparse.ArgumentParser(description="Perform image registration using ANTs.")
    parser.add_argument('--fixed', type=str, required=True, help='Path to the fixed image.')
    parser.add_argument('--moving', type=str, required=True, help='Path to the moving image.')
    parser.add_argument('--output_dir', type=str, required=True, help='Path to the output directory.')
    # parser.add_argument('--fwd_dir', type=str, required=True, help='Path to the forward transforms directory.')
    # parser.add_argument('--inv_dir', type=str, required=True, help='Path to the inverse transforms directory.')

    args = parser.parse_args()
    fixed_image = ants.image_read(args.fixed)
    moving_image = ants.image_read(args.moving)
    registration_result = ants.registration(fixed=fixed_image, moving=moving_image, type_of_transform='Rigid')
    moving_basename = os.path.splitext(os.path.basename(args.moving))[0]
    fixed_basename = os.path.splitext(os.path.basename(args.fixed))[0]
    # ensure_output_dir_exists(args.output_dir)
    # # warpedmovout warpedmovout: Moving image warped to space of fixed image.
    # if 'warpedmovout' in registration_result:
    #     ants.image_write(registration_result['warpedmovout'], os.path.join(args.output_dir, f'{moving_basename}_to_{fixed_basename}_registered.nii'))
    # print("success write warpedmovout")

     # warpedmovout warpedmovout: Moving image warped to space of fixed image.
    if 'warpedmovout' in registration_result:
        ants.image_write(registration_result['warpedmovout'], args.output_dir)
    print("success write warpedmovout")




    # # warpedfixout: Fixed image warped to space of moving image
    # if 'warpedfixout' in registration_result:
    #     ants.image_write(registration_result['warpedfixout'], os.path.join(args.output_dir, f'{fixed_basename}_to_{moving_basename}_registered.nii'))
    # print("success write warpedfixout")
    # if 'fwdtransforms' in registration_result:
    #     copy_transform_files(registration_result['fwdtransforms'], args.fwd_dir)

    # if 'invtransforms' in registration_result:
    #     copy_transform_files(registration_result['invtransforms'], args.inv_dir)



if __name__ == "__main__":
    main()
