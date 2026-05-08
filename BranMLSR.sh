#!/bin/bash

# Input arguments:
# SUBJECT_DIR stores the original NIfTI images.
# Result_Dir is the output directory.
# Code_Dir is the path to this project code.
SUBJECT_DIR=$1
Result_Dir=$2
Code_Dir=$3



# Configure FreeSurfer before running this script.
# Example:
#   export FREESURFER_HOME=/path/to/freesurfer
#   source "$FREESURFER_HOME/SetUpFreeSurfer.sh"
if [ -z "$FREESURFER_HOME" ]; then
    echo "Error: FREESURFER_HOME is not set. Please configure FreeSurfer first."
    exit 1
fi
source "$FREESURFER_HOME/SetUpFreeSurfer.sh"

# Activate the Python environment that contains the packages in requirements.txt.
# Example:
#   conda activate BrainMLSR


# Overall workflow:
# 1. Identify the input NIfTI files.
# 2. Prepare input T1 and T2-FLAIR files.
# 3. Skull stripping.
# 4. Optional resampling to 0.5 mm.
# 5. Register T1 to T2-FLAIR.
# 6. FreeSurfer reconstruction on T1.
# 7. Initial surface generation.
# 8. Surface refinement.

# Example input paths have been removed from the public version.

# ========================================================== 1. Identify T1 and T2-FLAIR NIfTI files =================================================================
T1Image=$(find "$SUBJECT_DIR" -iname "t1*.nii" -type f | head -n 1)
T2flair=$(find "$SUBJECT_DIR" -iname "t2*.nii" -type f | head -n 1)

echo "Subject Dir: $SUBJECT_DIR"
echo "Found T1 image: $T1Image"
echo "Found T2 Flair image: $T2flair"
echo "Result Dir: $Result_Dir"

if [ ! -f "$T1Image" ] || [ ! -f "$T2flair" ]; then
    echo "Missing T1 or T2 file in $SUBJECT_DIR"
    exit 1
fi

# Create the output directory.
mkdir -p "$Result_Dir"

# ========================================================== 2. Prepare input T1 and T2-FLAIR NIfTI files =================================================================
# Record the start time.
START_TIME_total=$(date +%s)
echo "Job started at: $(date)"

Image_Dir="$Result_Dir/mri" 
# Ensure the image output directory exists.
mkdir -p "$Image_Dir"

# Check that source files exist.
if [ ! -f "$T1Image" ]; then
    echo "Error: missing T1 source file: $T1Image"
    exit 1
fi

if [ ! -f "$T2flair" ]; then
    echo "Error: missing T2 FLAIR source file: $T2flair"
    exit 1
fi

T1Image_original="$Image_Dir/t1.nii.gz"
T2flair_original="$Image_Dir/t2_flair.nii.gz"

# Copy input images into the working directory.
echo "Copying the T1 image..."
cp -v "$T1Image" $T1Image_original

echo "Copying the T2 FLAIR image..."
cp -v "$T2flair" $T2flair_original

# Check whether the copy finished successfully.
if [ $? -eq 0 ]; then
    echo "Image copy completed. Saved to: $Image_Dir"
else
    echo "Copy failed. Please check permissions or disk space."
    exit 1
fi

T1Image_original="$Image_Dir/t1.nii.gz"
T2flair_original="$Image_Dir/t2_flair.nii.gz"

# # ========================================================== 3. Skull stripping ==========================================================================================
# mri_synthstrip -i input.nii.gz -o stripped.nii.gz
T1Image_brain="$Image_Dir/t1_brain.nii.gz"
T2flair_brain="$Image_Dir/t2_flair_brain.nii.gz"

mri_synthstrip -i "$T1Image" -o $T1Image_brain
mri_synthstrip -i "$T2flair" -o $T2flair_brain

if [ $? -eq 0 ]; then
    echo "Skull stripping completed."
else
    echo "Skull stripping failed."
    exit 1
fi

# If skull stripping is not needed, use the original images instead.
# T1Image_brain=$T1Image_original
# T2flair_brain=$T2flair_original

# ========================================================== 4. Resample T1 and T2-FLAIR to 0.5 mm (optional) ==========================================================================================
# CONVERT_T1_input_file=$T1Image_brain
# CONVERT_T1_output_file="$Image_Dir/T1_05.mgz"
# output_dir=$(dirname "$CONVERT_T1_output_file")
# mkdir -p "$output_dir"

# mri_convert "$CONVERT_T1_input_file" "$CONVERT_T1_output_file" -cs 0.5

# CONVERT_T2_input_file=$T2flair_brain
# CONVERT_T2_output_file="$Image_Dir/T2_05.mgz"
# output_dir=$(dirname "$CONVERT_T2_output_file")
# mkdir -p "$output_dir"

# mri_convert "$CONVERT_T2_input_file" "$CONVERT_T2_output_file" -cs 0.5

# if [ $? -eq 0 ]; then
# else
#     exit 1
# fi



CONVERT_T1_output_file=$T1Image_brain
CONVERT_T2_output_file=$T2flair_brain

# if [ $? -eq 0 ]; then
# else
#     exit 1
# fi


# ========================================================== 5. Register T1 to T2-FLAIR ==========================================================================================
echo "Starting T1-to-T2 FLAIR registration..."
REGISTER_SCRIPT_PATH="$Code_Dir/Step00_Register.py"
REGISTER_FIXED_IMAGE=$CONVERT_T2_output_file
REGISTER_MOVING_IMAGE=$CONVERT_T1_output_file
t1flair_register="$Image_Dir/T1_to_T2flair_registered.mgz"
output_dir=$(dirname "$t1flair_register")
mkdir -p "$output_dir"

python $REGISTER_SCRIPT_PATH --fixed $REGISTER_FIXED_IMAGE --moving $REGISTER_MOVING_IMAGE --output_dir $t1flair_register 

if [ $? -eq 0 ]; then
    echo "Finished T1-to-T2 FLAIR registration."
else
    echo "T1-to-T2 FLAIR registration failed."
    exit 1
fi

T1_use=$t1flair_register
T2flair_use=$CONVERT_T2_output_file

# ========================================================== 6. FreeSurfer reconstruction on T1 ==========================================================================================
START_TIME_freesurfer=$(date +%s)
echo "FreeSurfer job started at: $(date)"

echo "Starting FreeSurfer reconstruction on T1..."
export SUBJECTS_DIR="$Result_Dir/FreeSurfer" # Output directory for the FreeSurfer subject.
 
mkdir -p "$SUBJECTS_DIR"

FREESURFER_INPUT_FILE=$T1_use
SUBJECT_NAME="Subject"

recon-all -all -i "$FREESURFER_INPUT_FILE" -s "$SUBJECT_NAME" -openmp 8

if [ $? -eq 0 ]; then
    echo "Finished FreeSurfer reconstruction on T1."
else
    echo "FreeSurfer reconstruction on T1 failed."
    exit 1
fi

END_TIME_freesurfer=$(date +%s)
ELAPSED_TIME=$((END_TIME_freesurfer - START_TIME_freesurfer))

echo "freesurfer Job ended at: $(date)"
echo "freesurfer elapsed time: $ELAPSED_TIME seconds"


# ========================================================== 7. Initial hypointense layer surface ==========================================================================================
START_TIME_initial_surface=$(date +%s)
echo "Initial-surface job started at: $(date)"

LH_WHITE="$SUBJECTS_DIR/$SUBJECT_NAME/surf/lh.white"
LH_PIAL="$SUBJECTS_DIR/$SUBJECT_NAME/surf/lh.pial"
RH_WHITE="$SUBJECTS_DIR/$SUBJECT_NAME/surf/rh.white"
RH_PIAL="$SUBJECTS_DIR/$SUBJECT_NAME/surf/rh.pial"

START_TIME_granular=$(date +%s)
echo "Granular processing job started at: $(date)"

echo "Starting initial surface generation..."
Surf_Dir="$Result_Dir/surf"

mkdir -p $Surf_Dir

echo "Output directories ensured at $Surf_Dir"

echo "Starting right-hemisphere processing..."
python $Code_Dir/Step01_Surf_Initialization.py \
    --white  $RH_WHITE \
    --pial $RH_PIAL \
    --T2flair $T2flair_use \
    --init_hypo_inner $Surf_Dir/rh_init_hypo_layer.inner \
    --init_hypo_outer $Surf_Dir/rh_init_hypo_layer.outer \

echo "Finished right-hemisphere processing."

echo "Starting left-hemisphere processing..."
python $Code_Dir/Step01_Surf_Initialization.py \
    --white  $LH_WHITE \
    --pial $LH_PIAL \
    --T2flair $T2flair_use \
    --init_hypo_inner $Surf_Dir/lh_init_hypo_layer.inner \
    --init_hypo_outer $Surf_Dir/lh_init_hypo_layer.outer \

echo "Finished left-hemisphere processing."

if [ $? -eq 0 ]; then
    echo "Finished initial surface generation."
else
    echo "Initial surface generation failed."
    exit 1
fi

END_TIME_initial_surface=$(date +%s)
ELAPSED_TIME=$((END_TIME_initial_surface - START_TIME_initial_surface))

echo "initial surface Job ended at: $(date)"
echo "initial surface elapsed time: $ELAPSED_TIME seconds"


# ========================================================== 8. Final hypointense layer surface ==========================================================================================
START_TIME_refine_surface=$(date +%s)
echo "Refine-surface job started at: $(date)"

echo "Starting surface refinement..."


output_dir=$(dirname "$lh_granular_inner")
mkdir -p "$output_dir"

echo "Starting left-hemisphere surface refinement..."

python $Code_Dir/Step02_Surf_optimization.py \
    --white_surf $RH_WHITE --init_hypo_inner $Surf_Dir/rh_init_hypo_layer.inner --init_hypo_outer $Surf_Dir/rh_init_hypo_layer.outer --pial_surf $RH_PIAL \
    --T2_image $T2flair_use \
    --final_hypo_inner $Surf_Dir/rh_hypo_layer.inner --final_hypo_outer $Surf_Dir/rh_hypo_layer.outer

echo "Finished left-hemisphere surface refinement."


output_dir=$(dirname "$rh_granular_inner")
mkdir -p "$output_dir"

echo "Starting right-hemisphere surface refinement..."

python $Code_Dir/Step02_Surf_optimization.py \
    --white_surf $LH_WHITE --init_hypo_inner $Surf_Dir/lh_init_hypo_layer.inner --init_hypo_outer $Surf_Dir/lh_init_hypo_layer.outer --pial_surf $LH_PIAL \
    --T2_image $T2flair_use \
    --final_hypo_inner $Surf_Dir/lh_hypo_layer.inner --final_hypo_outer $Surf_Dir/lh_hypo_layer.outer

echo "Finished right-hemisphere surface refinement."

echo "Finished surface refinement."


if [ $? -eq 0 ]; then
    echo "Finished granular surface refinement."
else
    echo "Granular surface refinement failed."
    exit 1
fi


# # ========================================================== END  ==========================================================================================
END_TIME_total=$(date +%s)
ELAPSED_TIME=$((END_TIME_total - START_TIME_total))

echo "total ended at: $(date)"
echo "Total elapsed time: $ELAPSED_TIME seconds"
