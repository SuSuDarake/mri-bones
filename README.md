# mri-bones

## Description
MICCAI 2024



## Installation
This code was tested on Ubuntu 22.4 using a python 3.8 pip environment, running on CUDA 11.8. 

##### Installing and Setting up the models:
Firstly, we will just download all the dependencies :
```bash
git clone https://gitlab.inria.fr/varora/mri-bones.git
cd deps
git clone -b joints_opt https://github.com/MarilynKeller/SKEL
git clone -b skel https://github.com/MarilynKeller/aitviewer-skel.git
git clone https://github.com/MarilynKeller/OSSO
git clone https://github.com/MPI-IS/mesh.git
git clone https://github.com/MIC-DKFZ/nnUNet.git

```
Then, you need to install the requirements as well as Pytorch and Pytorch3d, in a new python3.9 environment (conda or venv). For conda, we can use :
```bash
conda create -n mribones python=3.9
conda activate mribones
pip3 install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
PYTORCH3D_NO_NINJA=1 pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

Afterward, we need to install SKEL, aitviewer-skel and OSSO :
```bash
cd deps/SKEL
pip install git+https://github.com/mattloper/chumpy 
pip install -e .
cd ..
cd aitviewer-skel 
pip install -e .
cd ..
cd OSSO
git clone https://github.com/silviazuffi/gloss_skeleton.git
pip install -r requirements.txt
cd ..
cd mesh
make all
```

You should set up the SMPL(H) models in the data folder. Refer to [the data instructions](./deps/Readme.md).

The last modulethat you should install is nnunetv2. In order to make the inference pipeline work, we need to add a few files to the imageio folder :
```bash
cp deps/reader_writer_registry.py deps/nnUNet/nnunetv2/imageio
cp deps/hit_png_reader_writer.py deps/nnUNet/nnunetv2/imageio
cd deps/nnUNet
pip install -e .
```

And finally, get the last required libraries :
```bash
pip install -r requirements.txt
```

--> This should be it!

##### Troubleshooting
If the installation using the requirement file didn't work please refer [to the specific installation instructions](./deps/Readme.md). This project uses multiple dependancies (that should be installed using pip), but who knows!

# Release

## Data
The data is releases in the file TODO. It has the following structure:

```
mri_bones_release/
├── male/
│ ├── subject_1/
│ │ ├── mri_smpl.ply
│ │ ├── skin_pc.ply
│ │ ├── multibone_pc.ply
│ │ ├── hit.ply
│ │ ├── osso.ply
│ │ ├── skel_mri.ply
│ │ └── skel.ply
│ ├── subject_2/
│ │ ├── mri_smpl.ply
│ │ ├── skin_pc.ply
│ │ ├── multibone_pc.ply
│ │ ├── hit.ply
│ │ ├── osso.ply
│ │ ├── skel_mri.ply
│ │ └── skel.ply
│ └── ...
├── female/
│ ├── subject_1/
│ │ ├── mri_smpl.ply
│ │ ├── skin_pc.ply
│ │ ├── multibone_pc.ply
│ │ ├── hit.ply
│ │ ├── osso.ply
│ │ ├── skel_mri.ply
│ │ └── skel.ply
│ ├── subject_2/
│ │ ├── mri_smpl.ply
│ │ ├── skin_pc.ply
│ │ ├── multibone_pc.ply
│ │ ├── hit.ply
│ │ ├── osso.ply
│ │ ├── skel_mri.ply
│ │ └── skel.ply
│ └── ...
```


This data can be re-computed with the scripts below


### Input
For each subject, we release:
- multi-bone pointclouds
- skin pointclouds
- SMPL fits to skin pointclouds (from HIT)

### Derivated data
Baseline models
  - Hit
  - OSSO
  - SKEL

These baselins are obtained running the folowing code
```
python ...
```

### MRI bones 
Fits to skin and bone pointclouds
- SKEL_mri

This data is produced by running
```
python
```

### Learning regressors
This code takes as input the SKEL_mri fits, 
with the adjusted joint locations and learn a new regressor for SKEL-J (old SKEL+ ?)

```
python learn_regressors
```

## Model with new regressors and dJ
The new model with the option to optimize the joints and the new regressors is here
- pkl?

## SKEL-J predictions
To run the new model on the data, run
```
python skel_j.py --all subjects TODO
```

## Evaluation

These scripts produce the figures and tables of the paper.
Figures are stored in the folder TODO

### Figure 1 right
```
python
```

### Figure 1 left
```
python
```


### Figure 2

```
python
```







## Pipeline Overview

- Segment a new dataset -> inference_nnunet.py
- Generate pointcloud with these segmentation -> process_machann_data.py
- Sanity check of bone pointclouds to mesh -> Check_bones_inside_mesh.py
- Fit a skeleton to a subject -> launch_osso_skel_smpl.py
- Run bone optimization -> launch_skel_to_bone_registration.py
- Evaluate the bone optimization -> launch_skel_to_bone_registration.py
- Generate a split and package it -> package_data_for_mlp.py
- Learn a joint regressor from the data -> lin_regressor.py
- Infer this joint regressor on the test set -> launch_osso_skel_smpl.py
- Evaluate all the generated skeletons -> Compute_metrics.py

## Usage
For every code below, -p is the path where you have a male and female folder that contains all the subjects.
##### Pointcloud creation
Codes to infer segmentations on a new dataset and generate pointclouds.
```bash
python3.9 data_processing/inference_nnunet.py -p path/to/data (-F) (-sid sid)
```

Code to create all the pointcloud in a pc folder.
```bash
python3.9 data_processing/process_machann_data.py -p path/to/data (-F) (-sid sid)
```

Code that will give a list of the bones outside the SMPL fit, per individual patients. If necessary, the debug option will give a vizualisation during the program execution of the points that are outside the SMPL mesh.
```bash
python3.9 data_processing/Check_bones_inside_mesh.py -p path/to/dataset (--debug)
```

##### Skeleton fitting
Run the skeleton fits for one subject:
```bash
python scripts/launch_osso_skel_smpl.py -p path/to/data -sid sid -g gender -o path/to/folder --just_fit_skel
```

Run the skeleton fits for the entire dataset:

```bash
python scripts/launch_osso_skel_smpl.py -p path/to/data -sid all -g None -o path/to/folder --just_fit_skel
```

Run the bone optimization:
```shell
python scripts/launch_skel_to_bone_registration.py -p path_to_data -o output_folder_with skel/osso/opt_output -sid all -g None --batch_size 1 --optim_config optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization
```

Run evaluation on the bone optimization:
```shell
python scripts/launch_skel_to_bone_registration.py -p path_to_data -o output_folder_with skel/osso/opt_output -sid all -g None --batch_size 1 --optim_config optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization --eval
```

Run the split generation and packaging:

```shell
python scripts/package_data_for_mlp.py -p path_to_data -o output_folder_with skel/osso/opt_output --optim_config optim_config
```

Learn a joint regressor from the data:
```bash
python joint_reg/lin_regressor.py -i path/to/data/folder 
```

Lanch inference on test set:
```bash
python scripts/launch_osso_skel_smpl.py -p path_to_data -sid all -g female/male --new_regressor path_to_regressor_pkl -o out_path --splits_path path_to_splits_folder
```

##### Metric computation
Compute metrics for predicted skeletons and/or for optimisation configs. The code will work if you specify every proposed option at the same time.
Metrics for predicted skeletons, where m are the metrics of interest with distance from prediction to groundtruth, and joint_distances from predicted to groundtruth :
```bash
python3.9 scripts/Compute_metrics.py -p path/to/dataset -g None -sid all -o /path/to/output -F -m distance joint_distance
```

You can add HIT folder path for the script to also compute the distances with the prediction from HIT (mountable from /media/veracrypt1/Datasets/HIT_inference/mri_bones_dataset/):
```bash
python3.9 scripts/Compute_metrics.py -p path/to/dataset -g None -sid all -o /path/to/output -F -m distance --hit_path /path/to/HIT
```

Metrics for the distance between the various SKEL fits and groudtruth, where you need to specify all the optimisation configuration that are of interest to you :
```bash
python3.9 scripts/Compute_metrics.py -p path/to/dataset -g None -sid all -o /path/to/output -F -oc results_optim_JointsDisplacement results_optim_JointsDisplacement_Poses_Betas_hierarchical results_optim_JointsDisplacement_Poses_Betas -m skel_optim_distance
```

Compute alternative metrics with the addition of the optimized bones as a model, for example for the *optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization* optimization scheme:
```bash
python 3.9scripts/compute_skel_metrics.py -p .PATH_TO_DATASET -g None -sid all -o path_yo_output_folder -F -oc optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization
```


##### Data vizualisation
Generate a PDF file with all the meshes and pointclouds from groundtruth, SMPL/freevert fit, and skel fits as well as distances between all of these and the groundtruth.
```bash
python3.9 scripts/Generate_PDF_optimizations.py -p path/to/dataset -o /path/to/output -F (-sid AF)
```

Generate a PDF file with all the boxplot distances from SMPL files to grountruth, and predicted bones by all methods to groundtruth. Gives more information than the previous vizualisation. You can study a specific subject, as well as run the code for the entire dataset with -dt.
```bash
python3.9 data-processing/Pickle_boxplot_distances.py -p path/to/dataset -o /path/to/output (-sid AF) (-dt)
```
## Roadmap
- [ ] Complete pipeline with 1 subjects from existing dataset
- [ ] Create MPI dataset

## License
Apache 2.0


