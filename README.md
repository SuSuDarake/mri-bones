# mri-bones

## Description
MICCAI 2024



## Installation
This code was tested on Ubuntu 22.4 using a python 3.8 pip environment, running on CUDA 11.8. 

##### Installing and Setting up the models:
```
git clone https://gitlab.inria.fr/varora/mri-bones.git
pip install -r requirements. txt
```
You should set up the SMPL(H) models in the data folder.Refer to [the data instructions](./deps/Readme.md).

You will also need to follow the installation process specified in the [data-processing Readme](./data_processing/README.md) to install nn-unet.
--> This should be it!

##### Troubleshooting
If the installation using the requirement file didn't work please refer [to the specific installation instructions](./deps/Readme.md). This project uses multiple dependancies (that should be intsalled using pip), but who knows!

## Usage
Run the skeleton fits for one subject:
```bash
python scripts/launch_osso_skel_smpl.py -p path/to/data -sid sid -g gender -o path/to/folder --just_fit_skel
```

Run the skeleton fits for the entire dataset:

```bash
python scripts/launch_osso_skel_smpl.py -p path/to/data -sid all -g None -o path/to/folder --just_fit_skel
```

Run the metrics evaluation:

```bash
python scripts/launch_osso_skel_smpl.py -p path/to/data -sid sid -g gender -o path/to/folder
```

Run the bone optimization:
```shell
scripts/launch_skel_to_bone_registration.py -p path_to_data -o output_folder_with skel/osso/opt_output -sid all -g None --batch_size 1 --optim_config optim_config
```

Run evaluation on the bone optimization:
```shell
scripts/launch_skel_to_bone_registration.py -p path_to_data -o output_folder_with skel/osso/opt_output -sid all -g None --batch_size 1 --optim_config optim_config --eval
```

Run the split generation and packaging:

```shell
scripts/package_data_for_mlp.py -p path_to_data -o output_folder_with skel/osso/opt_output --optim_config optim_config
```

Learn a joint regressor from the data:
```bash
python joint_reg/lin_regressor.py -i path/to/data/folder 
```

Compute metrics for predicted skeletons and/or for optimisation configs. The code will work if you specify every proposed option at the same time.
Metrics for predicted skeletons, where m are the metrics of interest with distance from prediction to groundtruth, and joint_distances from predicted to groundtruth :
```bash
python3.8 scripts/Compute_metrics.py -p path/to/dataset -g None -sid all -o /path/to/output -F -m distance joint_distance
```

You can add HIT folder path for the script to also compute the distances with the prediction from HIT (mountable from /media/veracrypt1/Datasets/HIT_inference/mri_bones_dataset/):
```bash
python3.8 scripts/Compute_metrics.py -p path/to/dataset -g None -sid all -o /path/to/output -F -m distance --hit_path /path/to/HIT
```

Metrics for the distance between the various SKEL fits and groudtruth, where you need to specify all the optimisation configuration that are of interest to you :
```bash
python3.8 scripts/Compute_metrics.py -p path/to/dataset -g None -sid all -o /path/to/output -F -oc results_optim_JointsDisplacement results_optim_JointsDisplacement_Poses_Betas_hierarchical results_optim_JointsDisplacement_Poses_Betas -m skel_optim_distance
```

Generate a PDF file with all the meshes and pointclouds from groundtruth, SMPL/freevert fit, and skel fits as well as distances between all of these and the groundtruth.
```bash
python3.8 scripts/Generate_PDF_metrics.py -p path/to/dataset -o /path/to/output -F (-sid AF)
```

Generate a table with the max distance to groundtruth for the skeleton of every optimisation fits to compare them directly.
```bash
python3.8 data-processing/Get_optimisation2gt_distances.py -p path/to/dataset -o /path/to/output -F
```
## Roadmap
- [ ] Complete pipeline with 1 subjects from existing dataset
- [ ] Create MPI dataset

## License
Apache 2.0


