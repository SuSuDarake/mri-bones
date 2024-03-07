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
You should set up the SMPL(H) models in the data folder.Refer to [the data instrcutions](./deps/Readme.md).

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

Compute the metrics for distances with optim configurations->Verify that only line 419 metrics = {'skel_optim_distance':['mean','max']} is uncommented, comment other metrics if they are not needed. You can add other results_optim. Two boxplot will be created, save them if necessary, they could be overwritten otherwise.
```bash
python3.8 scripts/Compute_metrics.py -p path/to/dataset -g None -sid all -o /path/to/output -F -oc results_optim_JointsDisplacement results_optim_JointsDisplacement_Poses_Betas_hierarchical
```



## Roadmap
- [ ] Complete pipeline with 1 subjects from existing dataset
- [ ] Create MPI dataset

## License
Apache 2.0


