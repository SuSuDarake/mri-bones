<div align="center">
  <h1>On predicting 3D bone locations inside the human body</h1>

  <p style="font-size:1.2em">
    <a href="https://github.com/adakri"><strong>Abdelmouttaleb Dakri</strong></a> ·
    <a href="https://theboxtroll.com/vaibhav/"><strong>Vaibhav Arora</strong></a> ·
    <a href="linkedin.com/in/léo-challier-8a82ba160"><strong>Léo Challier</strong></a> ·
    <a href="https://marilynkeller.github.io/"><strong>Marilyn Keller</strong></a><br> 
    <a href="https://ps.is.mpg.de/person/black"><strong>Michael J. Black</strong></a> · 
    <a href="https://morpheo.inrialpes.fr/people/pujades/"><strong>Sergi Pujades</strong></a> ·
  </p>

  <p align="center" style="margin: 2em auto;">
    <a href='https://google.com/' style='padding-left: 0.5rem;'><img src='https://img.shields.io/badge/On%203D%20Bone-8A2BE2' alt='Project Page'></a>
    <a href='https://arxiv.org/'><img src='https://img.shields.io/badge/arXiv-Paper_PDF-red?style=flat&logo=arXiv&logoColor=green' alt='Paper PDF'></a>
  </p>

  <p align="center" style="font-size:16px">Official code for MRI-Bones (MICCAI 2024), This project predicts bone locations using external 3D body surface data. Traditional methods rely on 2D data or pseudo-ground truth, lacking precise validation. We enhance the SKEL model into SKEL+ for better bone fitting accuracy using segmented skin and bone data from 3D MRI scans.</p>
  <p align="center">
    <img src="media/teaser.png" />
  </p>
</div>

Table of contents
-----
  * [Installation](#Installation)
  * [Data](#Data)
  * [Method](#Method)
    * [Ground-truth MRI Bones](#MRI-Bones)
    * [Learning Regressors](#Learning-regressors)
    * [SKEL-J](#SKEL-J)
  * [Evaluation](#Evaluation)
    * [Baselines](#Run-Baselines)
    * [Compute Metrics](#Compute-Metrics)
    * [Visualize](#Visualize)
  * [Acknowledgements](#Acknowledgements)
  * [Citation](#Citation)
  * [License](#License)
------

## Installation
This code was tested with:
- Ubuntu 22.4
- CUDA 11.8
- python 3.9 

##### Installing and Setting up the models:
Create the environment with conda as follows:
```bash
conda create -n mribones python=3.9
conda activate mribones
pip3 install --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
PYTORCH3D_NO_NINJA=1 pip install "git+https://github.com/facebookresearch/pytorch3d.git"
pip install -r requirements.txt
```

Get the main code and dependencies (SKEL, SKEL-aitviewer, OSSO, psbody-mesh):
```bash
git clone https://gitlab.inria.fr/varora/mri-bones.git
cd deps
git clone -b joints_opt https://github.com/MarilynKeller/SKEL
git clone -b skel https://github.com/MarilynKeller/aitviewer-skel.git
git clone https://github.com/MarilynKeller/OSSO
git clone https://github.com/MPI-IS/mesh.git
```
Next install the dependencies:
```bash
cd deps/SKEL
git checkout b978c744d2271dfb3c80fc667518c4645b5e638c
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

After installation, please make sure to install the appropriate models for SKEL and OSSO in their respective repositories in [the troubleshooting section](./deps/Readme.md)

## Release To-Do
- [ ] fix input and out to all sripts to respect new data structure
- [ ] set up the SMPL(H)/SKEL/OSSO models in a specific data folder
- [ ] upload release data and add link
- [ ] decide if to keep freeverts (not needed but assert in legacy SKEL code)
- [ ] confirm with abdel if individual bone pc are also needed (pelvis, femur, humerus,...): `Line 159: mri-bones/core/skeleton_inf.py`
- [ ] lin_regressor.py requires splits files in results/packaged_data/. Redirect this path
- [ ] launch_osso_skel_smpl.py for new_regressors is run individually for each gender. It required the splits path explicitly. This can be improved
- [ ] adjust dataloader path to access release structure - for all methods, call the same get_pc, get_skin_pc.... For input and output
- [ ] Run hit with and without freeverts on test subjects
- [ ] Merge validation into train once old results reproduced (or remove because we dont use validation set)
- [ ] add links to data/pelvis_nosacrum_face_indices_female.pkl.. if needed

# Data
The data is available for download [HERE](link). For each subject, we release:
- Input
  - multibone skeleton pointclouds
  - skin pointclouds
  - SMPL fits to skin pointclouds (from HIT)
  - SKEL_mri fits


For the test set we release
- Derivated data (baselines)
   - HIT output skeleton mesh
   - OSSO output skeleton mesh
   - SKEL output skeleton mesh
   - SKEL_J output skeleton mesh

It has the following structure:
```
mri_bones_release/
├── train/
  ├── male/
  │ ├── SID_train_1/
  │ │ ├── per_part_pc
  │ │ │     ├── Femur_pc.ply
  │ │ │     ├── Humerus_pc.ply
  │ │ │     ├── Pelvis_pc.ply
  │ │ │     ├── Radius-Ulna_pc.ply
  │ │ │     └── Tibia-Fibula_pc.ply
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ └── skel_mri.ply
  │ ├── SID_train_2
  │ │ ├── per_part_pc
  │ │ │     ├── Femur_pc.ply
  │ │ │     ├── ...
  │ │ │     └── Tibia-Fibula_pc.ply
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ └── skel_mri.ply
  │ └── ...
  ├── female/
  │ ├── SID_train_1/
  │ │ ├── per_part_pc
  │ │ │     ├── Femur_pc.ply
  │ │ │     ├── ...
  │ │ │     └── Tibia-Fibula_pc.ply
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ └── skel_mri.ply
  │ ├── SID_train_2/
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ └── skel_mri.ply
  │ └── ...
├── test/
  ├── male/
  │ ├── SID_test_1/
  │ │ ├── per_part_pc
  │ │ │     ├── Femur_pc.ply
  │ │ │     ├── ...
  │ │ │     └── Tibia-Fibula_pc.ply
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ ├── skel_mri.ply
  │ │ ├── hit.ply
  │ │ ├── osso.ply
  │ │ │── skel.ply
  │ │ └── skel_J.ply
  │ ├── SID_test_2/
  │ │ ├── per_part_pc
  │ │ │     ├── Femur_pc.ply
  │ │ │     ├── ...
  │ │ │     └── Tibia-Fibula_pc.ply
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ ├── skel_mri.ply
  │ │ ├── hit.ply
  │ │ ├── osso.ply
  │ │ │── skel.ply
  │ │ └── skel_J.ply
  │ └── ...
  ├── female/
  │ ├── SID_1/
  │ │ ├── per_part_pc
  │ │ │     ├── Femur_pc.ply
  │ │ │     ├── ...
  │ │ │     └── Tibia-Fibula_pc.ply
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ ├── skel_mri.ply
  │ ├── SID_2/
  │ │ ├── per_part_pc
  │ │ │     ├── Femur_pc.ply
  │ │ │     ├── ...
  │ │ │     └── Tibia-Fibula_pc.ply
  │ │ ├── mri_smpl.ply
  │ │ ├── skin_pc.ply
  │ │ ├── multibone_pc.ply
  │ │ ├── skel_mri.ply
  │ └── ...

```

where,
- **skin_pc.ply**: pointcloud of the skin

- **mri_smpl.ply**: SMPL fits to the skin pointclouds

- **multibone_pc.ply**: pointcloud of the multibone skeleton

- **skel_mri.ply**: registered SKEL mesh to the pointcloud of the multibone skeleton which forms the GT to learn new joint regressors

- **skel_J.ply**: prediction obtained with the new SKEL_J model (with new joint regressor) 

- **hit.ply**: skeleton mesh from the HIT baseline

- **osso.ply**: skeleton mesh from the OSSO baseline

- **skel.ply**: skeleton mesh from the SKEL baseline

- **./per_part_pc**: pointcloud of per part bone

**NOTE**: from here on, we refer to this directory where the `male` and `female` folders of the downloaded data reside as `[INPUT-DATA-ROOT]`.
Furthermore, each subject has a `[GENDER]` in `['male', 'female']` and a subject ID `[SID]` given by the folder name.

# Method
### MRI-Bones
### Run Baselines
For a given subject with `[GENDER]` and `[SID]`, the baselines (OSSO and SKEL) can be obtained from:
```
python scripts/launch_osso_skel_smpl.py -p [INPUT-DATA-ROOT] -sid [SID] -g [GENDER] -o [OUTPUT-RESULTS-PATH] --just_fit_skel
```
- OSSO: given the SMPL mesh, we fit STAR and infer the OSSO skeleton, which is saved in `[OUTPUT-RESULTS-PATH]/[GENDER]/[SID]/osso/mri_smpl_skel_posed.ply`

- SKEL: using the existing joint regressors from SKEL (see: `./deps/models/skel_model_v1.1/skel_{GENDER}.ply`), given the SMPL mesh, we infer the SKEL skeleton, which is saved in `[OUTPUT-RESULTS-PATH]/[GENDER]/[SID]/skel/skel_inf.ply`

To run the script for all subjects, use:
```
python scripts/launch_osso_skel_smpl.py -p [INPUT-DATA-ROOT] -sid all -g None -o [OUTPUT-RESULTS-PATH] --just_fit_skel
```

To get the ground-truth skeleton mesh `skel_mri.ply` to compare against, we optimize SKEL to fit to the GT multibone pointcloud.
Run the following:
```
python scripts/launch_skel_to_bone_registration.py -p [INPUT-DATA-ROOT] -o [OUTPUT-RESULTS-PATH] -sid [SID] -g [GENDER] --batch_size 1 --optim_config optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization
```
This ground-truth is saved in `[OUTPUT-RESULTS-PATH]/[GENDER]/[SID]/optim_{OPTIM-CONFIG}/skel_mri.ply`

### Learning regressors
We first package the data:
```
python scripts/package_data_for_mlp.py -p [INPUT-DATA-ROOT] -o [OUTPUT-RESULTS-PATH] --optim_config optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization
```
The packaged data is saved to `[OUTPUT-RESULTS-PATH]/packaged_data/optim_{OPTIM-CONFIG}/` which is used to learn the regressor using:
```
python joint_reg/lin_regressor.py -i [OUTPUT-RESULTS-PATH]/packaged_data -n dj
```
This code takes as input the `skel_mri` fits, with the adjusted joint locations and learn a new regressor for `SKEL+`. The new regressors
are saved in `[OUTPUT-RESULTS-PATH]/regressors/dj_{GENDER}_lin_regressor.pkl`

### SKEL-J
Finally, to run SKEL with the new regressors i.e. SKEL-J on the test data for given gender `[GENDER]`, run:
```
python scripts/launch_osso_skel_smpl.py -p [INPUT-DATA-ROOT] -sid all -g [GENDER] -o [OUTPUT-RESULTS-PATH] --new_regressor [PATH-TO-dj_{GENDER}_lin_regressor.pkl]
```

# Evaluation

### Compute Metrics
Compute metrics with the addition of the optimized bones as a model:

```bash
python scripts/Compute_metrics.py -p PATH_TO_DATASET -sid all -g None -o path_yo_output_folder --hit_path path_to_hit_inference_folder --optim_config optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization
```


### Visualize
These scripts produce the figures and tables of the paper. Figures are stored in the folder TODO
#### Figure 1 in main 
```
python visualization/fig_1_main.py
```

####  Figure 2 right in main
```
python visualization/fig_2_right_main.py
```

#### Figure 3 main / Figure 2 supmat
```
python visualization/fig_3_main-fig_2_supmat.py
```

#### Figure 5 main
```
python visualization/fig_5_main.py
```

#### Figure 3 supmat
```
python visualization/fig_3_supmat.py
```

# Acknowledgements
Apache 2.0

# Citation
```
@inproceedings{MICCAI:2024,
  title = {On predicting 3D bone locations inside the human body},
  author = {Dakri, Abdelmouttaleb and Arora, Vaibhav and Challier, Léo and Keller, Marilyn and and Black, Michael J. and Pujades, Sergi},   
  booktitle = {26th International Conference on Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  month = oct,
  year = {2024},
  month_numeric = {NA}}
```

# License
Apache 2.0

