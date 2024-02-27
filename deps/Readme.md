## Troubleshooting installation :|

If the requirements did not run, this means two things (or multiple things, but you're only get help if these are the two cases):

* **Your CUDA version, pytorch, pytorch3D ... are not compatible**: First identify your CUDA supported version (if you don't have the cuda toolkit installed on your computer, do install it) by running `nvcc --version`, for example it could read 11.8. Go to [this website](https://pytorch.org/get-started/locally/) and identify in the list the appropriate pip command, for example for CUDA 11.8 you'll have to run

```bash
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
PYTORCH3D_NO_NINJA=1 pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

* **A dependacy did not get installed**: Let's do it ourselves (if you are able to identify the dependacy that fails, install just that!):

Clone and install [SKEL](https://github.com/MarilynKeller/SKEL?tab=readme-ov-file#installation), [ait-viewer-skel](https://github.com/MarilynKeller/aitviewer-skel) and [OSSO](https://github.com/MarilynKeller/OSSO/blob/main/installation.md), **in that order, by following their respective installation guides**. 

Start by installing skel, and using the same environement to install the rest as so:

```bash
cd deps/
git clone https://github.com/MarilynKeller/SKEL
cd SKEL
pip install -U pip   
python3.8 -m venv skel_venv
source skel_venv/bin/activate
pip install git+https://github.com/mattloper/chumpy 
pip install -e .
```
###### Downloading SKEL

Create an account on https://skel.is.tue.mpg.de/ (Necessary for the download to work).

Then download the SKEL model from the download page with the "Download Models" button. Extract the downloaded folder and edit the file SKEL/skel/config.py to specify the folder containing the downloaded SKEL model folder: `skel_folder = '/path/to/skel_models_v1.0`


After that install ait-viewer:

```bash
cd ..
git clone https://github.com/MarilynKeller/aitviewer-skel.git
cd aitviewer-skel 
pip install -e .
```
To set up paths SMPL and SMPLX look at [these instruction](https://github.com/MarilynKeller/aitviewer-skel?tab=readme-ov-file#installation) 

And then, install OSSO (**Do not forget to download all the necessary data from OSSO repository**):

```bash
cd ..
git clone https://github.com/MarilynKeller/OSSO
pip install -r requirements.txt
git clone https://github.com/MPI-IS/mesh.git
cd /path/to/mesh
make all
```
