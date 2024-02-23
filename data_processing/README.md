# DATA processing for mri-bones
This part of the repo focuses on training a model to generate segmentations, arbitrate between the previous single bone segmentation and the current multibone segmentation, and generate pointclouds to be used further down the pipeline.

# Installation
This code was tested on both Python 3.8 and Python 3.10.
1. **Set-Up**

Once you have set up a Python environment, and cloned the repo, you can install the following requirement :
```
pip install -r requirements.txt
```
2. **Install nnUNet**

You now have all the required libraries, but you also need to install nnunet. 
```
git clone https://github.com/MIC-DKFZ/nnUNet.git
cd nnUNet
pip install -e .
```
Installing nnU-Net will add several new commands to your terminal. These commands are used to run the entire nnU-Net pipeline. The nnU-Net virtual environment must be activated when executing the commands. You can see what scripts/functions are executed by checking the entry_points in the setup.py file.

3. **Other dependencies**
```
pip install --upgrade git+https://github.com/FabianIsensee/hiddenlayer.git
pip isntall opencv-python
pip install git+https://github.com/facebookresearch/segment-anything.git
``` 

4. **Final steps for nnUNet**

nnU-Net requires some environment variables so that it always knows where the raw data, preprocessed data and trained models are. **Update your `.bashrc`**
```
export nnUNet_raw="[YOUR-ROOT]/nnUNet_raw"
export nnUNet_preprocessed="[YOUR-ROOT]/nnUNet_preprocessed"
export nnUNet_results="[YOUR-ROOT]/nnUNet_results"
```

# Usage
