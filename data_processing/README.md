# DATA processing for mri-bones

Add how to install conda env
3. **Install nnUNet**
```
git clone https://github.com/MIC-DKFZ/nnUNet.git
cd nnUNet
pip install -e .
```
Installing nnU-Net will add several new commands to your terminal. These commands are used to run the entire nnU-Net pipeline. The nnU-Net virtual environment must be activated when executing the commands. You can see what scripts/functions are executed by checking the entry_points in the setup.py file.

4. **Other dependencies**
```
pip install --upgrade git+https://github.com/FabianIsensee/hiddenlayer.git
pip isntall opencv-python
pip install git+https://github.com/facebookresearch/segment-anything.git
``` 

5. nnU-Net requires some environment variables so that it always knows where the raw data, preprocessed data and trained models are. **Update your `.bashrc`**
```
export nnUNet_raw="[YOUR-ROOT]/nnUNet_raw"
export nnUNet_preprocessed="[YOUR-ROOT]/nnUNet_preprocessed"
export nnUNet_results="[YOUR-ROOT]/nnUNet_results"
```