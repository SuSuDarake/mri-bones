#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jan  5 09:30:52 2024

@author: lchallie
"""
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
import torch
import os
import shutil
import pydicom
import yaml
from tqdm import tqdm
from pydicom import dcmread
import argparse
import numpy as np
import cv2
import json
import glob

def parse_config(config_file):
    """Parse the configuration file
    Args:
        config_file (str): path to the configuration file
    Returns:
        dict: configuration dictionary
    """
    with open(config_file) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config

def normalize_image_uint8(img):
    min_val = np.min(img)
    max_val = np.max(img)
    span = max_val - min_val
    if span == 0:
        span = 1
    return ((img.astype(float) - min_val) / span * 255).astype('uint8')

def mask2img(mask,palette):
    # ['black', 'gold', 'blue-grotto' 'chilli-pepper', 'mint-jelly', 'mint-jelly', 'mint-jelly','ivory','light-purple']
    # 8 color palette from here https://colorswall.com/fr/palette/171299
    # background,AT,VAT,LT,lung,teeth,tf,femur,pelvis
    
    if len(mask.shape) > 2:
        mask = mask[:, :, 0]
    rows = mask.shape[0]
    cols = mask.shape[1]
    image = np.zeros((rows, cols, 3))  # , dtype=np.uint8)
    
    for j in range(rows):
        for i in range(cols):
            if mask[j,i]>len(palette): #Si un pixel des labels de test vaut une valeur supérieure à la valeur maximum de l'entrainement, je place à 0 car valeur incertaine, cela a été corrigé dans la génération du dataset
                mask[j,i]=0
            
            image[j, i] = palette[mask[j, i]]
    return image            
            
def get_images(path,F):
    if len(os.listdir(path))!=0:
        if 'pred' not in os.listdir(path):
            os.mkdir(os.path.join(path,'pred'))
        elif len(os.listdir(os.path.join(path,'pred')))!=0 and F==False:
            print(f"Path {os.path.join(path,'pred')} not empty, use --force_recompute to delete folder content with new segmentation")
            return []
        elif F==True:
            for old_segmentation in os.listdir(os.path.join(path,'pred')):
                os.remove(os.path.join(path,'pred',old_segmentation))
        for elem in os.listdir(path):
           if 'png' in elem and os.path.isdir(os.path.join(path,elem)) and len(os.listdir(os.path.join(path,elem)))!=0:
                #return os.listdir(os.path.join(path,elem))
                return sorted(glob.glob(os.path.join(path,elem,'*.png')))

            
        for elem in os.listdir(path):
            if '.dcm' in elem:
                if 'dcm' not in os.listdir(path):
                    os.mkdir(os.path.join(path,'dcm'))
                shutil.move(os.path.join(path,elem),os.path.join(path,'dcm',elem))
        try:
            os.mkdir(os.path.join(path,'png'))
        except: #folders exist but empty
            pass
        if 'dcm' in os.listdir(path):
            dcm_folder='dcm'
        else:
            for folder in os.listdir(path):
                if 'dicom' in folder and os.path.isdir(os.path.join(path,folder)):
                    dcm_folder=folder
        for file in os.listdir(os.path.join(path,dcm_folder)):
            try:
                image=dcmread(os.path.join(path,dcm_folder,file),force=True).pixel_array
            except:
                ds=dcmread(os.path.join(path,dcm_folder,file),force=True)
                ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
                image=ds.pixel_array
            image=normalize_image_uint8(image)
            cv2.imwrite(os.path.join(path,'png',file.replace('.dcm','.png')),image)
        
        return sorted(glob.glob(os.path.join(path,'png','*.png')))
    else:
        return []

def ALL_folder_creation(path_patient,all_folders,bones_folders):
    
    
    for folder in ['Humerus','Radius-Ulna','ALL','multibone']:
        if folder not in os.listdir(path_patient):
            os.mkdir(os.path.join(path_patient,folder))
    
        
    
    for elem in os.listdir(path_patient):
        if 'png' in elem and os.path.isdir(os.path.join(path_patient,elem)):
            path_png=os.path.join(path_patient,elem)
    femur_counter = 0
    tibfib_counter = 0
    above_femur=False
    above_tibfib=False
    for i,file in enumerate(sorted(os.listdir(path_png))): 
        
        or_image=cv2.imread(os.path.join(path_png,file),cv2.IMREAD_GRAYSCALE)
        
        mask=np.zeros(or_image.shape)
        mask_all=np.zeros(or_image.shape)
        mask_bones=np.zeros(or_image.shape)
        
        
        
        tibfib_image = cv2.imread(os.path.join(path_patient,'Tibia-Fibula',file),cv2.IMREAD_GRAYSCALE)
        femur_image  = cv2.imread(os.path.join(path_patient,'Femur',file),cv2.IMREAD_GRAYSCALE)
        
        if np.count_nonzero(femur_image)>0:
            femur_counter+=1
        if np.count_nonzero(tibfib_image)>0:
            tibfib_counter+=1
        
        if above_tibfib==True:
            
            shutil.copy(os.path.join(path_patient,'Tibia-Fibula',file),os.path.join(path_patient,'Radius-Ulna',file))
            cv2.imwrite(os.path.join(path_patient,'Tibia-Fibula',file),mask)
        else:
            cv2.imwrite(os.path.join(path_patient,'Radius-Ulna',file),mask)
        
        if above_femur:
            shutil.copy(os.path.join(path_patient,'Femur',file),os.path.join(path_patient,'Humerus',file))
            cv2.imwrite(os.path.join(path_patient,'Femur',file),mask)
        else:
            cv2.imwrite(os.path.join(path_patient,'Humerus',file),mask)
        
        if i<len(os.listdir(path_png))-1:
            tibfib_image2=cv2.imread(os.path.join(path_patient,'Tibia-Fibula',sorted(os.listdir(path_png))[i+1]),cv2.IMREAD_GRAYSCALE)
            femur_image2=cv2.imread(os.path.join(path_patient,'Femur',sorted(os.listdir(path_png))[i+1]),cv2.IMREAD_GRAYSCALE)
            if tibfib_image.shape==tibfib_image2.shape: #Just check the shape of the two images, works with femur too
                if np.count_nonzero(tibfib_image)!=0 and np.count_nonzero(cv2.bitwise_and(tibfib_image,tibfib_image2))==0 and tibfib_counter>4:
                    above_tibfib=True
                if np.count_nonzero(femur_image)!=0 and np.count_nonzero(cv2.bitwise_and(femur_image,femur_image2))==0 and femur_counter>4:
                    above_femur=True
            
        # ToDo : implement a continuity verification to check if the bones from one image to another are linked, and if not, categorized in another 
        # if cv2.countNonZero(tibfib_image)!=0 and tibfib_counter<8 and above_tibfib==False:
        #     tibfib_counter+=1
        # elif cv2.countNonZero(tibfib_image)==0:
        #     tibfib_counter=0
        # else:
        #     above_tibfib=True
        
        
        
        
        # if cv2.countNonZero(femur_image)!=0 and femur_counter<8 and above_femur==False:
        #     femur_counter+=1
        # elif cv2.countNonZero(femur_image)==0:
        #     femur_counter=0
        # else:
        #     above_femur=True
            
        
            
            
        for folder in all_folders:
            
            mask_all=mask_all+cv2.imread(os.path.join(path_patient,folder,file), cv2.IMREAD_GRAYSCALE)
            
        cv2.imwrite(os.path.join(path_patient,'ALL',file),mask_all)
        
        for folder in bones_folders:
            
            mask_bones=mask_bones+cv2.imread(os.path.join(path_patient,folder,file), cv2.IMREAD_GRAYSCALE)
            
        cv2.imwrite(os.path.join(path_patient,'multibone',file),mask_bones)
    
    return

def make_prediction(path_patient,palette,F,all_folders,bones_folders):
    path_list=get_images(path_patient,F)
    
    data = {0 : (0.0,0.0,0.0)}
    
    for key in palette.keys():
        data[palette[key]['Pixel']]=tuple(palette[key]['value'])
              
    predictions=[]
    files_to_predict= [[chemin] for chemin in path_list]
    if len(files_to_predict)!=0:
        for file in files_to_predict:
            ad=os.path.split(file[0])[0].split('/')
            ad[-1]='pred'
            init_path='/'.join(ad)
            predictions.append(os.path.join(init_path,os.path.split(file[0])[1][:-4])) #We generate the name that prediction  will have, important to not include extension name that will be added by the predictor ->[:-4] removes extension .png that we are supposed to have
        
        predictor.predict_from_files(files_to_predict, predictions,overwrite=True)  
        
        for file in tqdm(os.listdir(os.path.join(path_patient,'pred'))):
            if file.endswith('.png'):
                mask=np.array(cv2.imread(os.path.join(path_patient,'pred', file), cv2.IMREAD_GRAYSCALE))
                image = mask2img(mask, data)
                if 'colored_masks' not in os.listdir(path_patient):
                    os.mkdir(os.path.join(path_patient,'colored_masks'))
                cv2.imwrite(os.path.join(path_patient,'colored_masks',file),255*cv2.cvtColor(np.float32(image), cv2.COLOR_RGB2BGR))
                for key in palette.keys():
                    if key=='Background':
                        continue
                    if key not in os.listdir(path_patient):
                        os.mkdir(os.path.join(path_patient,key))
                    b=np.where(mask==palette[key]['Pixel'],255,0)
                    
                    cv2.imwrite(os.path.join(path_patient,key,file),b)
                    
    ALL_folder_creation(path_patient,all_folders,bones_folders)
    
    
    return

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('-sid', type=str, default='-1')
    args = parser.parse_args()

    if 'data_processing' in os.listdir(os.getcwd()):
        config_file = os.path.join(os.getcwd(), 'data_processing', 'config.yaml')
    else:

        config_file = './config.yaml'
    config = parse_config(config_file)

    # if config['case'] == 'mri_bones':
    #     root_path = config['data_root']
    # elif config['case'] == 'mpi':
    #     root_path = config['data_root_mpi']

    # if 'processed' in os.listdir(root_path):
    #     data_path = os.path.join(root_path, 'processed', 'segmented')
    # else:
    #     data_path = root_path

    data_path = args.dataset_path

    model_path = config['nnUNet_results']
    force_recompute = args.force_recompute
    predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=torch.device('cuda', 0),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=True
            )
    predictor.initialize_from_trained_model_folder(
        model_path,
        use_folds=(0, ),
        checkpoint_name='checkpoint_final.pth',
    )
    
    with open(config['palette_color'],'r') as file:
        palette = json.load(file)
    
    
    bones_folders = ['Pelvis','Femur','Tibia-Fibula','Humerus','Radius-Ulna','Teeth']
   
    all_folders = palette.keys()
    
    if 'male' in os.listdir(data_path) and 'female' in os.listdir(data_path):
        for sex in ['male','female']:
            for patient in sorted(os.listdir(os.path.join(data_path,sex))):
                if os.path.isdir(os.path.join(data_path,sex,patient)):
                    if args.sid=='-1' or patient==args.sid:
                        path_patient=os.path.join(data_path,sex,patient)
                        make_prediction(path_patient,palette,force_recompute,all_folders,bones_folders)
                   
    else:
        for patient in sorted(os.listdir(os.path.join(data_path))):
            if os.path.isdir(os.path.join(data_path,patient)):
                if args.sid=='-1' or patient==args.sid:
                    print(patient)
                    path_patient=os.path.join(data_path,patient)
                    make_prediction(path_patient,palette,force_recompute,all_folders,bones_folders)