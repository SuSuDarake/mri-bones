#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 23 12:52:08 2024

@author: lchallie
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

path='/home/lchallie/LaCie/Datasets/mri_bones_dataset2/processed/segmented/'
bones=['Femur','Tibia-Fibula','Pelvis','Humerus','Radius-Ulna']
for gender in ['male','female']:
    print(gender)
    for patient in sorted(os.listdir(os.path.join(path,gender))):
        path_patient = os.path.join(path,gender,patient)
        
        for bone in bones:
            n=0
            idx=0
            for i,file in enumerate(sorted(os.listdir(os.path.join(path_patient,bone)))):
                
                image=plt.imread(os.path.join(path_patient,bone,file))
                if np.any(image) and n==0:
                    n=1
                elif not np.any(image) and n==1:
                    n=2
                    idx=i
                elif np.any(image) and n==2:
                    print(bone,patient)
                    break
                
                if n==2 and i>idx+5:
                    break
                
        