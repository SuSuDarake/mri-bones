import os
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import open3d as o3d
import numpy as np
import trimesh
import tqdm
import io
import torch
import sys
sys.path.append('./')
from mri_bones.utils.process_geom import open_pcd_from_path, compare_bone_pcd_to_pcd_rudim, merge_pointclouds_from_paths_forced, rudim_pointcloud, open_mesh_from_path, compare_bone_mesh_to_pcd
import pandas as pd
from mri_bones.utils.bones import *
import time
import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--dataset_path", "-p", type=str, required=True)
parser.add_argument("--sequence_id", "-sid", type=str, required=False)
parser.add_argument('-F', '--force_recompute', action='store_true',required=False)
parser.add_argument("--output_folder", "-o", type=str, required=False)
args = parser.parse_args()

path_output = args.output_folder
root_path = args.dataset_path
skel_distances = pd.DataFrame(columns = ['results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization',
                     'results_optim_JointsDisplacement_Poses_Betas', 
                     'results_optim_JointsDisplacement_Poses_Betas_hierarchical',
                         'results_optim_JointsDisplacement',
                         'results_optim_two_stage'])
# skin_distances = pd.DataFrame(columns = ['results_optim_JointsDisplacement', 
#                       'results_optim_JointsDisplacement_Poses_Betas', 
#                       'results_optim_JointsDisplacement_Poses_Betas_hierarchical',
#                           'results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization', 
#                           'results_optim_two_stage'])
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
with open(os.path.join('data_processing','data','blacklist.txt'),'r') as file:
        exclude = file.read()
        exclude = exclude.split('\n')

file = 'Optimisation_distances.csv'

if file in os.listdir(path_output) and args.force_recompute == False:
     print(f'{file} already exists in {path_output}, use -F to overwrite')
     exit()
for gender in ['male', 'female']:
    SKEL_BONE_SEG = PRECOMPUTED_SKEL_BONE_MASKS[gender]
    for patient in tqdm.tqdm(os.listdir(os.path.join(path_output, gender))):
        if patient not in os.listdir(os.path.join(root_path, gender)) or not os.path.isdir(os.path.join(root_path, gender, patient, 'pc')):
            continue
        if patient in exclude:
             continue
        path_patient = os.path.join(path_output, gender, patient)
        data_path = os.path.join(root_path, gender, patient, 'pc')
        pc_path = {}
        for bone in colour_bones.keys():
            pc_path[bone] = os.path.join(data_path, f"{bone}_CONTOUR_pc_corrected.ply")
        
        # skin_gt = open_pcd_from_path(os.path.join(data_path,'BODY_CONTOUR_pc_corrected.ply'))
        for optim in ['results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization',
                     'results_optim_JointsDisplacement_Poses_Betas', 
                     'results_optim_JointsDisplacement_Poses_Betas_hierarchical',
                         'results_optim_JointsDisplacement',
                         'results_optim_two_stage']:
            skel_path = os.path.join(path_patient, optim, 'skel_fit.ply')
            skin_path = os.path.join(path_patient, optim, 'skin_fit.ply')
            skel = open_pcd_from_path(skel_path)
            skin = open_pcd_from_path(skin_path)
            distance_skel = []
            for bone in colour_bones:
                combined_pcd_gt = open_pcd_from_path(pc_path[bone])
                
                
                _,_,d,_ = compare_bone_pcd_to_pcd_rudim(vertices = skel.points[ SKEL_BONE_SEG[bone]['mask_v'].to('cpu')], 
                                                                    points = combined_pcd_gt.points, device = device)
                # _,_,distance_skin,_ = compare_bone_pcd_to_pcd_rudim(vertices = skin.points, 
                #                                                     points = skin_gt.points, device = device)
                distance_skel.append(1000*d.max().tolist())
            
            skel_distances.loc[patient, optim] = np.max(distance_skel)
                # skin_distances.loc[patient, optim] = 1000*distance_skin.max().tolist()

skel_distances.to_csv(os.path.join(path_output,'Optimisation_distances.csv'))