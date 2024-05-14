import os
import pandas as pd
import numpy as np
import sys
sys.path.append('./')
from Check_bones_inside_mesh import get_pointcloud, get_mesh
from mri_bones.utils.process_geom import rudim_pointcloud, rudim_mesh, compare_bone_pcd_to_pcd_rudim
import open3d as o3d
import matplotlib.pyplot as plt
import torch
import tqdm

def filter_vertical_offset_mesh_pc(sample, threshold=0.02):
    # get point-cloud from sample
    pc = np.asarray(sample['body_cont_pc'])
    # get mesh and mesh-free-verts from sample
    mesh_verts_free = np.asarray(sample['smpl_dict']['verts_free'])
    v_pc = pc[:,2]
    v_mesh = np.sort(mesh_verts_free[:,2])
    v_offset = np.abs(v_pc[-1] - v_mesh[-1])
    if v_offset > threshold:
        return True, 1000*v_offset
    else:
        return False, 1000*v_offset

def teeth_to_lip_distance(sample, device):
    _,_,d,_ = compare_bone_pcd_to_pcd_rudim(vertices = sample['smpl_dict']['lips_verts'].vertices.to(torch.float32),
                                  points = sample['teeth_cont_pc'].points,
                                  device = device,
                                  dtype = torch.float32)
    
    d_mean = 1000*np.mean(d[0].tolist())
    # If d_mean>50 mm, then the teeth are not well aligned in the head, compared to the lips
    return d_mean

def skin_to_mesh_distance(sample, device):
    mesh = rudim_mesh(vertices = torch.Tensor(sample['smpl_dict']['verts_free']))
    pcd = rudim_pointcloud(points = torch.Tensor(sample['body_cont_pc']))
    _,_,_,d = compare_bone_pcd_to_pcd_rudim(vertices = mesh.vertices.to(torch.float32),
                                  points = pcd.points,
                                  device = device,
                                  dtype = torch.float32)
    d_mean = 1000*np.mean(d[0].tolist())
    return d_mean

if __name__=='__main__':
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    path = '/home/lchallie/Documents/Datasets/mounted_mri_bones/processed/segmented/'
    path_output = '/home/lchallie/Documents/Datasets/output_machann/'
    with open(os.path.join('data_processing','lips_segmentation_multi','inseam_lips.txt'),'r') as file:
        lips_verts = file.read()
        lips_verts = lips_verts.replace('[','').replace(']','')
        lips_verts = lips_verts.split(',')
        for i in range(len(lips_verts)):
            lips_verts[i] = int(lips_verts[i])

    df = pd.DataFrame(columns = ['Gender','Shift','Teeth','Skin'])
    with open(os.path.join('data_processing','data','blacklist.txt'),'r') as file:
        exclude = file.read()
        exclude = exclude.split('\n')
    with open(os.path.join(path,'empty_teeth.txt'),'r') as file:
        empty_teeth = file.read()
        empty_teeth = empty_teeth.split('\n')
    with open(os.path.join('joint_reg','data','v2','splits_hit','male', 'test.txt'),'r') as file:
        test_set = file.read()
        test_set = test_set.split('\n')
    with open(os.path.join('joint_reg','data','v2','splits_hit', 'female', 'test.txt'),'r') as file:
        test_set.extend(file.read().split('\n'))
    
    for gender in ['male','female']:
        for patient in tqdm.tqdm(os.listdir(os.path.join(path,gender))):
            if patient in exclude :
                continue
            path_patient = os.path.join(path, gender, patient)
            if not os.path.isdir(path_patient):
                continue
            pc = get_pointcloud(path_patient, 'BODY')
            

            mesh, _ = get_mesh(path_patient, )
            sample = {}
            sample['body_cont_pc'] = pc.points
            
            sample['smpl_dict'] = {}
            sample['smpl_dict']['verts_free'] = mesh.vertices
            sample['smpl_dict']['lips_verts'] = rudim_mesh(vertices = torch.Tensor(np.asarray(mesh.vertices)[lips_verts]))
            _,d =filter_vertical_offset_mesh_pc(sample)
            
            d_skin = skin_to_mesh_distance(sample, device)
            df.loc[patient, 'Shift'] = d #Shift in mm between the lowest point of the skin pointcloud and the lowest point of the registered mesh
            df.loc[patient, 'Gender'] = gender
            
            df.loc[patient, 'Skin'] = d_skin #Mean chamfer distance in mm between the skin registered mesh and the skin pointcloud

            if patient not in empty_teeth:
                pc_teeth = get_pointcloud(path_patient, 'Teeth')
                sample['teeth_cont_pc'] = rudim_pointcloud(points = torch.Tensor(pc_teeth.points))
                d_teeth = teeth_to_lip_distance(sample, device)
                df.loc[patient, 'Teeth'] = d_teeth # Mean chamfer distance in mm between the Teeth pointcloud and the lips of the skin registered mesh

    df.to_csv(os.path.join(path_output, 'Shifted_SMPL_list.csv'))
    if False:
        path = '/home/lchallie/Documents/Datasets/output_machann/'
        data = pd.DataFrame(columns = ['gender', 'patient', 'distance'])
        with open(os.path.join('/home/lchallie/Documents/leo/mri-bones-git/joint_reg/data/v2/splits_hit/','male', 'test.txt'),'r') as file:
            test_set = file.read()
            test_set = test_set.split('\n')
        with open(os.path.join('/home/lchallie/Documents/leo/mri-bones-git/joint_reg/data/v2/splits_hit/', 'female', 'test.txt'),'r') as file:
            test_set.extend(file.read().split('\n'))
        i=0
        for gender in ['male', 'female']:
            for patient in sorted(os.listdir(os.path.join(path, gender))):
                if patient not in test_set:
                    continue
                path_result = os.path.join(path, gender, patient, 'results')
                df = pd.read_csv(os.path.join(path_result, f'metrics_distance_{gender}_{patient}.csv'),sep = '\t', index_col=0, skiprows=1)
                data.loc[i, 'gender'] = gender
                data.loc[i,'patient'] = patient
                data.loc[i,'distance'] = df['s2m_max'].max()
                i+=1

        to_redo = data.loc[data['distance'] > 45,'patient']

        with open(os.path.join(path, 'shifted_SMPL_list.txt'), 'w') as file:
            file.write('\n'.join(to_redo.to_list()))