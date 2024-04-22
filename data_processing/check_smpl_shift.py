import os
import pandas as pd
import numpy as np
from Check_bones_inside_mesh import get_pointcloud, get_mesh
import matplotlib.pyplot as plt

def filter_vertical_offset_mesh_pc(sample, threshold=0.02):
    # get point-cloud from sample
    pc = np.asarray(sample['body_cont_pc'])
    # get mesh and mesh-free-verts from sample
    mesh_verts_free = np.asarray(sample['smpl_dict']['verts_free'])
    v_pc = pc[:,2]
    v_mesh = np.sort(mesh_verts_free[:,2])
    v_offset = np.abs(v_pc[-1] - v_mesh[-1])
    if v_offset > threshold:
        return True, v_offset
    else:
        return False, v_offset

if __name__=='__main__':
    path = '/home/lchallie/Documents/Datasets/mounted_mri_bones/processed/segmented/'
    path_output = '/home/lchallie/Documents/Datasets/output_machann/'
    df = pd.DataFrame(columns = ['Gender','Shift'])
    with open(os.path.join('data_processing','data','blacklist.txt'),'r') as file:
        exclude = file.read()
        exclude = exclude.split('\n')
    with open(os.path.join('joint_reg','data','v2','splits_hit','male', 'test.txt'),'r') as file:
        test_set = file.read()
        test_set = test_set.split('\n')
    with open(os.path.join('joint_reg','data','v2','splits_hit', 'female', 'test.txt'),'r') as file:
        test_set.extend(file.read().split('\n'))
    for gender in ['male','female']:
        for patient in os.listdir(os.path.join(path,gender)):
            if patient not in test_set:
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
            _,d =filter_vertical_offset_mesh_pc(sample)
            df.loc[patient, 'Shift'] = d
            df.loc[patient, 'Gender'] = gender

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