from Check_bones_inside_mesh import visualize
import os

path = '/home/lchallie/Documents/Datasets/mounted_mri_bones/processed/segmented/'

with open(os.path.join('/home/lchallie/Documents/leo/mri-bones-git/','data_processing','data', 'blacklist.txt'),'r') as file:
    blacklist = file.read().split('\n')

with open(os.path.join(path, 'outside_bone_patients.txt'),'r') as file:
    bones_to_see = file.read()
    bones_to_see = bones_to_see.split('\n')

for item in bones_to_see:
    patient = item.split(' ')[0]
    gender = patient.split('/')[0]
    patient = patient.split('/')[1]
    # if patient in blacklist:
    #     continue
    bone = item.split(' ')[1]
    path_patient = os.path.join(path, gender, patient)
    pointcloud_path = os.path.join(path_patient, 'pc', f'{bone}_CONTOUR_pc_corrected.ply')
    mesh_path = os.path.join(path_patient, 'img_0_freev.ply')

    visualize(mesh_path, pointcloud_path, title = item)