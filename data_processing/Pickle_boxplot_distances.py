import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import sys
import pandas as pd
import seaborn as sns
import tqdm
import pickle
import numpy as np
sys.path.append('./')
from mri_bones.utils.process_geom import merge_meshes, get_submesh, rudim_mesh, merge_meshes_from_paths, merge_pointclouds_from_paths_forced, open_mesh_from_path, open_pcd_from_path, compare_bone_mesh_to_pcd
from mri_bones.utils.bones import *
import torch

import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--dataset_path", "-p", type=str, required=True)
parser.add_argument("--sequence_id", "-sid", default = 'all', type=str, required=False, help = 'One of the sid from the test set')
parser.add_argument("--output_folder", "-o", type=str, required=True)
parser.add_argument("--do_train", "-dt",  action='store_true', required=False, help = "Generate a PDF for the training data")
args = parser.parse_args()


path = args.output_folder
init_path = args.dataset_path

with open(os.path.join('joint_reg','data','v2','splits_hit','male', 'test.txt'),'r') as file:
    test_set = file.read()
    test_set = test_set.split('\n')
with open(os.path.join('joint_reg','data','v2','splits_hit', 'female', 'test.txt'),'r') as file:
    test_set.extend(file.read().split('\n'))

with open(os.path.join('joint_reg','data','v2','splits_hit','male', 'train.txt'),'r') as file:
    train_set = file.read()
    train_set = train_set.split('\n')
with open(os.path.join('joint_reg','data','v2','splits_hit', 'female', 'train.txt'),'r') as file:
    train_set.extend(file.read().split('\n'))

with open(os.path.join('joint_reg','data','v2','splits_hit','male', 'validation.txt'),'r') as file:
    validation_set = file.read()
    validation_set = validation_set.split('\n')
with open(os.path.join('joint_reg','data','v2','splits_hit', 'female', 'validation.txt'),'r') as file:
    validation_set.extend(file.read().split('\n'))

l_distances = []
add_bone_to_pdf = False
l_max_distances = []
methods = ['skel_skin_lin_regressor', 'skel', 'osso','hit']
all_means_g = {}
all_means = {}

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
all_values_test = {}
all_values_train = {}
for gender in ['male','female']:
    SKEL_BONE_SEG = PRECOMPUTED_SKEL_BONE_MASKS[gender]
    all_values_test[gender] = {}
    all_values_train[gender] = {}
    for sid in tqdm.tqdm(sorted(os.listdir(os.path.join(path, gender)))):
        if sid in test_set:
            if args.sequence_id == 'all' or sid == args.sequence_id:
                all_values_test[gender][sid] = {}
                for method in methods:
                    
                    path_sid = os.path.join(path, gender, sid)
                    with open(os.path.join(path,gender,sid,'results',f"metrics_skel_distances_{method}.pickle"),'rb') as handle:
                        p = pickle.load(handle)
                    
                    all_values_test[gender][sid][method] = p.tolist()
                smpl_mesh = open_mesh_from_path(os.path.join(init_path, gender, sid, 'img_0_freev.ply'))
                pc_skin = open_pcd_from_path(os.path.join(init_path, gender, sid, 'pc', 'BODY_CONTOUR_pc_corrected.ply'))

                distance,_,_,_ = compare_bone_mesh_to_pcd(mesh = smpl_mesh, pcd = pc_skin, device=device)

                distance = 1000*torch.sqrt(distance)

                all_values_test[gender][sid]['skin'] = distance.tolist()
        elif sid in train_set and args.do_train:

            all_values_train[gender][sid] = {}
            if add_bone_to_pdf:
                gt_path = {}
                pred_skels = {}
                
                for bone in colour_bones:
                    gt_path[bone] = os.path.join(init_path, gender, sid, 'pc', f"{bone}_CONTOUR_pc_corrected.ply")
                    for model in ['osso', 'skel']:
                        if model == 'osso':
                            bone_path = [os.path.join(path, gender, sid, 'osso', "mri_smpl_skel_posed_per_parts", 
                                                    f"{name}.ply") for name in bone_to_bone_correspondances['osso'][bone]]
                        else:
                            bone_path = [os.path.join(path, gender, sid, 'skel', f"{name}.ply") for name in bone_to_bone_correspondances['skel'][bone]]
                        combined_mesh = merge_meshes_from_paths(bone_path)
                        if bone == 'Pelvis' and model != 'osso':
                            new_verts, new_faces, _, _ = get_submesh(verts = combined_mesh.vertices, 
                                                                    faces = combined_mesh.faces, 
                                                                    verts_retained = SKEL_BONE_SEG['Pelvis']['mask_v'].to('cpu'))
                            combined_mesh = rudim_mesh(vertices = new_verts, faces = torch.Tensor(new_faces))
                        if model not in pred_skels.keys():
                            pred_skels[model] = combined_mesh
                        else:
                            new_trimesh = merge_meshes([pred_skels[model].to_trimesh(), combined_mesh.to_trimesh()])
                            pred_skels[model] = rudim_mesh(vertices = torch.Tensor(new_trimesh.vertices), faces = torch.Tensor(new_trimesh.faces))
                pc_bone = merge_pointclouds_from_paths_forced(list(gt_path.values()))
                
                
                for model in ['osso', 'skel']:
                    mesh = pred_skels[model]
                    distance,_,_,_ = compare_bone_mesh_to_pcd(mesh = mesh, pcd = pc_bone, device=device)
                    distance = 1000*torch.sqrt(distance)
                    all_values_train[gender][sid][model] = distance.tolist()
            
            smpl_mesh = open_mesh_from_path(os.path.join(init_path, gender, sid, 'img_0_freev.ply'))
            pc_skin = open_pcd_from_path(os.path.join(init_path, gender, sid, 'pc', 'BODY_CONTOUR_pc_corrected.ply'))

            distance,_,_,_ = compare_bone_mesh_to_pcd(mesh = smpl_mesh, pcd = pc_skin, device=device)

            distance = 1000*torch.sqrt(distance)

            all_values_train[gender][sid]['skin'] = distance.tolist()
           


df = pd.DataFrame([(gender, name, method, value)
                   for gender, gender_data in all_values_test.items()
                   for name, methods in gender_data.items()
                   for method, values in methods.items()
                   for value in values],
                  columns=['Gender', 'Name', 'Method', 'Value'])
df['Method'] = df['Method'].str.replace('skel_skin_lin_regressor','SKEL+')

mask = df['Method'] == 'skin'
df_skin = df[mask]
df = df[~mask]

if args.sequence_id == 'all':
    pdf_filepath = os.path.join(path,f"all_subjects.pdf")
    with PdfPages(pdf_filepath) as pdf:
        for gender in ['male', 'female']:
            fig = plt.figure()
            sns.boxplot(data=df.loc[df['Gender']==gender], x='Name', y='Value', hue='Method', hue_order=['osso','hit','skel','SKEL+'], showmeans=True)
            plt.title(gender)
            plt.xticks(rotation = 90, fontsize = 3)
            pdf.savefig(fig)
            plt.close(fig)

            fig = plt.figure()
            sns.boxplot(data=df_skin.loc[df_skin['Gender']==gender], x='Name', y='Value', showmeans=True, showfliers = False)
            plt.title(f'skin points to freevert mesh for {gender} in mm')
            plt.xticks(rotation = 90, fontsize = 3)
            pdf.savefig(fig)
            plt.close(fig)
else:
    df = df.loc[df['Name'] == args.sequence_id]
    df_skin = df_skin.loc[df_skin['Name'] == args.sequence_id]
    pdf_filepath = os.path.join(path, df.iloc[0,0], args.sequence_id, 'results', f'Pickle_boxplot_distance_{args.sequence_id}.pdf')
    with PdfPages(pdf_filepath) as pdf:
        
        fig = plt.figure()
        sns.boxplot(data=df, x='Name', y='Value', hue='Method', hue_order=['osso','hit','skel','SKEL+'], showmeans=True)
        plt.xticks(rotation = 90, fontsize = 3)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure()
        sns.boxplot(data=df_skin, x='Name', y='Value', showmeans=True, showfliers = False)
        plt.title(f'skin points to freevert mesh in mm')
        plt.xticks(rotation = 90, fontsize = 3)
        pdf.savefig(fig)
        plt.close(fig)

if args.do_train:

    df = pd.DataFrame([(gender, name, method, value)
                    for gender, gender_data in all_values_train.items()
                    for name, methods in gender_data.items()
                    for method, values in methods.items()
                    for value in values],
                    columns=['Gender', 'Name', 'Method', 'Value'])
    pdf_filepath = os.path.join(path,f"all_subjects_train.pdf")

    mask = df['Method'] == 'skin'
    df_skin = df[mask]
    df = df[~mask]

    with PdfPages(pdf_filepath) as pdf:
            for gender in ['male', 'female']:
                infe = 0
                sup = 0
                for i in range(0, len(all_values_train[gender].keys()),25):
                    sub_list = list(all_values_train[gender].keys())[i:i+25]
                    if add_bone_to_pdf:
                        fig = plt.figure()
                        sns.boxplot(data=df.loc[df['Name'].isin(sub_list)], x='Name', y='Value', hue='Method', hue_order=['osso','skel',], showmeans=True)
                        plt.title(gender)
                        plt.xticks(rotation = 90, fontsize = 3)
                        pdf.savefig(fig)
                        plt.close(fig)

                    less_sub_list = [] #Create a list with high whiskers less than 5mm and more than 5 mm
                    more_sub_list = []
                    for sub in sub_list:
                        first, third = df_skin.loc[df_skin['Name']==sub,'Value'].quantile([0.25,0.75])
                        high = third + 1.5*(third - first)
                        if high > 5:
                            more_sub_list.append(sub)
                        else:
                            less_sub_list.append(sub)
                    if len(less_sub_list)!=0:
                        infe+=len(less_sub_list)
                        fig = plt.figure()
                        sns.boxplot(data=df_skin.loc[df_skin['Name'].isin(less_sub_list)], x='Name', y='Value', showmeans=True, showfliers = False)
                        plt.title(f'skin points to freevert mesh for {gender} in mm')
                        plt.xticks(rotation = 90, fontsize = 3)
                        # plt.ylim((0, 40))
                        pdf.savefig(fig)
                        plt.close(fig)
                    if len(more_sub_list)!=0:
                        sup+=len(more_sub_list)
                        fig = plt.figure()
                        sns.boxplot(data=df_skin.loc[df_skin['Name'].isin(more_sub_list)], x='Name', y='Value', showmeans=True, showfliers = False)
                        plt.title(f'skin points to freevert mesh for {gender} in mm')
                        plt.xticks(rotation = 90, fontsize = 3)
                        # plt.ylim((0, 40))
                        pdf.savefig(fig)
                        plt.close(fig)
                print(f'Gender {gender} has {infe} subjects less than 5mm and {sup} more than 5 mm')
if False:
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2)
    axs = [ax1, ax2, ax3, ax4]
    for i,method in enumerate(methods):
        ax = axs[i]
        ax.hist(all_means[method])
        ax.set_title(method)
        ax.set_xlabel('Mean distance (mm)')
        ax.set_ylabel('Number of means in this bin')
        ax.set_xlim([6,18])

    plt.show()
    print()