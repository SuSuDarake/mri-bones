import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import sys
import pandas as pd
import seaborn as sns
import pickle
import numpy as np
sys.path.append('./')
from mri_bones.utils.process_geom import open_mesh_from_path, open_pcd_from_path, compare_bone_mesh_to_pcd
import torch

path = '/home/lchallie/Documents/Datasets/output_machann/'
init_path = '/home/lchallie/Documents/Datasets/mounted_mri_bones/processed/segmented/'
out_path = '/home/lchallie/Documents/leo/HIT_better/'

subject = 'MS695'

with open(os.path.join('joint_reg','data','v2','splits_hit','male', 'test.txt'),'r') as file:
    test_set = file.read()
    test_set = test_set.split('\n')
with open(os.path.join('joint_reg','data','v2','splits_hit', 'female', 'test.txt'),'r') as file:
    test_set.extend(file.read().split('\n'))

l_distances = []
l_max_distances = []
methods = ['skel_skin_lin_regressor', 'skel', 'osso','hit']
all_means_g = {}
all_means = {}

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
all_values = {}
for gender in ['male','female']:
    all_values[gender] = {}
    for sid in os.listdir(os.path.join(path, gender)):
        if sid in test_set:
            all_values[gender][sid] = {}
            for method in methods:
                
                path_sid = os.path.join(path, gender, sid)
                with open(os.path.join(path,gender,sid,'results',f"metrics_skel_distances_{method}.pickle"),'rb') as handle:
                    p = pickle.load(handle)
                if method == 'skel_skin_lin_regressor':
                    l_distances.extend(p.tolist())
                    l_max_distances.append(np.max(p.tolist()))
                if method not in all_means_g.keys():

                    all_means_g[method] = {}
                    
                    all_means_g[method][gender] = [np.mean(p.tolist())]

                    all_means[method] = [np.mean(p.tolist())]

                elif gender not in all_means_g[method].keys():
                    all_means_g[method][gender] = [np.mean(p.tolist())]
                    all_means[method].append(np.mean(p.tolist()))

                else:
                    all_means_g[method][gender].append(np.mean(p.tolist()))
                    all_means[method].append(np.mean(p.tolist()))
                
                all_values[gender][sid][method] = p.tolist()
            smpl_mesh = open_mesh_from_path(os.path.join(init_path, gender, sid, 'img_0_freev.ply'))
            pc_skin = open_pcd_from_path(os.path.join(init_path, gender, sid, 'pc', 'BODY_CONTOUR_pc_corrected.ply'))

            distance,_,_,_ = compare_bone_mesh_to_pcd(mesh = smpl_mesh, pcd = pc_skin, device=device)

            distance = 1000*torch.sqrt(distance)

            all_values[gender][sid]['skin'] = distance.tolist()
            


df = pd.DataFrame([(gender, name, method, value)
                   for gender, gender_data in all_values.items()
                   for name, methods in gender_data.items()
                   for method, values in methods.items()
                   for value in values],
                  columns=['Gender', 'Name', 'Method', 'Value'])
df['Method'] = df['Method'].str.replace('skel_skin_lin_regressor','SKEL+')

mask = df['Method'] == 'skin'
df_skin = df[mask]
df = df[~mask]

if subject == 'all':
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
            plt.title(f'skin points to freevert mesh for {gender}')
            plt.xticks(rotation = 90, fontsize = 3)
            pdf.savefig(fig)
            plt.close(fig)
else:
    df = df.loc[df['Name'] == subject]
    df_skin = df_skin.loc[df_skin['Name'] == subject]
    pdf_filepath = os.path.join(out_path, subject, f'{subject}.pdf')
    with PdfPages(pdf_filepath) as pdf:
        
        fig = plt.figure()
        sns.boxplot(data=df, x='Name', y='Value', hue='Method', hue_order=['osso','hit','skel','SKEL+'], showmeans=True)
        plt.xticks(rotation = 90, fontsize = 3)
        pdf.savefig(fig)
        plt.close(fig)

        fig = plt.figure()
        sns.boxplot(data=df_skin, x='Name', y='Value', showmeans=True, showfliers = False)
        plt.title(f'skin points to freevert mesh')
        plt.xticks(rotation = 90, fontsize = 3)
        pdf.savefig(fig)
        plt.close(fig)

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