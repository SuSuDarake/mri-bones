# Copyright 2024 adakri
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import os
import sys
import logging
sys.path.append('./')
sys.path.append('./deps/SKEL')
sys.path.append('./deps/OSSO')
from pathlib import Path
import numpy as np
import datetime
import torch
import pandas as pd

from mri_bones.utils.bones import colour_bones, bone_to_bone_correspondances
# Project deps
from mri_bones.utils.process_geom import compare_bone_mesh_to_pcd, merge_meshes_from_paths, merge_pointclouds_from_paths
import mri_bones.osso_wrapper  as osso
import mri_bones.skel_wrapper as skel 
    

def main(dataset_path, sequence_id, output_folder, description, threads, debug, gender, just_fit_skel, device='cpu'):
    assert os.path.exists(os.path.join(dataset_path, gender, sequence_id))
    osso_out_path = os.path.join(output_folder, gender, f"{sequence_id}", "osso")
    skel_out_path = os.path.join(output_folder, gender, f"{sequence_id}", "skel")
    results_out_path = os.path.join(output_folder, gender, f"{sequence_id}", "results")
    log_path = os.path.join(output_folder, 'log.txt')
    
    # Manage folders
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(os.path.join(output_folder, gender, f"{sequence_id}"), exist_ok=True)
    os.makedirs(osso_out_path, exist_ok=True)
    os.makedirs(skel_out_path, exist_ok=True)
    os.makedirs(results_out_path, exist_ok=True)

    # Open log and close it at the end of the loop with session
    if(not debug):
        with open(log_path, "a") as log:
            log.write(datetime.now().strftime('SkeletonReg_%H_%M_%d_%m_%Y.log'))
    
    # Read SMPL and normal pointcloud
    # TODO: change once you get the packaged data
    data_path = os.path.join(dataset_path, gender, sequence_id, "pc")
    
    freevert_path = os.path.join(dataset_path, gender,sequence_id, "smpl", "img_0_freev.obj" )
    #freevert_path = os.path.join(dataset_path, gender,sequence_id, "img_0_freev.ply" )
    
    smpl_path = os.path.join(dataset_path, gender, sequence_id, "smpl", "img_0.obj" )
    #smpl_path = os.path.join(dataset_path, gender, sequence_id, "mri_smpl.ply" )
    
    smpl_data_path = os.path.join(dataset_path, gender, sequence_id, "smpl", "result_params_0.npz")
    #smpl_data_path = os.path.join(dataset_path, gender, sequence_id, "mri_smpl.pkl")

    assert os.path.exists(data_path)
    assert os.path.exists(freevert_path)
    assert os.path.exists(smpl_path)
    assert os.path.exists(smpl_data_path)

    # Segmented bones pc
    print()
    print("# Loading ground truth pointclouds")
    gt_pc_paths = {}
    for bp in colour_bones.keys():
        pc_path = os.path.join(data_path, bp+"_pc.ply")
        gt_pc_paths[bp] = pc_path
        assert os.path.exists(pc_path)
        
    #launch osso and skel
    # TODO: missing a few things for skel integration
    ret_osso = osso.run_osso_proc(smpl_mesh_path=freevert_path, output_folder=osso_out_path, description=description, threads=threads, debug=debug, gender=gender)
    ret_skel = skel.run_skel_proc(smpl_data_path=smpl_data_path, output_folder=skel_out_path, description=description, threads=threads, debug=debug, gender=gender)

    with open(log_path, "a") as log:
            log.write(f"sid: {sequence_id}, osso: {ret_osso}, skel: {ret_skel}, output_path: {os.path.join(output_folder, gender, sequence_id)}")
            
    if(just_fit_skel):
        return None
    
    # Compare bone per bone
    file_txt = open(os.path.join(results_out_path, f"metrics_{gender}_{sequence_id}.txt"), 'w')
    file_csv = open(os.path.join(results_out_path, f"metrics_{gender}_{sequence_id}.csv"), 'w')
    file_npz = os.path.join(results_out_path, f"metrics_{gender}_{sequence_id}.npz")
    data_struct = []
    
    # Either check or force
    if(not os.path.exists(file_npz)):
        for bone in colour_bones:
            print(f"Comopting distances for bone {bone}")
            # Get osso and skel equivalents as mesh
            skel_bone_path = [os.path.join(skel_out_path, f"{name}.ply") for name in bone_to_bone_correspondances['skel'][bone] ]
            osso_bone_path = [os.path.join(osso_out_path, "img_0_freev_skel_posed_per_parts", f"{name}.ply") for name in bone_to_bone_correspondances['osso'][bone] ]
            # Combine the meshes that need be combining
            combined_mesh_osso = merge_meshes_from_paths(osso_bone_path)
            combined_mesh_skel = merge_meshes_from_paths(skel_bone_path)
            combined_pcd_gt = merge_pointclouds_from_paths([gt_pc_paths[bone]]) 
            
            # Launsh comparisons (in distance)
            s2m_distance, m2s_distance, s2m_inds, m2s_inds = compare_bone_mesh_to_pcd(mesh=combined_mesh_osso, pcd=combined_pcd_gt, type='p2m', device=device)
            s2m_mean, s2m_max,m2s_mean, m2s_max = s2m_distance.mean().item(), s2m_distance.max().item(), m2s_distance.mean().item() if m2s_distance is not None else 0., m2s_distance.max().item() if m2s_distance is not None else 0.
            data_struct.append({
                'bone': bone,
                'model': "osso",
                'metrics_mm': {"s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "m2s_mean": m2s_mean*1000., "m2s_max": m2s_max*1000.}
                })
            s2m_distance, m2s_distance, s2m_inds, m2s_inds = compare_bone_mesh_to_pcd(mesh=combined_mesh_skel, pcd=combined_pcd_gt, type='p2m')
            s2m_mean, s2m_max,m2s_mean, m2s_max = s2m_distance.mean().item(), s2m_distance.max().item(), m2s_distance.mean().item() if m2s_distance is not None else 0., m2s_distance.max().item() if m2s_distance is not None else 0.
            data_struct.append({
                'bone': bone,
                'model': "skel",
                'metrics_mm': {"s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "m2s_mean": m2s_mean*1000., "m2s_max": m2s_max*1000.}
                })
            # Launsh comparison in BBx attribs
            
            # Launsh comparison in optimization (Rot, t)
    else:
        print(f"Loading file from {file_npz}")
        data_struct = np.load(file_npz)
    
    # Print tabulate of data frame
    from tabulate import tabulate
    df = pd.DataFrame(data_struct)
    sub_df = df.metrics_mm.apply(pd.Series)
    sub_df = pd.concat({'metrics_mm': sub_df}, axis=1, names=[])
    df = pd.concat({'': df}, axis=1, names=[])
    df = pd.concat((df, sub_df), axis=1)
    df = df.drop(('', 'metrics_mm'), axis=1)
    table = tabulate(
            df,
            headers=df.columns,
            floatfmt=".5f",
            showindex=True,
            tablefmt="psql",
        )
    print(table)
    # Save files
    file_txt.write(table)
    df.to_csv(file_csv, sep='\t')
    file_txt.close()
    file_csv.close()
    if(not os.path.exists(file_npz)):
        # Save as npz
        np.savez(file_npz, *data_struct)
    
    return None

if __name__ == "__main__":
    def str2bool(v):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
        
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--sequence_id", "-sid", type=str, required=True)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male','None'], )
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    parser.add_argument("--just_fit_skel", action="store_true", required=False, help="Stop at skeletohn fitting step")
    
    args = parser.parse_args()
    
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    
    if(args.sequence_id == "all"):
        # Parse entire datase
        for gender in sorted(os.listdir(args.dataset_path)):
            list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, gender)))
            for sid in list_of_sids:
                print()
                print(f"Processing {sid} from gender: {gender} out of path {args.dataset_path}")
                print()
                # Adapt args
                args.sequence_id = sid
                args.gender = gender

                r = main(**vars(args))
    else:
        main(**vars(args), device=device)  
        
        
"""
x=np.save('hit.npy'); y=np.load('osso.npy')

# Get nice looking box plot
labels = ['OSSO', 'HIT']

fig, ax1 = plt.subplots()

# rectangular box plot
bplot1 = ax1.boxplot([x*1000.,y*1000.],
                     vert=True,  # vertical box alignment
                     patch_artist=True,  # fill with color
                     labels=labels,  # will be used to label x-ticks
                     showfliers=False,)
ax1.set_title('Mean prediction distance to ground truth bone segmentations (mm)')

# fill with colors
colors = ['pink', 'lightblue', 'lightgreen']
for bplot in (bplot1):
    for patch, color in zip(bplot1['boxes'], colors):
        patch.set_facecolor(color)

# adding horizontal grid lines
#ax1.yaxis.grid(True)
#ax1.set_xlabel('Three separate samples')
#ax1.set_ylabel('Observed values')


"""

"""
import matplotlib.pyplot as plt; fig = plt.figure()
ax = fig.add_subplot(111, projection = '3d')
p = ax.scatter(np.asarray(gt_pc.points)[:,0], np.asarray(gt_pc.points)[:,1], np.asarray(gt_pc.points)[:,2], c = np.asarray(pc_dists)*1000., vmin=5., vmax=20., s=0.5, cmap='viridis')
plt.colorbar(p, label="Point cloud distances",fraction=0.05)
fig.tight_layout()
ax.set_aspect('equal', adjustable='box'); 

# Hide grid lines
ax.grid(False)

# Hide axes ticks
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
plt.axis('off')
plt.show()
"""