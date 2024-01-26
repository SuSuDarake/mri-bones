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
import torch
import numpy as np
import open3d as o3d
import mri_bones.utils.bones as bones




def compare_skels(data_path, output_folder, sid, model, bone):
    # get paths for meshes
    osso_mesh_path = bones.inferrred_bone_path(output_folder, sid, model, bone)
    skel_mesh_path = None
    gt_mesh_path = bones.gt_bone_path(data_path, sid, bone)
    if(len(osso_mesh_path)>1):
        print()
    else:
        osso_pc = o3d.io.read_point_cloud(osso_mesh_path[0])
        #skel_pc = o3d.io.read_point_cloud(skel_mesh_path[0])
        gt_pc = o3d.io.read_point_cloud(gt_mesh_path)
        
    # Compute distances and visualize on mesh/pc
    pc_dists = gt_pc.compute_point_cloud_distance(osso_pc)
    mesh_dists = osso_pc.compute_point_cloud_distance(gt_pc) 
    
    # Create pc
    import matplotlib.cm as cm
    # Create matplotlib figs
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(111, projection = '3d')
    p = ax.scatter(np.asarray(gt_pc.points)[:,1], np.asarray(gt_pc.points)[:,0], np.asarray(gt_pc.points)[:,2], c = pc_dists, cmap='hot')
    plt.colorbar(p, label="Point cloud distances", orientation="horizontal")
    fig.tight_layout()
    ax.set_aspect('equal', adjustable='box')
    plt.savefig("./output/gt_dsts.png", dpi=1200)
    
    fig = plt.figure()
    ax = fig.add_subplot(111, projection = '3d')
    p = ax.scatter(np.asarray(osso_pc.points)[:,1], np.asarray(osso_pc.points)[:,0], np.asarray(osso_pc.points)[:,2], c = mesh_dists, cmap='hot')
    plt.colorbar(p, label="Point cloud distances", orientation="horizontal")
    fig.tight_layout()
    ax.set_aspect('equal', adjustable='box')
    plt.savefig("./output/osso_dsts.png", dpi=1200)
    print("./output/gt_dsts.png")
    return