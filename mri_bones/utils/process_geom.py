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
    colour=cm.rainbow(np.asarray(pc_dists))
    pointcloud =  o3d.geometry.PointCloud()
    pointcloud.points = o3d.utility.Vector3dVector(np.asarray(gt_pc.points))
    pointcloud.colors = o3d.utility.Vector3dVector((colour[:,:3]*255.).astype(int))
    #pointcloud.normals = o3d.cpu.pybind.utility.Vector3dVector(self._normals)
    # Create matplotlib figs
    print()
    return