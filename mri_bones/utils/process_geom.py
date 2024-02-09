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



def compare_skels_hit(gt_bone_path, hit_bone_path, data_path, output_folder, sid, model, bone):
    # get paths for meshes
    osso_mesh_path = bones.inferrred_bone_path(output_folder, sid, model, None)
    skel_mesh_path = None
    gt_mesh_path = gt_bone_path

    osso_pc = o3d.io.read_point_cloud(osso_mesh_path)
    #skel_pc = o3d.io.read_point_cloud(skel_mesh_path[0])
    gt_pc_ = o3d.io.read_triangle_model(gt_mesh_path)
    hit_pc_ = o3d.io.read_triangle_model(hit_bone_path)
    
    # Switch to pcds
    gt_pc = o3d.geometry.PointCloud()
    hit_pc = o3d.geometry.PointCloud()

    gt_pc.points = o3d.utility.Vector3dVector(np.array(gt_pc_.meshes[0].mesh.vertices))
    hit_pc.points = o3d.utility.Vector3dVector(np.array(hit_pc_.meshes[0].mesh.vertices))
    # Compute distances and visualize on mesh/pc
    pc_dists = gt_pc.compute_point_cloud_distance(osso_pc)
    pc_hit_dists = gt_pc.compute_point_cloud_distance(hit_pc)
    mesh_dists = osso_pc.compute_point_cloud_distance(gt_pc) 
    
    # Create pc
    return {'hit': pc_hit_dists, 'osso': pc_dists}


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

""" Python script to extract a submesh give an input mesh vertices and faces array and a list of vertices or faces to keep."""
# Taken from https://gist.github.com/MarilynKeller/ef9c86ae45ffef793b2b67ed31361820
# Thanks Marilyn!
def get_submesh(verts, faces, verts_retained=None, faces_retained=None, min_vert_in_face=2):
    '''
        Given a mesh, create a (smaller) submesh
        indicate faces or verts to retain as indices or boolean
        verts : Input mesh vertices (Nx3)
        faces : Input mesh faces (Fx3)
        verts_retained : list of the vertices indices to keep
        @return new_verts: the new array of 3D vertices
                new_faces: the new array of faces
                bool_faces: the faces indices wrt the input mesh
                vetex_ids: the vertex_ids wrt the input mesh
        '''

    if verts_retained is not None:
        # Transform indices into bool array
        if verts_retained.dtype != 'bool':
            vert_mask = np.zeros(len(verts), dtype=bool)
            vert_mask[verts_retained] = True
        else:
            vert_mask = verts_retained

        # Faces with at least min_vert_in_face vertices
        bool_faces = np.sum(vert_mask[faces.ravel()].reshape(-1, 3), axis=1) > min_vert_in_face

    elif faces_retained is not None:
        # Transform indices into bool array
        if faces_retained.dtype != 'bool':
            bool_faces = np.zeros(len(faces_retained), dtype=bool)
        else:
            bool_faces = faces_retained

    new_faces = faces[bool_faces]
    # just in case additional vertices are added
    vertex_ids = np.where(vert_mask)[0]

    oldtonew = -1 * np.ones([len(verts)])
    oldtonew[vertex_ids] = range(0, len(vertex_ids))

    new_verts = verts[vertex_ids]
    new_faces = oldtonew[new_faces].astype('int32')

    return (new_verts, new_faces, bool_faces, vertex_ids)