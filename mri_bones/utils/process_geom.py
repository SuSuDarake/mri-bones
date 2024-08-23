# Author 2024 Abdelmouttaleb Dakri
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
from pytorch3d.structures import Meshes, Pointclouds
import trimesh
from dataclasses import dataclass, fields, Field
from typing import Optional, Tuple
from numpy.typing import ArrayLike

import mri_bones.utils.bones as bones
from mri_bones.geometry.objectives import py3d_point_mesh_face_distance, chamfer_distance



#===========================================================================================
# Rudimentary mesh and pointcloud structs, mappable to torch and trimesh and open3d
### <!!!!!!!> warning: due to the fact that this project uses chumpy (which is incompatible with the newest versions of numpy), I cannot use typing 
### for attribute conversions. Which means that this class in this project  is mono typed (either torch.tensor, or None). Do not add any other attribute 
### other than torch tensors otherwise this breaks!
@dataclass
class geom_struct_:
    graph_nodes: Optional[torch.Tensor] = None
    graph_edges: Optional[torch.Tensor] = None
    graph_attribs: Optional[torch.Tensor] = None
    mappable_graph_attribs: Optional[torch.Tensor] = None

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __iter__(self):
        return self.keys()

    def keys(self):
        keys = [t.name for t in fields(self)]
        return iter(keys)

    def values(self):
        values = [getattr(self, t.name) for t in fields(self)]
        return iter(values)

    def items(self):
        data = [(t.name, getattr(self, t.name)) for t in fields(self)]
        return iter(data)
    
    def to_device(self, device='cpu', dtype=torch.float32):
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if isinstance(getattr(self, field.name), type(torch.tensor)):
                setattr(self, field.name, getattr(self, field.name).to(device).to(dtype))
                
    def to_torch(self, device='cpu', dtype=torch.float32):
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than mappable to torch.tensor
            if type(getattr(self, field.name)) is np.ndarray:
                setattr(self, field.name, torch.tensor(getattr(self, field.name), device=device, dtype=dtype))
        return self
    
    # Deep copy
    def deep_copy(self,):
        cls = type(self)()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than list[torch.tensor]
            if getattr(self, field.name) is not None:
                setattr(cls, field.name, [elem.clone() for elem in getattr(self, field.name)])
        return cls
           
    def to_cpu(self,):
        self.to_device('cpu')
        
    def to_gpu(self,):
        self.to_device('cuda')
        
    
@dataclass
class rudim_mesh(geom_struct_):
    vertices: Optional[torch.Tensor] = None
    faces: Optional[torch.Tensor] = None
    verts_colours: Optional[torch.Tensor] = None
    texture_atlas: Optional[torch.Tensor] = None
    
    # TODO: fix interface for verts coors and UV texture 
    def to_py3d(self, device='cpu', **kwargs):
        return Meshes(verts=self.vertices, faces=self.faces, textures=self.texture_atlas,**kwargs).to(device)
    
    def to_trimesh(self, **kwargs):
        return trimesh.Trimesh(vertices=self.vertices,faces=self.faces.numpy())
    
    def to_o3d(self, **kwargs):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.vertices)
        return pcd

@dataclass
class rudim_pointcloud(geom_struct_):
    points: Optional[torch.Tensor] = None
    #points: Optional[torch.Tensor] = None
    points_colours: Optional[torch.Tensor] = None
    
    def to_py3d(self, device='cpu', **kwargs):
        return Pointclouds(points=self.points, features=self.points_colours, **kwargs).to(device)
    
    def to_trimesh(self, **kwargs):
        return trimesh.points.PointCloud(self.points, colors=self.points_colours, **kwargs)
    
    def to_o3d(self, **kwargs):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(self.points)
        return pcd


#===========================================================================================
# Pytorch3d based comparison
# TODO: rudim mesh
def compare_bone_mesh_to_pcd_rudim(vertices, faces, points, type="p2m", device='cpu', dtype=torch.float32):
    if(type=="p2m" or type=="m2p"):
        s2m_distance, m2s_distance, s2m_inds, m2s_inds = py3d_point_mesh_face_distance(
            meshes=Meshes(verts=vertices.unsqueeze(0).to(device), faces=faces.unsqueeze(0).to(device)).to(device),
            pcls=Pointclouds(points=points.to(dtype=dtype,device=device).unsqueeze(dim=0)).to(device),
            do_f2p=not (type=='p2m'))
        return s2m_distance, m2s_distance, s2m_inds, m2s_inds
    else:
        print(f"Metric {type} is not implemented! None result")
        return None

def compare_bone_pcd_to_pcd_rudim(vertices, points, device='cpu', dtype=torch.float32):
    
    v2p_dist_sqr, p2v_dist_sqr, v2p_norm, p2v_norm, v2p_dist, p2v_dist = chamfer_distance(
                                                x=vertices.unsqueeze(0).to(dtype=dtype, device=device),
                                                y=points.to(dtype=dtype,device=device).unsqueeze(dim=0))
    return p2v_dist_sqr, v2p_dist_sqr, p2v_dist,  v2p_dist

def compare_bone_mesh_to_pcd(mesh, pcd, type="p2m", device='cpu', dtype=torch.float32):
    assert type=="p2m" or type=="m2p" or type=="p2p"
    if type=="p2m" or type=="m2p":
        s2m_distance, m2s_distance, s2m_inds, m2s_inds = compare_bone_mesh_to_pcd_rudim(
            vertices=mesh.vertices.to(dtype), faces=mesh.faces, points=pcd.points, type=type, device=device, dtype=dtype)
    else:
        s2m_distance, m2s_distance, s2m_inds, m2s_inds = compare_bone_pcd_to_pcd_rudim(
            vertices=mesh.vertices.to(dtype),  points=pcd.points,  device=device, dtype=dtype)
    return s2m_distance.cpu(), m2s_distance.cpu() if m2s_distance is not None else None, s2m_inds.cpu(), m2s_inds.cpu() if m2s_inds is not None else None

def compare_bone_mesh_to_pcd_rigid_optim(mesh_list, pcd_list, device='cpu', dtype=torch.float32):
    # Generate batch of meshes
    verts_batch =  torch.cat([mesh.vertices.unsqueeze(0).to(device).to(dtype) for mesh in mesh_list], dim=0)
    faces_batch = torch.cat([mesh.faces.unsqueeze(0).to(device).to(dtype) for mesh in mesh_list], dim=0)
    # Run optim from external function
    return None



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

#===========================================================================================
# Open meshes from paths and generate batches of data
# For nomenclatures' sake
def open_mesh_from_path(mesh_path):
    mesh = trimesh.load(mesh_path)
    return rudim_mesh(vertices=mesh.vertices.view(np.ndarray), faces=mesh.faces.view(np.ndarray)).to_torch()

def open_pcd_from_path(mesh_path):
    mesh = trimesh.load(mesh_path)
    return rudim_pointcloud(points=mesh.vertices.view(np.ndarray),).to_torch()

def open_mesh_from_path_batch(mesh_paths):
    meshes = [trimesh.load(mesh_path) for mesh_path in mesh_paths]
    return [rudim_mesh(vertices=mesh.vertices.view(np.ndarray), faces=mesh.faces.view(np.ndarray)).to_torch() for mesh in meshes]

def open_pcd_from_path_batch(mesh_paths):
    meshes = [trimesh.load(mesh_path) for mesh_path in mesh_paths]
    return [rudim_pointcloud(points=mesh.vertices.view(np.ndarray)).to_torch() for mesh in meshes]

def merge_meshes_from_paths(list_of_mesh_paths , device =  'cpu'):
    combined = trimesh.util.concatenate([trimesh.load(mesh_path) for mesh_path in list_of_mesh_paths])
    return rudim_mesh(vertices=torch.tensor(combined.vertices.view(np.ndarray), device = device), faces=torch.tensor(combined.faces.view(np.ndarray), device = device))

def merge_pointclouds_from_paths(list_of_pcd_paths):
    combined = trimesh.util.concatenate([trimesh.load(mesh_path) for mesh_path in list_of_pcd_paths])
    
    
    return rudim_pointcloud(points=combined.vertices.view(np.ndarray), ).to_torch()

def merge_pointclouds_from_paths_forced(list_of_pcd_paths):
    combined_vertices = np.vstack([trimesh.load(mesh_path).vertices for mesh_path in list_of_pcd_paths])
    # combined = trimesh.util.concatenate([trimesh.load(mesh_path) for mesh_path in list_of_pcd_paths])
    return rudim_pointcloud(points=combined_vertices.view(np.ndarray), ).to_torch()

def merge_meshes(list_of_meshes):
    return trimesh.util.concatenate(list_of_meshes)

#===========================================================================================
# O3d legacy comparison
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

