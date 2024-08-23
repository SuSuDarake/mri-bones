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

from __future__ import absolute_import
from __future__ import print_function
from __future__ import division


import numpy as np
import trimesh
import pyrender
from mri_bones.utils.bones import colour_bones, SKEL_COLOR


""" 
Debug renderer of in optimization geometry rendering.
"""


# Fixes patchify material and inconsistent alpha channels on smaller monitor (why dunno, probably an out of date backend of openGL)
import os
#os.environ["PYOPENGL_PLATFORM"] = "osmesa"

# Adapted from https://pytorch3d.readthedocs.io/en/latest/_modules/pytorch3d/renderer/cameras.html#look_at_rotation
def look_at_rotation(
    camera_position, at=((0, 0, 0),), up=((0, 1, 0),), device: str = "cpu"
) -> np.array:
    import torch.nn.functional as F
    import torch
    """
    This function takes a vector 'camera_position' which specifies the location
    of the camera in world coordinates and two vectors `at` and `up` which
    indicate the position of the object and the up directions of the world
    coordinate system respectively. The object is assumed to be centered at
    the origin.

    The output is a rotation matrix representing the transformation
    from world coordinates -> view coordinates.

    Args:
        camera_position: position of the camera in world coordinates
        at: position of the object in world coordinates
        up: vector specifying the up direction in the world coordinate frame.

    The inputs camera_position, at and up can each be a
        - 3 element tuple/list
        - torch tensor of shape (1, 3)
        - torch tensor of shape (N, 3)

    The vectors are broadcast against each other so they all have shape (N, 3).

    Returns:
        R: (N, 3, 3) batched rotation matrices
    """
    # Format input and broadcast
    camera_position, at, up = torch.tensor(camera_position).reshape(1,-1).to(torch.float32), torch.tensor(at).reshape(1,-1).to(torch.float32), torch.tensor(up).reshape(1,-1).to(torch.float32)
    for t, n in zip([camera_position, at, up], ["camera_position", "at", "up"]):
        if t.shape[-1] != 3:
            msg = "Expected arg %s to have shape (N, 3); got %r"
            raise ValueError(msg % (n, t.shape))
    z_axis = F.normalize(at - camera_position, eps=1e-5)
    x_axis = F.normalize(torch.cross(up, z_axis, dim=1), eps=1e-5)
    y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=1), eps=1e-5)
    is_close = torch.isclose(x_axis, torch.tensor(0.0), atol=5e-3).all(
        dim=1, keepdim=True
    )
    if is_close.any():
        replacement = F.normalize(torch.cross(y_axis, z_axis, dim=1), eps=1e-5)
        x_axis = torch.where(is_close, replacement, x_axis)
    R = torch.cat((x_axis[:, None, :], y_axis[:, None, :], z_axis[:, None, :]), dim=1)
    return R.transpose(1, 2).cpu().numpy()

# Viewer for meshes, pointclouds and landmarks. Intrfaces nicely with optimization
# Opaque so no doc :)
class MeshViewer(object):

    def __init__(self, width=1200, height=800,
                 body_color=(1.0, 1.0, 0.9, 1.0),
                 registered_keys=None):
        super(MeshViewer, self).__init__()

        if registered_keys is None:
            registered_keys = dict()

        self.mat_constructor = pyrender.MetallicRoughnessMaterial
        self.mesh_constructor = trimesh.Trimesh
        self.trimesh_to_pymesh = pyrender.Mesh.from_trimesh
        self.transf = trimesh.transformations.rotation_matrix

        self.body_color = body_color
        self.scene = pyrender.Scene(bg_color=[83. / 255., 92. / 255., 93. / 255., 0.0],
                                    ambient_light=(0.3, 0.3, 0.3))
        # https://github.com/mmatl/pyrender/issues/137
        self._flags = pyrender.RenderFlags.RGBA 
        #self.renderer = pyrender.OffscreenRenderer(width, height)

        pc = pyrender.PerspectiveCamera(yfov=np.pi / 3.0,
                                        aspectRatio=float(width) / height)
        camera_pose = np.eye(4)
        cam_R = look_at_rotation(camera_position=(0.,0.,0.,), up=(0,0,1), at=(-1,0,0))
        camera_pose[:3, 3] = np.array([-3., 0., 1.])
        camera_pose[:3, :3] = cam_R
        self.scene.add(pc, pose=camera_pose)

        self.viewer = pyrender.Viewer(self.scene, use_raymond_lighting=True,
                                      viewport_size=(width, height),
                                      cull_faces=False,
                                      run_in_thread=True,
                                      registered_keys=registered_keys)

    def is_active(self):
        return self.viewer.is_active

    def close_viewer(self):
        if self.viewer.is_active:
            self.viewer.close_external()

    def create_mesh(self, vertices, faces, color=(0.3, 0.3, 0.3, 1.0),wireframe=False):
        material = None
        if(len(color)==4):
            material = self.mat_constructor(
                metallicFactor=0.0,
                alphaMode='BLEND',
                baseColorFactor=color)
            mesh = self.mesh_constructor(vertices, faces)
            return self.trimesh_to_pymesh(mesh, material=material)
            
        mesh = self.mesh_constructor(vertices, faces, vertex_colors=(color*255).reshape(-1,4).astype(int))
        return self.trimesh_to_pymesh(mesh, material=material)
    
    # TODO: pcds are generally not updated if so, implement update_pcd function
    # TODO: maybe use sprites?
    def create_pointcloud(self, points, color=(0.3, 0.3, 0.3, 1.0), radius=0.005, pcd_name='cloud_mesh'):
        sm = trimesh.creation.uv_sphere(radius=radius)
        sm.visual.vertex_colors = color
        tfs = np.tile(np.eye(4), (len(points), 1, 1))
        tfs[:,:3,3] = points
        m = pyrender.Mesh.from_trimesh(sm, poses=tfs)
        self.update_scene(m, mesh_name=pcd_name)

        return True

    def update_mesh(self, vertices, faces, mesh_name='body_mesh', color=None):
        if not self.viewer.is_active:
            return
        self.viewer.render_lock.acquire()
        for node in self.scene.get_nodes():
            if node.name == mesh_name:
                self.scene.remove_node(node)
                break
        if color is None:
            color = self.body_color
        body_mesh = self.create_mesh(vertices, faces, color=color)
        self.scene.add(body_mesh, name=mesh_name)
        self.viewer.render_lock.release()

    def update_scene(self, mesh, mesh_name='body_mesh', color=None):
        if not self.viewer.is_active:
            return
        self.viewer.render_lock.acquire()
        for node in self.scene.get_nodes():
            if node.name == mesh_name:
                self.scene.remove_node(node)
                break
        if color is None:
            color = self.body_color
        self.scene.add(mesh, name=mesh_name)
        self.viewer.render_lock.release()
        
    @staticmethod
    def render_live_viewer(mv, output=None, skel_layer=None, watch_job=0, gt_bones_batch_dict=None, output_0=None)-> None:
        if(gt_bones_batch_dict is not None):
            for bone in colour_bones:
                mv.create_pointcloud(points=gt_bones_batch_dict[bone].points[watch_job].cpu().numpy(), color=colour_bones[bone], radius=0.003, pcd_name=bone)
        if(output is not None):
            # Skin colour to override patchy material
            skin_color = np.repeat([[1., 0.7, 0.8, 0.1]], output.skin_verts[watch_job].shape[0], 0)
            mv.update_mesh(vertices=output.skel_verts[watch_job].cpu().detach().numpy(), faces=skel_layer.skel_f.cpu().detach().numpy(), color=SKEL_COLOR[skel_layer.gender], mesh_name="skel_mesh")
            mv.create_pointcloud(points=output.joints[watch_job].cpu().detach().numpy(), color=(1.,0.,0., 1.), pcd_name='joints', radius=0.01)
            mv.update_mesh(vertices=output.skin_verts[watch_job].cpu().detach().numpy(), faces=skel_layer.skin_f.cpu().detach().numpy(), color=skin_color, mesh_name="skin_mesh")
            #mv.create_pointcloud(points=output.skel_verts[watch_job][sacrum_vert_mask_female].cpu().numpy(), color=(1.,0.,0., 1.), pcd_name='joints', radius=0.01)   
        if(output_0 is not None):
            #  Turning interactive mode off by force
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.cm as cm; 
            import matplotlib.pyplot as plt; 
            
            norm = plt.Normalize(); 
            offset = np.array([[0., -1.5, 0.]])
            from mri_bones.geometry.objectives import chamfer_distance
            
            _,_,_,_, v2p_dist, p2v_dist = chamfer_distance(
                                                        x=output.skin_verts[watch_job].unsqueeze(0),
                                                        y=output_0.skin_verts[watch_job].unsqueeze(0))
            diff_val = v2p_dist.detach().cpu().numpy()
            print(f"min: {diff_val.min()}, max: {diff_val.max()}")
            diff_color=cm.jet(norm(diff_val)) 
            mv.update_mesh(
                vertices=output.skin_verts[watch_job].cpu().detach().numpy() + offset, 
                faces=skel_layer.skin_f.cpu().detach().numpy(), 
                color=diff_color, mesh_name="skin_mesh_diff")

