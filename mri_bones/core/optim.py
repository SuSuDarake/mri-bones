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

from mri_bones.core.meshviewer import MeshViewer
from mri_bones.utils.bones import colour_bones,bone_to_bone_correspondances,skel_joints_name
from mri_bones.core.fitting_stages import get_fittiing_stages
from mri_bones.geometry.objectives import py3d_point_mesh_face_distance, chamfer_distance
from mri_bones.utils.process_geom import get_submesh
from mri_bones.utils.misc import profile_each_line

from dataclasses import dataclass
import warnings
import torch
import numpy as np
from pytorch3d.structures import Meshes, Pointclouds

# Precomputed tables
GT_BONES = colour_bones.keys()
FACE_TO_PART_SKEL = np.load("data/skel_faces_to_part.npy")
VERT_TO_PART_SKEL = np.load("data/skel_verts_to_part.npy")
SKEL_opt_bpts = np.array([0,1,6,2,7,15,20,17,22,16,21])
binary_transparency = np.array([[0.58,0.58,0.58,0.20], [0.58,0.58,0.58,0.80]])
SKEL_COLOR = binary_transparency[np.array([v in SKEL_opt_bpts for v in VERT_TO_PART_SKEL]).astype(int)].flatten()

def get_optimizer():
    return

@torch.no_grad
def precompute_skel_bone_masks(device):
    skel_bone_masks = {}
    for bone in GT_BONES:
        mask_v = torch.tensor(VERT_TO_PART_SKEL, device=device, dtype=torch.uint8)
        mask_f = torch.tensor(FACE_TO_PART_SKEL, device=device, dtype=torch.uint8)
        
        mask_v_ = torch.zeros_like(mask_v, device=device, dtype=torch.bool)
        mask_f_ = torch.zeros_like(mask_f, device=device, dtype=torch.bool)
        
        for skel_bone_name in bone_to_bone_correspondances['skel'][bone]:
            mask_v_ |= torch.where(mask_v == skel_joints_name.index(skel_bone_name), True, mask_v_)
            mask_f_ |= torch.where(mask_f == skel_joints_name.index(skel_bone_name), True, mask_f_)
        skel_bone_masks[bone] = {'mask_v': mask_v_.nonzero().squeeze(), 'mask_f': mask_f_.nonzero().squeeze()}
    return skel_bone_masks
        
SKEL_BONE_SEG = precompute_skel_bone_masks('cuda')


#==========================================================================
@dataclass
class optim_output:
    dJ: torch.tensor = None
    poses: torch.tensor = None
    betas: torch.tensor = None
    trans: torch.tensor = None
    per_bone_scale: torch.tensor = None
    
@dataclass
class param_pack:
    dJ: torch.tensor = None
    poses: torch.tensor = None
    betas: torch.tensor = None
    trans: torch.tensor = None
    per_bone_scale: torch.tensor = None

#==========================================================================     
# TODO: Create something more generic (in the amalthea spirit but more modular), need may arise for mesh to mesh reg ?

#@profile_each_line
def optim_JointsDisplacement(params, skel_init, skel_layer ,gt_bones_batch_dict, visualize, watch_job, device,debug):
    
    print("Preparing Optim")
    stages = get_fittiing_stages(params, debug)['optim_JointsDisplacement']
    print("===============================================================================================")
    # Instantiate meshviewer and add elements from pointclouds
    batch_size = skel_init['poses_init'].shape[0]
    # Forward skel with joints locations
    with torch.no_grad():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = skel_layer.forward(poses=skel_init['poses_init'], 
                                        betas=skel_init['betas_init'], 
                                        trans=skel_init['trans_init'], 
                                        dJ=params[0],
                                        poses_type='skel', 
                                        skelmesh=True)
    # Instantiate meshViewer
    if visualize:
        mv = MeshViewer()
        for bone in colour_bones:
            mv.create_pointcloud(points=gt_bones_batch_dict[bone].points[watch_job].cpu().numpy(), color=colour_bones[bone], pcd_name=bone)
        mv.update_mesh(vertices=output.skel_verts[watch_job].cpu().numpy(), faces=skel_layer.skel_f.cpu().numpy(), color=SKEL_COLOR, mesh_name="skel_mesh")
        mv.create_pointcloud(points=output.joints[watch_job].cpu().numpy(), color=(1.,0.,0., 1.), pcd_name='joints', radius=0.01)
        
    # Trasform to torch
    for bone in GT_BONES:
        gt_bones_batch_dict[bone] = gt_bones_batch_dict[bone].to_py3d(device=device)
        
    # Merge into batched point cloud
    batch_pointcloud = None 
    
    # Define optimizer
    optimizer = torch.optim.LBFGS(params, **stages['lbfgs'])
    
    # Global counter (inside closure for lbgs, do not seem to be able to select it internally to optmizer)
    cntr = 0
    
    # define closure
    def closure():
        # reset grads
        optimizer.zero_grad()
        
        loss = 0.
        loss_str = ''
        
        # https://docs.python.org/3/reference/simple_stmts.html#grammar-token-nonlocal_stmt
        nonlocal cntr
        cntr = cntr + 1
        
        # TODO: generic way to pass params to optimizer
        # Params
        dJ=params[0]
        weights = stages['weights']
        # Forward skel with joints locations adn other parameters
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = skel_layer.forward(poses=skel_init['poses_init'], 
                                        betas=skel_init['betas_init'], 
                                        trans=skel_init['trans_init'], 
                                        dJ=dJ,
                                        poses_type='skel', 
                                        skelmesh=True)
        #==================================================================================
        # Compare bone per bone with s2m/m2s
        if( ('w_s2m_per_part' in weights and weights['w_s2m_per_part']>0.) or ('w_m2s_per_part' in weights and weights['w_m2s_per_part']>0.) ):
            # TODO: batch this as well ?
            s2m_loss = 0.
            m2s_loss = 0.
            for bone in GT_BONES:
                # Get skel mesh
                bone_meshes = segment_skel_mesh(output, skel_layer, bone, device)
                s2m_dist,m2s_dist, _, _ = py3d_point_mesh_face_distance(
                                            meshes=bone_meshes.to(device),
                                            pcls=gt_bones_batch_dict[bone].to(device),
                                            do_f2p=('w_m2s_per_part' in weights and weights['w_m2s_per_part']>0.)
                                        )
                loss_str += ', s2m_dist(mean)_for_{}: {:.6f}'.format(bone, s2m_dist.mean().item())
                # TODO: Add gmo
                s2m_loss += weights['w_s2m_per_part'] * s2m_dist.sum() if ('w_s2m_per_part' in weights and weights['w_s2m_per_part']>0.) else 0.
                m2s_loss += weights['w_m2s_per_part'] * m2s_dist.sum() if ('w_m2s_per_part' in weights and weights['w_m2s_per_part']>0.) else 0.
            
            #print(dJ[watch_job].flatten())
            loss += s2m_loss + m2s_loss
            if(('w_s2m_per_part' in weights and weights['w_s2m_per_part']>0.)):
                loss_str += ', s2m_loss_per_part: {:.6f}'.format(s2m_loss.item())
            if(('w_m2s_per_part' in weights and weights['w_m2s_per_part']>0.)):
                loss_str += ', m2s_loss_per_part: {:.6f}'.format(m2s_loss.item())
                
        #==================================================================================
        # Compare bone per bone with point to point (chamfer)
        if( ('w_p2v_per_part' in weights and weights['w_p2v_per_part']>0.) or ('w_v2p_per_part' in weights and weights['w_v2p_per_part']>0.) ):
            # TODO: batch this as well ?
            p2v_loss = 0.
            v2p_loss = 0.
            for bone in GT_BONES:
                # Get skel mesh
                v2p_dist, p2v_dist, _, _ = chamfer_distance(
                                            x=output.skel_verts[:, SKEL_BONE_SEG[bone]['mask_v']],
                                            y=gt_bones_batch_dict[bone].to(device))
                                        
                loss_str += ', p2v_dist(mean)_for_{}: {:.6f}'.format(bone, p2v_dist.mean().item())
                # TODO: Add gmo
                p2v_loss += weights['w_p2v_per_part'] * p2v_dist.sum() if ('w_p2v_per_part' in weights and weights['w_p2v_per_part']>0.) else 0.
                v2p_loss += weights['w_v2p_per_part'] * v2p_dist.sum() if ('w_v2p_per_part' in weights and weights['w_v2p_per_part']>0.) else 0.
            
            #print(dJ[watch_job].flatten())
            loss += p2v_loss + v2p_loss
            if(debug):
                if(('w_v2p_per_part' in weights and weights['w_v2p_per_part']>0.)):
                    loss_str += ', v2p_loss_per_part: {:.6f}'.format(v2p_loss.item())
                if(('w_p2v_per_part' in weights and weights['w_p2v_per_part']>0.)):
                    loss_str += ', p2v_loss_per_part: {:.6f}'.format(p2v_loss.item())
                
        #==================================================================================
        # Compare bone per bone with s2m/m2s to the full skel
        if( ('w_s2m_full' in weights and weights['w_s2m_full']>0.) or ('w_m2s_full' in weights and weights['w_m2s_full']>0.) ):
            # TODO: batch this as well ?
            s2m_loss = 0.
            m2s_loss = 0.
            
            for bone in GT_BONES:
                skel_meshes = Meshes(
                    verts=output.skel_verts,
                    faces=skel_layer.skel_f.unsqueeze(0).expand(output.skel_verts.shape[0],-1,3))
                
                bone_meshes = segment_skel_output(output, skel_layer, bone, device)
                s2m_dist,_, m2s_dist, _ = py3d_point_mesh_face_distance(
                                            meshes=skel_meshes.to(device),
                                            pcls=gt_bones_batch_dict[bone].to(device),
                                            do_f2p=('w_m2s_full' in weights and weights['w_m2s_full']>0.)
                                        )
                # TODO: Add gmo
                s2m_loss += weights['w_s2m_full'] * s2m_dist.sum() if ('w_s2m_full' in weights and weights['w_s2m_full']>0.) else 0.
                m2s_loss += weights['w_m2s_full'] * m2s_dist.sum() if ('w_m2s_full' in weights and weights['w_m2s_full']>0.) else 0.
            
            #print(dJ[watch_job].flatten())
            loss += s2m_loss
            if(('w_s2m_full' in weights and weights['w_s2m_full']>0.)):
                loss_str += ', s2m_loss_full: {:.6f}'.format(s2m_loss.item())
            if(('w_m2s_full' in weights and weights['w_m2s_full']>0.)):
                loss_str += ', m2s_loss_full: {:.6f}'.format(m2s_loss.item())
            
        # Backwards with ya!
        loss.backward()    
        
        # Debug gradients
        if(debug):
            print(f"DEBUG: dJ grad norm: {torch.norm(dJ.grad[watch_job], dim=1).flatten()}")
            print(f"DEBUG: dJ norm: {torch.norm(dJ[watch_job], dim=1).flatten()}")
        
        
        if(visualize):
            # Uppdate skel mesh
            mv.update_mesh(vertices=output.skel_verts[watch_job].clone().detach().cpu().numpy(), 
                           faces=skel_layer.skel_f.detach().cpu().numpy(), 
                           color=SKEL_COLOR, mesh_name="skel_mesh")
            # Update joints
            mv.create_pointcloud(points=output.joints[watch_job].detach().cpu().numpy(), color=(1.,0.,0.), pcd_name='joints', radius=0.01)
        
        print('Step: {:05d} | total_loss stage = {:.6f}{}'.format(cntr, loss, loss_str))
        return loss
    
    #==================================================================================
    from tqdm import trange
    pbar = trange(stages['num_steps'], leave=False)
    for i in pbar:
        print(f"Iteration {i}")
        print("===============================================================================================")
        loss = optimizer.step(closure).item()
    
    if visualize:
        mv.close_viewer()
        
    return None


def segment_skel_output(output, skel_model, bone, device):
    assert bone in GT_BONES 
    # Segment bone vertices and faces
    return Meshes(verts=output.skel_verts[:,SKEL_BONE_SEG[bone]['mask_v']],
                  faces=skel_model.skel_f[SKEL_BONE_SEG[bone]['mask_f']].unsqueeze(0).expand(output.skel_verts.shape[0],-1,3))
    
def segment_skel_mesh(output, skel_model, bone, device):
    assert bone in GT_BONES
    #return Meshes(verts=output.skel_verts[:, SKEL_BONE_SEG[bone]['mask_v']],
    #              faces=skel_model.skel_f[SKEL_BONE_SEG[bone]['mask_f']].unsqueeze(0).expand(output.skel_verts.shape[0],-1,3))
    skel_mesh =  Meshes(
                    verts=output.skel_verts,
                    faces=skel_model.skel_f.unsqueeze(0).expand(output.skel_verts.shape[0],-1,3))
    return skel_mesh.submeshes(
        face_indices=SKEL_BONE_SEG[bone]['mask_f'].unsqueeze(0).expand(
            output.skel_verts.shape[0],SKEL_BONE_SEG[bone]['mask_f'].shape[0]).to(device))
