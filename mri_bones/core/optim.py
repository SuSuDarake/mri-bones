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
from mri_bones.utils.bones import colour_bones,bone_to_bone_correspondances,skel_joints_name,bone_to_joint_id_correspondances
from mri_bones.core.fitting_stages import get_fitting_stages, param_pack ,results_pack
from mri_bones.geometry.objectives import py3d_point_mesh_face_distance, chamfer_distance, GMoF, auto_regularizer
from mri_bones.utils.misc import profile_each_line

import warnings
import torch
import numpy as np
import pickle
from pytorch3d.structures import Meshes



#==========================================================================     
# Precomputed tables
GT_BONES = colour_bones.keys()
FACE_TO_PART_SKEL_MALE = np.load("data/skel_faces_to_part_male.npy")
VERT_TO_PART_SKEL_MALE = np.load("data/skel_verts_to_part_male.npy")
FACE_TO_PART_SKEL_FEMALE = np.load("data/skel_faces_to_part_female.npy")
VERT_TO_PART_SKEL_FEMALE = np.load("data/skel_verts_to_part_female.npy")


VERT_TO_PART_SKEL = {
    'male':VERT_TO_PART_SKEL_MALE,
    'female':VERT_TO_PART_SKEL_FEMALE,
}

FACE_TO_PART_SKEL = {
    'male':FACE_TO_PART_SKEL_MALE,
    'female':FACE_TO_PART_SKEL_FEMALE,
}
SKEL_opt_bpts = np.array([0,1,6,2,7,15,20,17,22,16,21])
binary_transparency = np.array([[0.58,0.58,0.58,0.20], [0.58,0.58,0.58,0.80]])
SKEL_COLOR = {
    'female': binary_transparency[np.array([v in SKEL_opt_bpts for v in VERT_TO_PART_SKEL_FEMALE]).astype(int)].flatten(),
    'male': binary_transparency[np.array([v in SKEL_opt_bpts for v in VERT_TO_PART_SKEL_MALE]).astype(int)].flatten(),
}
# Remove Sacrum
sacrum_vert_mask_female = pickle.load(open("data/pelvis_nosacrum_indices_mask_female.pkl", "rb"))
sacrum_vert_mask_male = pickle.load(open("data/pelvis_nosacrum_indices_mask_male.pkl", "rb"))
sacrum_vert_mask = {
    'female': torch.tensor(sacrum_vert_mask_female, dtype=torch.int64),
    'male':torch.tensor(sacrum_vert_mask_male, dtype=torch.int64),
}
# Change colour for sacrum (through sacrum vert ids)
SKEL_COLOR['female'].reshape(-1,4)[list(set((VERT_TO_PART_SKEL_FEMALE == 0).nonzero()[0]) - set(sacrum_vert_mask_female))] = binary_transparency[0]
SKEL_COLOR['male'].reshape(-1,4)[list(set((VERT_TO_PART_SKEL_MALE == 0).nonzero()[0]) - set(sacrum_vert_mask_male))] = binary_transparency[0]
SKEL_COLOR['female'] = SKEL_COLOR['female'].flatten()
SKEL_COLOR['male'] = SKEL_COLOR['male'].flatten()
#==========================================================================     


@torch.no_grad
def precompute_skel_bone_masks(device, gender):
    skel_bone_masks = {}
    print("WARNING: Sacral bone faces are not removed (only faces) !!!")
    for bone in GT_BONES:
        # If bone is belvis remove Sacrm
        mask_v = torch.tensor(VERT_TO_PART_SKEL[gender], device=device, dtype=torch.uint8)
        mask_f = torch.tensor(FACE_TO_PART_SKEL[gender], device=device, dtype=torch.uint8)
        
        mask_v_ = torch.zeros_like(mask_v, device=device, dtype=torch.bool)
        mask_f_ = torch.zeros_like(mask_f, device=device, dtype=torch.bool)
        
        for skel_bone_name in bone_to_bone_correspondances['skel'][bone]:
            mask_v_ |= torch.where(mask_v == skel_joints_name.index(skel_bone_name), True, mask_v_)
            mask_f_ |= torch.where(mask_f == skel_joints_name.index(skel_bone_name), True, mask_f_)
        skel_bone_masks[bone] = {'mask_v': mask_v_.nonzero().squeeze(), 'mask_f': mask_f_.nonzero().squeeze()}
    # Remove sacrum
    skel_bone_masks['Pelvis']['mask_v'] = sacrum_vert_mask[gender].to(device)
    return skel_bone_masks

        

#==========================================================================     
# TODO: Create something more generic (in the amalthea spirit but more modular), need may arise for mesh to mesh reg ?

#@profile_each_line
def optim_func(stages, skel_opt, skel_layer ,gt_bones_batch_dict, visualize, watch_job, device,debug):
    print("Preparing Optim")
    print("===============================================================================================")
    # Instantiate meshviewer and add elements from pointclouds
    # Save initial skel
    skel_opt_prev = skel_opt.detach_ownership_cuda()
    
    # Done once per launch    
    SKEL_BONE_SEG = precompute_skel_bone_masks('cuda', skel_layer.gender)
    
    # Forward skel with joints locations
    with torch.no_grad():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = skel_layer.forward(poses=skel_opt.poses, 
                                        betas=skel_opt.betas, 
                                        trans=skel_opt.trans, 
                                        dJ=skel_opt.dJ,
                                        poses_type='skel', 
                                        skelmesh=True)
    # Instantiate meshViewer
    if visualize:
        mv = MeshViewer()
        for bone in colour_bones:
            mv.create_pointcloud(points=gt_bones_batch_dict[bone].points[watch_job].cpu().numpy(), color=colour_bones[bone], pcd_name=bone)
        mv.update_mesh(vertices=output.skel_verts[watch_job].cpu().numpy(), faces=skel_layer.skel_f.cpu().numpy(), color=SKEL_COLOR[skel_layer.gender], mesh_name="skel_mesh")
        mv.create_pointcloud(points=output.joints[watch_job].cpu().numpy(), color=(1.,0.,0., 1.), pcd_name='joints', radius=0.01)
        #mv.create_pointcloud(points=output.skel_verts[watch_job][sacrum_vert_mask_female].cpu().numpy(), color=(1.,0.,0., 1.), pcd_name='joints', radius=0.01)
       
    #========================================================================================= 
    # Transform to torch
    gt_bones_batch_dict_ = {}
    for bone in stages['bones']:
        gt_bones_batch_dict_[bone] = gt_bones_batch_dict[bone].deep_copy().to_py3d(device=device)
        
    # Merge into batched point cloud
    batch_pointcloud = None 
    
    # Define optimizer
    optimizer = torch.optim.LBFGS(stages['opt'], **stages['optimizer'])
    if(stages['optimizer']['tolerance_change'] > 1.):
        print((f"WARNING: You are setting learning rate to {stages['optimizer']['tolerance_change']} > 1."))
    
    # Global counter (inside closure for lbgs, do not seem to be able to select it internally to optmizer) and other parameters
    cntr = 0
    first_iter_results = results_pack()
    
    # Objective functions
    gmo_s2m = GMoF(stages['rho_s2m']) if 'rho_s2m' in stages else None
    gmo_p2p = GMoF(stages['rho_p2p']) if 'rho_p2p' in stages else None
    
    
    # define closure
    def closure(backwards=True):
        # reset grads (only for opts params)
        optimizer.zero_grad()
        
        loss = 0.
        loss_str = ''
        
        # https://docs.python.org/3/reference/simple_stmts.html#grammar-token-nonlocal_stmt
        nonlocal cntr
        #nonlocal first_iter_results
        cntr = cntr + 1
        
        # TODO: generic way to pass params to optimizer
        # Params
        weights = stages['weights']
        
        # Forward skel with joints locations and other parameters
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            output = skel_layer.forward(poses=skel_opt.poses, 
                                        betas=skel_opt.betas, 
                                        trans=skel_opt.trans, 
                                        dJ=skel_opt.dJ,
                                        poses_type='skel', 
                                        skelmesh=True)
        #==================================================================================
        # Compare bone per bone with s2m/m2s
        if( ('w_s2m_per_part' in weights and weights['w_s2m_per_part']>0.) or ('w_m2s_per_part' in weights and weights['w_m2s_per_part']>0.) ):
            # TODO: batch this as well ?
            s2m_loss = 0.
            m2s_loss = 0.
            for bone in stages['bones']:
                # Get skel mesh
                bone_meshes = segment_skel_mesh(output, skel_layer, bone, device)
                s2m_dist,m2s_dist, _, _ = py3d_point_mesh_face_distance(
                                            meshes=bone_meshes.to(device),
                                            pcls=gt_bones_batch_dict_[bone].to(device),
                                            do_f2p=('w_m2s_per_part' in weights and weights['w_m2s_per_part']>0.)
                                        )
                if(debug):
                    loss_str += ', s2m_dist(mean)_for_{}: {:.6f}'.format(bone, s2m_dist.mean().item())

                s2m_loss += weights['w_s2m_per_part'] * s2m_dist.sum() if ('w_s2m_per_part' in weights and weights['w_s2m_per_part']>0.) else 0.
                m2s_loss += weights['w_m2s_per_part'] * m2s_dist.sum() if ('w_m2s_per_part' in weights and weights['w_m2s_per_part']>0.) else 0.
                
            # Save first iteration for comparison
            if(cntr==1):
                first_iter_results=results_pack(v2p_dist=v2p_dist.detach().cpu(), p2v_dist=p2v_dist.detach().cpu())
            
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
            for bone in stages['bones']:
                # Get skel mesh
                
                v2p_dist_sqr, p2v_dist_sqr, v2p_norm, p2v_norm, v2p_dist, p2v_dist = chamfer_distance(
                                                                                        x=output.skel_verts[:, SKEL_BONE_SEG[bone]['mask_v']],
                                                                                        y=gt_bones_batch_dict_[bone].points_padded().to(device))
                if(debug):                        
                    loss_str += ', p2v_dist(mean)_for_{}: {:.6f}'.format(bone, p2v_dist.mean().item())

                p2v_loss += weights['w_p2v_per_part'] * p2v_dist_sqr.sum() if ('w_p2v_per_part' in weights and weights['w_p2v_per_part']>0.) else 0.
                v2p_loss += weights['w_v2p_per_part'] * v2p_dist_sqr.sum() if ('w_v2p_per_part' in weights and weights['w_v2p_per_part']>0.) else 0.
                
                # Debug points viz
                if(debug and visualize):
                    mv.create_pointcloud(points=output.skel_verts[:, SKEL_BONE_SEG[bone]['mask_v']][watch_job].detach().cpu().numpy(), color=(0.,1.,0.), radius=0.002, pcd_name='debug skel')
                    mv.create_pointcloud(points=gt_bones_batch_dict_[bone].points_padded()[watch_job].cpu().numpy(), color=(0.,0.,1.), radius=0.002, pcd_name='debug bon')
                
            # Save first iteration for comparison
            #if(cntr==1):
            #    first_iter_results=results_pack(v2p_dist=v2p_dist.detach().cpu(), p2v_dist=p2v_dist.detach().cpu())
                                    
            if(debug):
                print("Optimized pack")
                print(skel_opt)
    
            loss += p2v_loss + v2p_loss
            
            if(('w_v2p_per_part' in weights and weights['w_v2p_per_part']>0.)):
                loss_str += ', v2p_loss_per_part: {:.6f}'.format(v2p_loss.item())
            if(('w_p2v_per_part' in weights and weights['w_p2v_per_part']>0.)):
                loss_str += ', p2v_loss_per_part: {:.6f}'.format(p2v_loss.item())     
        
        #==================================================================================
        # Regularizers
        if('w_betas' in weights and weights['w_betas']>0.):
            shape_loss = auto_regularizer(skel_opt.betas) * weights['w_betas']

            loss += shape_loss
            loss_str += ', shape reg loss: {:.4f}'.format(shape_loss.item())
            
        if('w_betas_prev' in weights and weights['w_betas_prev']>0.):
            shape_loss = auto_regularizer(skel_opt.betas - skel_opt_prev.betas) * weights['w_betas_prev']

            loss += shape_loss
            loss_str += ', shape previous loss: {:.4f}'.format(shape_loss.item())
            
        if('w_dJ' in weights and weights['w_dJ']>0.):
            shape_loss = auto_regularizer(skel_opt.dJ) * weights['w_dJ']

            loss += shape_loss
            loss_str += ', dJ reg: {:.4f}'.format(shape_loss.item())
        
              
        #==================================================================================
        # Compare bone per bone with s2m/m2s to the full skel
        if( ('w_s2m_full' in weights and weights['w_s2m_full']>0.) or ('w_m2s_full' in weights and weights['w_m2s_full']>0.) ):
            # TODO: batch this as well ?
            s2m_loss = 0.
            m2s_loss = 0.
            
            for bone in stages['bones']:
                skel_meshes = Meshes(
                    verts=output.skel_verts,
                    faces=skel_layer.skel_f.unsqueeze(0).expand(output.skel_verts.shape[0],-1,3))
                
                bone_meshes = segment_skel_output(output, skel_layer, bone, device)
                s2m_dist,_, m2s_dist, _ = py3d_point_mesh_face_distance(
                                            meshes=skel_meshes.to(device),
                                            pcls=gt_bones_batch_dict_[bone].to(device),
                                            do_f2p=('w_m2s_full' in weights and weights['w_m2s_full']>0.)
                                        )
                # TODO: Add gmo
                s2m_loss += weights['w_s2m_full'] * s2m_dist.sum() if ('w_s2m_full' in weights and weights['w_s2m_full']>0.) else 0.
                m2s_loss += weights['w_m2s_full'] * m2s_dist.sum() if ('w_m2s_full' in weights and weights['w_m2s_full']>0.) else 0.
            
            #print(dJ[watch_job].flatten())
            loss += s2m_loss+m2s_loss
            
            if(('w_s2m_full' in weights and weights['w_s2m_full']>0.)):
                loss_str += ', s2m_loss_full: {:.6f}'.format(s2m_loss.item())
            if(('w_m2s_full' in weights and weights['w_m2s_full']>0.)):
                loss_str += ', m2s_loss_full: {:.6f}'.format(m2s_loss.item())
            
        # Backwards with ya!
        if(backwards):
            loss.backward()  
            # If freeze, freeze the corresponding params of the rest
            # For safety reasons not zeroing the gardients after backwards?
            # https://discuss.pytorch.org/t/how-to-disactivate-the-require-grad-for-a-specific-element-in-the-tensor/107689
            if('freeze_rest' in stages and stages['freeze_rest']):
                to_freeze = range(24)
                for bone in stages['bones']:
                    to_freeze = list(set(to_freeze) - set(bone_to_joint_id_correspondances['skel'][bone]))
                skel_opt.dJ.grad[:, to_freeze] *= 0.   
                
            # Debug gradients
            if(debug):
                print(f"DEBUG: dJ grad norm: {torch.norm(skel_opt.dJ.grad[watch_job], dim=1).flatten()}")
                print(f"DEBUG: dJ norm: {torch.norm(skel_opt.dJ[watch_job], dim=1).flatten()}")
            
            
            if(visualize):
                # Uppdate skel mesh
                mv.update_mesh(vertices=output.skel_verts[watch_job].clone().detach().cpu().numpy(), 
                            faces=skel_layer.skel_f.detach().cpu().numpy(), 
                            color=SKEL_COLOR[skel_layer.gender], mesh_name="skel_mesh")
                # Update joints
                mv.create_pointcloud(points=output.joints[watch_job].detach().cpu().numpy(), color=(1.,0.,0.), pcd_name='joints', radius=0.01)
            
            print('Step: {:05d} | total_loss stage = {:.6f}{}'.format(cntr, loss, loss_str))
            return loss
        
        # Force the optimizer to loop once with the latest results and stop
        return loss
    
    #==================================================================================
    results_list = []
    from tqdm import trange
    pbar = trange(stages['num_steps'], leave=False)
    for i in pbar:
        results_list.append({})
        print(f"Iteration {i}")
        print("===============================================================================================")
        loss = optimizer.step(closure).item()
        # Reset counter
        cntr = 0
        results_list[i]['skel_opt'] = skel_opt
        
    if visualize:
        mv.close_viewer()
        
    return results_list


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
