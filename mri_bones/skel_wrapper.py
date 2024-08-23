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
import os
import sys
import pathlib
import numpy as np
import pickle
import torch
from psbody.mesh import Mesh
import trimesh 

from mri_bones.utils.misc import modules_aesthetic_wrapper
from mri_bones.utils.bones import skel_color_arr_np, skel_joints_name
from mri_bones.utils.process_geom import get_submesh

# external deps
from skel.alignment.aligner import SkelFitter, load_smpl_seq
from skel.skel_model import SKEL
from aitviewer.renderables.skel import SKELSequence

"""
SKEL wrapper, launches model baseline
"""

def skel_wrapper(func):
    # Change directories for skell funcs
    def wrap(*args, **kwargs):
        #Change working dir for skel
        proj_cwd = os.getcwd()
        os.chdir(os.path.join(proj_cwd, 'deps', 'SKEL'))
        ret = func(*args, **kwargs)
        # Change back
        os.chdir(proj_cwd)
        # return args
        return ret
    return wrap

@skel_wrapper
def create_skel_layer(data, output_folder, description, threads, debug, gender, force=False, device='cuda:0', freevert_mesh=None, new_regressor_path=None):
    # If debug and result pickle exists
    if(not os.path.exists(os.path.join(output_folder, "skel.pkl")) or debug or True): 
        batch_size = 2
        skel_fitter = SkelFitter(gender=gender, device=device)
        if(new_regressor_path is not None):
            from skel.skel_model import SKEL
            skel_fitter.skel  = SKEL(gender=gender, custom_joint_reg_path=new_regressor_path).to(device)
        skel_seq = skel_fitter.fit(np.repeat(data['trans'].reshape(1,-1), batch_size, axis=0).reshape(batch_size,-1), 
                                np.repeat(data['betas'].reshape(1,-1), batch_size, axis=0).reshape(batch_size,-1)[:,:10], 
                                np.repeat(np.hstack((data['global_rot'], data['pose'], np.zeros(6))).reshape(1,-1), batch_size, axis=0).reshape(batch_size,-1), 
                                batch_size = batch_size,
                                skel_data_init=None, 
                                force_recompute=True,
                                debug=debug,)
                                #freevert_mesh=freevert_mesh,)
        skel_layer = skel_fitter.skel
    else:
        print('Loading aligned SKEL sequence to {}'.format(output_folder))
        skel_seq = pickle.load(open(os.path.join(output_folder, "skel.pkl"), 'rb'))
        from skel.skel_model import SKEL
        skel_layer = SKEL(gender).to(device)
    return skel_layer, skel_seq

# TODO: modify this if any issue come up with skel layer
@skel_wrapper
def run_skel_seq_fit(skel_layer, skel_seq, output_folder, description, threads, debug, gender, force=False, device='cuda:0'):
    return SKELSequence(skel_layer=skel_layer, 
                            betas=torch.tensor(skel_seq['betas'], device=device), 
                            poses_body=torch.tensor(skel_seq['poses'], device=device), 
                            trans=torch.tensor(skel_seq['trans'], device=device), 
                            poses_type='skel', 
                            is_rigged=True, show_joint_angles=True, name='SKEL', z_up=False,
                            skinning_weights_color=True,
                            device=device
                            )
    
@modules_aesthetic_wrapper
def run_skel_proc(smpl_data_path, output_folder, description, threads, debug, gender, new_regressor_path=None ,force=False, device='cuda:0', freevert_mesh=None):
    # Open folder
    # If pickle or npz
    if('pkl' in pathlib.Path(smpl_data_path).suffix):
        data = pickle.load(open(smpl_data_path, 'rb'))   
    elif('npz' in pathlib.Path(smpl_data_path).suffix):
        data = np.load(smpl_data_path)
    else:
        print(f"Extension {pathlib.Path(smpl_data_path).suffix} not supported! Exiting")
        return False
    # Create skel layer
    if(not os.path.exists(os.path.join(output_folder, "skel.pkl"))):
        skel_layer, skel_seq = create_skel_layer(data=data, output_folder=output_folder, new_regressor_path=new_regressor_path, description=description, threads=threads, debug=debug, gender=gender, force=force, device=device, freevert_mesh=freevert_mesh)

        pickle.dump(skel_layer, open(os.path.join(output_folder, "skel.pkl"), 'wb'))
        pickle.dump(skel_seq, open(os.path.join(output_folder, "skel_seq.pkl"), 'wb'))
        print('Saved aligned SKEL sequence to {}'.format(output_folder))
    else:
        print(f'Loading skel Layer from {os.path.join(output_folder, "skel.pkl")}')
        skel_layer = pickle.load(open(os.path.join(output_folder, "skel.pkl"), 'rb'))
        print(f'Loading skel Sequence from {os.path.join(output_folder, "ske_seql.pkl")}')
        skel_seq = pickle.load(open(os.path.join(output_folder, "skel_seq.pkl"), 'rb'))
        
    skel_fit = run_skel_seq_fit(skel_layer=skel_layer, skel_seq=skel_seq, output_folder=output_folder, description=description, threads=threads, debug=debug, gender=gender, force=force, device=device)
    # Color meshes with bone colors
    vertex_to_part = torch.argmax(skel_layer.skel_weights_rigid, dim=1).detach().cpu().numpy()
    color = skel_color_arr_np[vertex_to_part]
    # TODO: Save mask for once ??
    
    if(debug):
        print()
    
    skel_mesh = Mesh(skel_fit.skel_vertices[-1], skel_fit.skel_faces)
    skel_mesh.set_vertex_colors(color)
    skin_mesh = Mesh(skel_fit.skin_vertices[-1], skel_fit.skin_faces)
    
    skel_mesh.write_ply(os.path.join(output_folder, f'skel_inf.ply'))
    skin_mesh.write_ply(os.path.join(output_folder, f'skin_inf.ply'))
    
    """
    faces_idx = np.ones(skel_mesh.f.shape[0])
    for idx_, bone in enumerate(skel_joints_name):
        idx = np.where(vertex_to_part==idx_)[0]
        new_verts, new_faces, bool_faces, vertex_ids = get_submesh(skel_mesh.v, skel_mesh.f, verts_retained=idx)
        faces_idx[np.where(bool_faces)] = idx_
    np.save('./data/skel_faces_to_part.npy', faces_idx) 
    """
    
    # Generate meshes from indexes
    for bone, idx in zip(['pelvis', "femur_r", "femur_l", "tibia_r", "tibia_l", "humerus_l", "humerus_r", "radius_r", "radius_l", "ulna_r", "ulna_l"], 
                      [0,1,6,2,7,15,20,17,22,16,21]):
        idx = np.where(vertex_to_part==idx)[0]
        new_verts, new_faces, bool_faces, vertex_ids = get_submesh(skel_mesh.v, skel_mesh.f, verts_retained=idx)
        submesh = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False, maintain_order=True)
        submesh.export(os.path.join(output_folder, f'{bone}.ply'))
        print(f"Saved per part mesh for {bone} in {os.path.join(output_folder, f'{bone}.ply')}")
    return True
    
