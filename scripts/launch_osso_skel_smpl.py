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
import trimesh
import open3d as o3d
from mri_bones.utils.bones import colour_bones
import subprocess
import shutil
import pickle
import torch

from mri_bones.utils.process_geom import compare_skels


# deps
from skel.alignment.aligner import SkelFitter, load_smpl_seq
from aitviewer.renderables.skel import SKELSequence

from psbody.mesh import Mesh

from osso.utils.inference import infer_skeleton
from osso.utils.pose_skeleton import pose_skeleton
from osso.utils.star_registration import register_star

# BUG fix
import os
os.environ['PYOPENGL_PLATFORM'] = 'egl'

def skel_wrapper(func):
    # Change directories for skell funcs
    def wrap(*args, **kwargs):
        #Change working dir for skel
        proj_cwd = os.getcwd()
        os.chdir(os.path.join(proj_cwd, 'deps', 'SKEL'))
        func(**args, **kwargs)
        # Change back
        os.chdir(proj_cwd)
    return wrap


# TODO: Run osso as multithredaded script ?
def run_osso_proc(smpl_mesh_path, output_folder, description, threads, debug, gender, force=False):
    # Run as process not from api call
    #command = [
    #    f"{sys.executable}",
    #    "deps/OSSO/main.py",  
    #    "--mesh_input", smpl_mesh_path, 
    #    "--gender", gender,
    #    "-v" 
    #    ]
    #if(debug):
    #    command.append(["-D", "-v"])
    #subprocess.run(command)   
    ## Place results and remove tmp/
    #shutil.copytree("out", output_folder)
    #shutil.rmtree("out")
    #print('Saved aligned OSSO sequence to {}'.format(output_folder))
    

    file_name = Path(smpl_mesh_path).stem

    star_mesh_path = f'{output_folder}/tmp/{file_name}_star_posed.ply'
    star_pkl_path = f'{output_folder}/tmp/{file_name}_star_posed.pkl'

    skel_mesh_lying_path = f'{output_folder}/tmp/{file_name}_skel_lying.ply'
    skel_pkl_lying_path = f'{output_folder}/tmp/{file_name}_skel_lying.pkl'
    star_mesh_lying_path = f'{output_folder}/tmp/{file_name}_star_lying.ply'

    skel_mesh_posed = f'{output_folder}/{file_name}_skel_posed.ply'

    # Lifted from OSSO
    skin_mesh_path = smpl_mesh_path
    force_recompute = debug
    verbose = True
    display = False
    
    # Register STAR to the input body mesh
    if not os.path.exists(star_pkl_path) or not os.path.exists(star_mesh_path):   
        logging.info(f'Registering STAR to mesh {skin_mesh_path} ...')
        register_star(skin_mesh_path, star_mesh_path, star_pkl_path, gender, display=display, verbose=verbose)
        logging.info(f'STAR registration saved as {star_pkl_path}.')  
    else:
        logging.info(f'STAR registration already exists in {star_pkl_path}. Force (-F) too recompute')  
        
    # Infer the skeleton in lying down pose
    if not os.path.exists(skel_pkl_lying_path) or force_recompute:
        logging.info(f'Inferring the skeleton for skin {star_pkl_path} ...')  
        infer_skeleton(star_pkl_path, skel_mesh_lying_path, skel_pkl_lying_path, star_mesh_lying_path, gender, display=display, verbose=verbose, per_parts=True)
        logging.info(f'Inferred skeleton mesh saved as {skel_mesh_lying_path}.')
    else:
        logging.info(f'Inferred lying down skeleton already exists in {skel_mesh_lying_path}. Force (-F) too recompute')  
    
    #Pose the skeleton to the target pose
    if not os.path.exists(skel_mesh_posed) or force_recompute:
        logging.info(f'Posing the inferred skeleton to match the target pose {star_mesh_path} ...') 
        for path in [skel_pkl_lying_path, star_mesh_lying_path, star_mesh_path] :
            assert os.path.exists(path), f'Missing file {path}'
            
        pose_skeleton(skel_pkl_lying_path, star_mesh_lying_path, star_mesh_path, skel_mesh_posed, use_fast=True, display=display, verbose=verbose, per_parts=True)
        logging.info(f'Posed skeleton saved as {skel_mesh_posed}.')
    else:
        logging.info(f'Posed skeleton already exists in {skel_mesh_posed}. Force (-F) too recompute') 

def run_skel_proc(smpl_data_path, output_folder, description, threads, debug, gender, force=False, device='cuda:0'):
    # Open folder
    data = pickle.load(open(smpl_data_path, 'rb'))   
    
    # If debug and result pickle exists
    if(not os.path.exists(os.path.join(output_folder, "skel.pkl")) or debug): 
        # Change working dir for skel
        proj_cwd = os.getcwd()
        os.chdir(os.path.join(proj_cwd, 'deps', 'SKEL'))
        batch_size = 5
        skel_fitter = SkelFitter(gender=gender, device=device)
        skel_seq = skel_fitter.fit(np.repeat(data['smpl_dict']['trans'].reshape(1,-1), batch_size, axis=0).reshape(batch_size,-1), 
                                np.repeat(data['smpl_dict']['betas'].reshape(1,-1), batch_size, axis=0).reshape(batch_size,-1)[:,:10], 
                                np.repeat(data['smpl_dict']['pose'].reshape(1,-1), batch_size, axis=0).reshape(batch_size,-1), 
                                batch_size = batch_size,
                                skel_data_init=None, 
                                force_recompute=True,
                                debug=debug,)
        # Change back
        os.chdir(proj_cwd)
        pickle.dump(skel_seq, open(os.path.join(output_folder, "skel.pkl"), 'wb'))
        print('Saved aligned SKEL sequence to {}'.format(output_folder))
        skel_layer = skel_fitter.skel
    else:
        skel_seq = pickle.load(open(os.path.join(output_folder, "skel.pkl"), 'rb'))
        # Change working dir for skel
        from skel.skel_model import SKEL
        proj_cwd = os.getcwd()
        os.chdir(os.path.join(proj_cwd, 'deps', 'SKEL'))
        skel_layer = SKEL(gender).to(device)
        # Change back
        os.chdir(proj_cwd)
    # Save mesh
    # Change working dir for skel
    proj_cwd = os.getcwd()
    os.chdir(os.path.join(proj_cwd, 'deps', 'SKEL'))
    skel_seq = SKELSequence(skel_layer=skel_layer, 
                            betas=torch.tensor(skel_seq['betas'], device=device), 
                            poses_body=torch.tensor(skel_seq['poses'], device=device), 
                            trans=torch.tensor(skel_seq['trans'], device=device), 
                            poses_type='skel', 
                            is_rigged=True, show_joint_angles=True, name='SKEL', z_up=False,
                            skinning_weights_color=False,
                            device=device
                            )
    # Change back
    os.chdir(proj_cwd)
    skel_mesh = Mesh(skel_seq.skel_vertices[-1], skel_seq.skel_faces)
    skin_mesh = Mesh(skel_seq.skin_vertices[-1], skel_seq.skin_faces)
    skel_mesh.write_ply(os.path.join(output_folder, f'skel_inf.ply'))
    skin_mesh.write_ply(os.path.join(output_folder, f'skin_inf.ply'))
    
    
    
def main(dataset_path, sequence_id, output_folder, description, threads, debug, gender):
    osso_out_path = os.path.join(output_folder, f"{sequence_id}", "osso")
    skel_out_path = os.path.join(output_folder, f"{sequence_id}", "skel")
    # Manage folders
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(os.path.join(output_folder, f"{sequence_id}"), exist_ok=True)
    os.makedirs(osso_out_path, exist_ok=True)
    os.makedirs(skel_out_path, exist_ok=True)


    # Read SMPL and normal pointcloud
    data_path = os.path.join(dataset_path, sequence_id, "pc")
    freevert_path = os.path.join(dataset_path, sequence_id, "img_0_freev.ply" )
    smpl_path = os.path.join(dataset_path, sequence_id, "mri_smpl.ply" )
    #smpl_data_path = os.path.join(dataset_path, sequence_id, "smpl", (os.listdir(os.path.join(dataset_path, sequence_id, "smpl"))[0]))
    # TODO: use as API ?
    # SMPL_mesh
    smpl_mesh = o3d.io.read_triangle_mesh(smpl_path)
    # Segmented bones pc
    pc_dict = {}
    for bp in colour_bones.keys():
        pc_path = os.path.join(data_path, bp+"_pc.ply")
        #pc_dict[bp] = o3d.io.read_point_cloud(pc_path)
        
    #launch osso and skel
    # TODO: missing a few things for skel integration
    if(not os.path.exists(osso_out_path) or True):
        run_osso_proc(smpl_path, os.path.join(output_folder, f"{sequence_id}", "osso_smpl"), description, threads, debug, gender)
        run_osso_proc(freevert_path, os.path.join(output_folder, f"{sequence_id}", "osso_freev"), description, threads, debug, gender)
    return
    
    if(not os.path.exists(skel_out_path)):
        run_skel_proc(smpl_data_path, skel_out_path, description, threads, debug, gender)
    # Create results struct
    return
    for bone_segment in colour_bones.keys():
        #gt_pc_path = os.path.join(data_path, bp+"_pc.ply")
        for bone in colour_bones.keys():
            compare_skels(dataset_path, output_folder, sequence_id, "osso", bone)
            print()
      
    

    return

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
    
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male'], )
    
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
     
    parser.add_argument("--debug", action="store_true", required=False)
    args = parser.parse_args()
    if(args.sequence_id == "all"):
        # Parse entire datase
        list_of_sids = sorted(os.listdir(args.dataset_path))
        for sid in list_of_sids:
            main(**vars(args),sequence_id=sid)    
    else:
        main(**vars(args),)  