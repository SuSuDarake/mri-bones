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
import logging
logging.basicConfig(level = logging.INFO)
from pathlib import Path
import numpy as np
import open3d as o3d

from mri_bones.utils.misc import modules_aesthetic_wrapper


# OSSO deps
from osso.utils.inference import infer_skeleton
from osso.utils.pose_skeleton import pose_skeleton
from osso.utils.star_registration import register_star

"""
OSSO wrapper, launches model baseline
"""

# TODO: Run osso as multithredaded script ?
# Does chumpy use multi proc ?
@modules_aesthetic_wrapper
def run_osso_proc(smpl_mesh_path, output_folder, description, threads, debug, gender, force=False, freevert_path=None):
    file_name = Path(smpl_mesh_path).stem

    star_mesh_path = f'{output_folder}/tmp/{file_name}_star_posed.ply'
    star_pkl_path = f'{output_folder}/tmp/{file_name}_star_posed.pkl'

    skel_mesh_lying_path = f'{output_folder}/tmp/{file_name}_skel_lying.ply'
    skel_pkl_lying_path = f'{output_folder}/tmp/{file_name}_skel_lying.pkl'
    star_mesh_lying_path = f'{output_folder}/tmp/{file_name}_star_lying.ply'

    skel_mesh_posed = f'{output_folder}/{file_name}_skel_posed.ply'

    # Lifted from OSSO
    skin_mesh_path = smpl_mesh_path
    force_recompute = force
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
        if('FREE_V' in  os.environ):
            infer_skeleton(star_pkl_path, skel_mesh_lying_path, skel_pkl_lying_path, star_mesh_lying_path, gender, display=display, verbose=verbose, per_parts=True, freevert_path=freevert_path)
        else:
            infer_skeleton(star_pkl_path, skel_mesh_lying_path, skel_pkl_lying_path, star_mesh_lying_path, gender, display=display, verbose=verbose, per_parts=True)

        logging.info(f'Inferred skeleton mesh saved as {skel_mesh_lying_path}.')
    else:
        logging.info(f'Inferred lying down skeleton already exists in {skel_mesh_lying_path}. Force (-F) too recompute')  
    
    #Pose the skeleton to the target pose
    if not os.path.exists(skel_mesh_posed) or force_recompute:
        logging.info(f'Posing the inferred skeleton to match the target pose {star_mesh_path} ...') 
        for path in [skel_pkl_lying_path, star_mesh_lying_path, star_mesh_path] :
            assert os.path.exists(path), f'Missing file {path}'

        pose_skeleton(skel_pkl_lying_path, star_mesh_lying_path, smpl_mesh_path, skel_mesh_posed, use_fast=True, display=display, verbose=verbose, per_parts=True)            
        #pose_skeleton(skel_pkl_lying_path, star_mesh_lying_path, star_mesh_path, skel_mesh_posed, use_fast=True, display=display, verbose=verbose, per_parts=True)
        logging.info(f'Posed skeleton saved as {skel_mesh_posed}.')
    else:
        logging.info(f'Posed skeleton already exists in {skel_mesh_posed}. Force (-F) too recompute') 
    
    return True
