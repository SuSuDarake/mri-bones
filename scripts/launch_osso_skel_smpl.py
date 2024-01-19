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
sys.path.append('./')
import numpy as np
import trimesh
import open3d as o3d
from mri_bones.utils.colour_bone import colour_bones
import subprocess
import shutil


# TODO: Run osso as multithredaded script ?
def run_osso_proc(smpl_mesh_path, output_folder, description, threads, debug, gender):
    command = [
        f"{sys.executable}",
        "deps/OSSO/main.py",  
        "--mesh_input", smpl_mesh_path, 
        "--gender", gender,
        "-v" 
        ]
    if(debug):
        command.append(["-D", "-v"])
    subprocess.run(command)   
    # Place results and remove tmp/
    shutil.copytree("out", "output/osso/")
    shutil.rmtree("out")

def main(dataset_path, sequence_id, output_folder, description, threads, debug, gender):
    # Manage folders
    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(os.path.join(output_folder, f"{sequence_id}"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, f"{sequence_id}", "osso"), exist_ok=True)
    os.makedirs(os.path.join(output_folder, f"{sequence_id}", "skel"), exist_ok=True)


    # Read SMPL and normal pointcloud
    data_path = os.path.join(dataset_path, sequence_id, "pc")
    smpl_path = os.path.join(dataset_path, sequence_id, "img_0_freev.ply" )
    # TODO: use as API ?
    # SMPL_mesh
    smpl_mesh = o3d.io.read_triangle_mesh(smpl_path)
    # Segmented bones pc
    pc_dict = {}
    for bp in colour_bones.keys():
        pc_path = os.path.join(data_path, bp+"_pc.ply")
        pc_dict[bp] = o3d.io.read_point_cloud(pc_path)
        
    #launch osso and skel
    # TODO: missing a few things for skel integration
    run_osso_proc(smpl_path, output_folder, description, threads, debug, gender)
    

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
    
    main(**vars(args),)  