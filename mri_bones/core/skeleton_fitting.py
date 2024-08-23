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
import torch
from pathlib import Path
from typing import List
import numpy as np
from tqdm import trange
import pandas as pd
import torch.nn.functional as F
from pytorch3d.structures import Meshes, Pointclouds
import json
from dataclasses import dataclass, asdict

from mri_bones.utils.process_geom import open_pcd_from_path_batch, merge_pointclouds_from_paths, rudim_pointcloud
from mri_bones.utils.bones import colour_bones, bone_to_bone_correspondances, skel_joints_name
from mri_bones.utils.misc import exception_handle, _job
from mri_bones.core.optim import optim_func
from mri_bones.core.fitting_stages import param_pack, get_fitting_stages

from deps.SKEL.skel.skel_model import SKEL, ModelOutput
import deps.SKEL.skel.config as skel_config

import trimesh
from psbody.mesh import Mesh
from mri_bones.utils.process_geom import get_submesh


""" 
Skeleton fitting classes, deals with outputs and optimizations
"""

# Cached as globs
GT_BONES = colour_bones.keys()

class skeletonFitting(object):
    def __init__(self, dataset_path, batch: List[_job], output_folder, description, threads, debug, watch_job, device='cpu', visualize: bool=False, dtype=torch.float32, force=False) -> None:
        self._dataset_path =  dataset_path
        self._batch =  batch
        self._output_folder =  output_folder
        self._description = description
        self._threads = threads
        self._debug = debug
        self._device = device
        self._dtype = dtype
        self._visualize = visualize
        self._batch_size= len(batch)
        self._gt_pc_paths = {}
        self._force = force
        self._watch_job = watch_job
        self._skel_layer = SKEL(
            model_path =  skel_config.skel_folder, #f"deps/SKEL/models/skel_models_v1.1",
            gender=self._batch[0].gender, ).to(self._device)
        
        # Check paths
        assert self.check_paths()
            
        # Manage folders
        self.make_dirs()
        
        
    def check_skippable(self,):
        # Check if batch is skippable
        key = 'skel_opt'
        self._skippable = False
        batch_results_path = [os.path.exists(self.get_optim_results_out_path_list(key=key, id=i)[0]) for i in range(self._batch_size)]
        if(all(batch_results_path) and not self._force):
            self._skippable = True
    
    #@exception_handle 
    def fit_skel_bones(self, optim_type: str):
        # Prepare data
        self._optim_type = optim_type
        # Check skippable
        self.check_skippable()
        if(self._skippable):
            print("Batch skipped! Use force ..")
            return
        
        # prepare non-optimzable/init skel params/ joint distances
        skel_sequences = [np.load(os.path.join(self.get_skel_out_path(i), "skel_seq.pkl"), allow_pickle=True) for i in range(self._batch_size)]
        skel_opt = param_pack(
            poses= torch.tensor(np.concatenate([skel_sequence['poses'][0,:] for skel_sequence in skel_sequences]), device=self._device, requires_grad=False).reshape(self._batch_size, -1),
            betas= torch.tensor(np.concatenate([skel_sequence['betas'][0,:] for skel_sequence in skel_sequences]), device=self._device, requires_grad=False).reshape(self._batch_size, -1),
            trans= torch.tensor(np.concatenate([skel_sequence['trans'][0,:] for skel_sequence in skel_sequences]), device=self._device, requires_grad=False).reshape(self._batch_size, -1),
            dJ= torch.tensor(np.zeros((self._batch_size, 24, 3)), device=self._device, requires_grad=False, dtype=self._dtype).reshape(self._batch_size, 24, 3),
            
        )
        skel_opt_0 = skel_opt.detach_ownership_cuda()
        
        # Prepare batch GT
        gt_bones_batch_list = {bone : self.get_gt_bone_batch(bone) for bone in GT_BONES}

        # assert optimization is supported
        all_stages = get_fitting_stages(debug=self._debug)
        permissible_types = all_stages.keys()
        assert optim_type in permissible_types, f' {optim_type} Optimization is not supported, choose between {permissible_types}'

        # Set optim params        
        # TODO: I'm still not sure it's 100% safe to grad everything and that's it (controll it entirely from  fitting stages), we are grad zeroeing so it is safe for all the optims 'envisagés' for now
        skel_opt = skel_opt.to_param()
        
        # Get stages and launch optim
        self._stages = get_fitting_stages(**skel_opt, debug=self._debug)[optim_type]
        number_of_stages = len(self._stages)
        for idx in range(number_of_stages):
            print()
            print(f"Current stage {idx}, optimzing for bones: {get_fitting_stages(**skel_opt, debug=self._debug)[optim_type][idx]['bones']} ")
            # Save config to origin path
            final_results_list = optim_func(stages = get_fitting_stages(**skel_opt, debug=self._debug)[optim_type][idx],
                                            skel_opt=skel_opt, 
                                            skel_layer=self._skel_layer,
                                            gt_bones_batch_dict=gt_bones_batch_list,
                                            watch_job=self._watch_job,
                                            visualize=self._visualize,
                                            device=self._device,
                                            debug=self._debug,)
            # Update params for init
            skel_opt = final_results_list[-1]['skel_opt']
            
            
            
            
            #=====================================================================
            # DEBUG
            #from mri_bones.core.meshviewer import MeshViewer
            #import warnings
            #mv = MeshViewer()
            #with torch.no_grad():
            #    with warnings.catch_warnings():
            #        warnings.simplefilter("ignore")
            #        output = self._skel_layer.forward(poses=skel_opt.poses, 
            #                                    betas=skel_opt.betas, 
            #                                    trans=skel_opt.trans, 
            #                                    dJ=skel_opt.dJ,
            #                                    poses_type='skel', 
            #                                    skelmesh=True)
            #MeshViewer.render_live_viewer(mv, output=output, skel_layer=self._skel_layer, watch_job=self._watch_job, gt_bones_batch_dict=gt_bones_batch_list)        
            #mv.close_viewer()
            #=====================================================================

            
            
            
            
            
        # Save output parameters to respective files
        self.save_results(final_results_dict=final_results_list[-1], id=0)

        # @varora save skel_mri
        output = self._skel_layer.forward(poses=skel_opt.poses,
                                          betas=skel_opt.betas,
                                          trans=skel_opt.trans,
                                          dJ=skel_opt.dJ,
                                          poses_type='skel',
                                          skelmesh=True)

        output_folder = self.get_optim_results_out_dir_list()[0]
        os.makedirs(output_folder, exist_ok=True)

        skel_mesh = Mesh(output['skel_verts'][0].detach().cpu().numpy(), self._skel_layer.skel_f.detach().cpu().numpy())
        skel_mesh.write_ply(os.path.join(output_folder, f'skel_mri.ply'))

        skin_mesh = Mesh(output['skin_verts'][0].detach().cpu().numpy(), self._skel_layer.skin_f.detach().cpu().numpy())
        skin_mesh.write_ply(os.path.join(output_folder, f'skin_mri.ply'))
        
        #================================================================================================
        # Show final results in one skel
        # Forward skel with joints locations
        if(self._visualize):
            import warnings
            from mri_bones.core.meshviewer import MeshViewer
            from mri_bones.utils.bones import SKEL_COLOR

            with torch.no_grad():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    output = self._skel_layer.forward(poses=skel_opt.poses, 
                                                betas=skel_opt.betas, 
                                                trans=skel_opt.trans, 
                                                dJ=skel_opt.dJ,
                                                poses_type='skel', 
                                                skelmesh=True)
                    output_0 = self._skel_layer.forward(poses=skel_opt_0.poses, 
                                                betas=skel_opt_0.betas, 
                                                trans=skel_opt_0.trans, 
                                                dJ=skel_opt_0.dJ,
                                                poses_type='skel', 
                                                skelmesh=True)
            # Loop over parameters
            for (key, value), (_, value_0) in zip(asdict(skel_opt).items(), asdict(skel_opt_0).items()):
                if(value is not None):
                    print(f" {key}_diff: {(value - value_0).detach().cpu().numpy()}")
                
            mv = MeshViewer()
            MeshViewer.render_live_viewer(mv, output=output, skel_layer=self._skel_layer, watch_job=self._watch_job, gt_bones_batch_dict=gt_bones_batch_list, output_0=output_0)        
            print("Showing final result")
            mv.close_viewer()
        
    def eval_optim(self,):
        # Read results
        key = 'skel_opt'
        batch_results_path = [self.get_optim_results_out_path_list(key=key, id=i)[0] for i in range(self._batch_size)]        
        for file in batch_results_path:
            skel_opt_result = dict(np.load(file, allow_pickle=True))
            # prepare non-optimzable/init skel params/ joint distances
            skel_sequences = [np.load(os.path.join(self.get_skel_out_path(i), "skel_seq.pkl"), allow_pickle=True) for i in range(self._batch_size)]
            skel_opt = param_pack(
                poses= torch.tensor(np.concatenate([skel_sequence['poses'][0,:] for skel_sequence in skel_sequences]), device=self._device, requires_grad=False).reshape(self._batch_size, -1),
                betas= torch.tensor(np.concatenate([skel_sequence['betas'][0,:] for skel_sequence in skel_sequences]), device=self._device, requires_grad=False).reshape(self._batch_size, -1),
                trans= torch.tensor(np.concatenate([skel_sequence['trans'][0,:] for skel_sequence in skel_sequences]), device=self._device, requires_grad=False).reshape(self._batch_size, -1),
                dJ= torch.tensor(np.zeros((self._batch_size, 24, 3)), device=self._device, requires_grad=False, dtype=self._dtype).reshape(self._batch_size, 24, 3),
                
            )
            # both param packs
            skel_opt_0 = skel_opt.detach_ownership_cuda()
            skel_opt = param_pack(**skel_opt_result).to_torch(device=self._device, dtype=self._dtype)
            # Prepare batch GT
            gt_bones_batch_list = {bone : self.get_gt_bone_batch(bone) for bone in GT_BONES}
            
            #================================================================================================
            # Show final results in one skel
            # Forward skel with joints locations
            import warnings
            from mri_bones.core.meshviewer import MeshViewer
            from mri_bones.utils.bones import SKEL_COLOR

            with torch.no_grad():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    output = self._skel_layer.forward(poses=skel_opt.poses, 
                                                betas=skel_opt.betas, 
                                                trans=skel_opt.trans, 
                                                dJ=skel_opt.dJ,
                                                poses_type='skel', 
                                                skelmesh=True)
                    output_0 = self._skel_layer.forward(poses=skel_opt_0.poses, 
                                                betas=skel_opt_0.betas, 
                                                trans=skel_opt_0.trans, 
                                                dJ=skel_opt_0.dJ,
                                                poses_type='skel', 
                                                skelmesh=True)
            # Loop over parameters
            diff_dict = {}
            for (key, value), (_, value_0) in zip(asdict(skel_opt).items(), asdict(skel_opt_0).items()):
                if(value is not None):
                    print(f" {key}_diff: {(value - value_0).detach().cpu().numpy()}")
                    diff_dict[key] = (value - value_0).detach().cpu().numpy()
                  
            if('DEBUG' in os.environ):  
                mv = MeshViewer()
                MeshViewer.render_live_viewer(mv, output=output, skel_layer=self._skel_layer, watch_job=self._watch_job, gt_bones_batch_dict=gt_bones_batch_list, output_0=output_0)        
                print("Showing final result")
                mv.close_viewer()
            
            #=======================================================
            # Save dict and meshes
            for i in range(self._batch_size):
                file_name = os.path.join(self.get_optim_results_out_dir(batch_idx=i), 'diff_skel_0_skel_opt.npz')
                np.savez(file_name, **diff_dict)   
                print(f"file saved at {file_name}")
                file_name = os.path.join(self.get_optim_results_out_dir(batch_idx=i), 'diff_skel_0_skel_opt.json')
                with open(file_name, 'w') as fp:
                    # Ksonize the dict
                    diff_dict_json = dict(zip(diff_dict.keys(), [v.tolist() for v in diff_dict.values()]))
                    json.dump(diff_dict_json, fp, indent=4)
                print(f"JSON file saved at {file_name}")
                
                # Generate meshes
                
                output_folder = self.get_optim_results_meshes_out_dir(batch_idx=i)
                os.makedirs(output_folder, exist_ok=True)

                skel_mesh = Mesh(output['skel_verts'][0].cpu().numpy(), self._skel_layer.skel_f.cpu().numpy())
                skel_mesh.write_ply(os.path.join(output_folder, f'skel_fit.ply'))

                skin_mesh = Mesh(output['skin_verts'][0].cpu().numpy(), self._skel_layer.skin_f.cpu().numpy())
                skin_mesh.write_ply(os.path.join(output_folder, f'skin_fit.ply'))

                vertex_to_part = torch.argmax(self._skel_layer.skel_weights_rigid, dim=1).detach().cpu().numpy()
                for bone, idx in zip(['pelvis', "femur_r", "femur_l", "tibia_r", "tibia_l", "humerus_l", "humerus_r", "radius_r", "radius_l", "ulna_r", "ulna_l"], 
                        [0,1,6,2,7,15,20,17,22,16,21]):
                    idx = np.where(vertex_to_part==idx)[0]
                    new_verts, new_faces, bool_faces, vertex_ids = get_submesh(skel_mesh.v, skel_mesh.f, verts_retained=idx)
                    submesh = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=False, maintain_order=True)
                    submesh.export(os.path.join(output_folder, f'{bone}.ply'))
                    print(f"Saved per part mesh for {bone} in {os.path.join(output_folder, f'{bone}.ply')}")
        
        
            print()
        
        
    def save_results(self, final_results_dict,id):
        # Create directories
        for folder in self.get_optim_results_out_dir_list():
            os.makedirs(folder, exist_ok=True)
        # Final results is 3 params pack
        # first and finla results and skel opt params
        for key in final_results_dict:    
            paths_list = self.get_optim_results_out_path_list(key=key, id=id)         
            final_results_dict[key].save_dispatch(paths_list)
        
        # Save config
        for i in range(self._batch_size):
            new_d = {k: self._stages[i][k] for k in set(list(self._stages[i].keys())) if k != "opt"}
            with open(os.path.join(self.get_optim_results_out_dir(batch_idx=i), 'config.json'), 'w') as file:
                file.write(json.dumps(new_d))
        # Save skel mesh ?
        
    def check_paths(self,):
        return all([os.path.exists(os.path.join(self._dataset_path, job.set, job.gender, job.sequence_id)) for job in self._batch])
    
    def make_dirs(self,):
        for i,job in enumerate(self._batch):
            os.makedirs(self._output_folder, exist_ok=True)
            os.makedirs(os.path.join(self._output_folder, job.gender, f"{job.sequence_id}"), exist_ok=True)
            os.makedirs(self.get_osso_out_path(i), exist_ok=True)
            os.makedirs(self.get_skel_out_path(i), exist_ok=True)
            os.makedirs(self.get_results_out_path(i), exist_ok=True)       
            
    #=========================================================================================
    # Load batch data
    def get_gt_bone_batch(self, bone: str):
        # Get all participants sids
        rudim_pcds_list = open_pcd_from_path_batch([self.get_bone_path(bone, i) for i in range(self._batch_size)])
        # Merge into pcd from torch
        return rudim_pointcloud(points=[pcd.points for pcd in rudim_pcds_list])
    
    # A batch of the full skeletons combined
    def get_gt_full_skeleton_batch(self, bone: str):
        # Get all participants sids
        full_pcd_list = [merge_pointclouds_from_paths([self.get_bone_path(bone, i) for bone in GT_BONES]) for i in range(self._batch_size)]                    
        # Create batch mesh object
        return rudim_pointcloud(points=[pcd.points for pcd in full_pcd_list])
    
    #===========================================================================================
    @staticmethod
    def generate_face_bone_mask_skel(cls, bone):
        # Get bones in skel
        skel_bones_idx = [ skel_joints_name.index(elem)  for elem in bone_to_bone_correspondances[bone]]
        
        return 
    
    #=========================================================================================
    # properties for batch interfacing
    def get_osso_out_path(self, batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", "osso")
    
    def get_skel_out_path(self, batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", "skel")
    
    def get_results_out_path(self, batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", "results")
    
    def get_optim_results_out_path_list(self, key, id=0)-> str:
        return [os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", f"results_{self._optim_type}", f"{key}_{id}.npz") for batch_idx in range(self._batch_size)]
    
    def get_optim_results_out_dir_list(self,)-> str:
        return [os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", f"results_{self._optim_type}") for batch_idx in range(self._batch_size)]
    
    def get_optim_results_out_dir(self,batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", f"results_{self._optim_type}")
    
    def get_optim_results_meshes_out_dir(self,batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", f"results_{self._optim_type}", "meshes") 
    
    
    def get_log_path(self,)-> str:
        return os.path.join(self._output_folder, 'log.txt')
    
    def get_metric_file_path(self, type, batch_idx, ext)-> str:
        return os.path.join(self._results_out_path, f"metrics_{type}_{self._batch[batch_idx].gender}_{self._batch[batch_idx].sequence_id}.{ext}")
    
    # Getting bones paths
    def get_bone_path(self, bone: int, batch_idx: str):
        return os.path.join(self._dataset_path, self._batch[batch_idx].set, self._batch[batch_idx].gender, self._batch[batch_idx].sequence_id, "per_part_pc", f"{bone}_pc.ply") #_CONTOUR_pc_corrected
    
    
