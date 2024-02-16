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

import os
import torch
from pathlib import Path
from typing import List
import numpy as np
from tqdm import trange
import pandas as pd
import torch.nn.functional as F
from pytorch3d.structures import Meshes, Pointclouds
from mri_bones.utils.process_geom import open_pcd_from_path_batch, merge_pointclouds_from_paths
from mri_bones.utils.bones import colour_bones, bone_to_bone_correspondances
import mri_bones.osso_wrapper  as osso
import mri_bones.skel_wrapper as skel 
from mri_bones.utils.misc import exception_handle, _job

GT_BONES = colour_bones.keys()


class skeletonFitting(object):
    def __init__(self, dataset_path, batch: List[_job], output_folder, description, threads, debug, device='cpu', visualize: bool=False) -> None:
        self._dataset_path =  dataset_path
        self._batch =  batch
        self._output_folder =  output_folder
        self._description = description
        self._threads = threads
        self._debug = debug
        self._device = device
        self._batch_size= len(batch)
        self._gt_pc_paths = {}
        
        # Check paths
        assert self.check_paths()
            
        # Manage folders
        self.make_dirs()
        
    @staticmethod
    def optim(skel_parameters, gt_pcds, optim_config):
        return
    
    @exception_handle 
    def fit_skel_bones(self,):
        to_params = lambda x: torch.from_numpy(x).float().to(self.device).requires_grad_(True)
        # Prepare data
        # Get init skel parameters for batch (full skeleton)
        # Optimization params
        #gt_bones_batch_list = [self.get_gt_bone_batch(bone) for bone in GT_BONES]
        
        # prepare optimzable skel params/ joint distances
        skel_sequences = [np.load(os.path.join(self.get_skel_out_path(i)), "skel_seq.pkl") for i in range(self._batch_size)]
        poses_init = np.cat([skel_sequence['poses'][0,:] for skel_sequence in skel_sequences])
        betas_init = np.cat([skel_sequence['poses'][0,:] for skel_sequence in skel_sequences])
        trans_init = np.cat([skel_sequence['poses'][0,:] for skel_sequence in skel_sequences])
        
        # define optim function with closure
        return
        
    
    def check_paths(self,):
        return all([os.path.exists(os.path.join(self._dataset_path, job.gender, job.sequence_id)) for job in self._batch])
    def make_dirs(self,):
        for i,job in enumerate(self._batch):
            os.makedirs(self._output_folder, exist_ok=True)
            os.makedirs(os.path.join(self._output_folder, job.gender, f"{job.sequence_id}"), exist_ok=True)
            os.makedirs(self.get_osso_out_path(i), exist_ok=True)
            os.makedirs(self.get_skel_out_path(i), exist_ok=True)
            os.makedirs(self.get_results_out_path(i), exist_ok=True)
    
    # properties for batch interfacing
    def get_osso_out_path(self, batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", "osso")
    
    def get_skel_out_path(self, batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", "skel")
    
    def get_results_out_path(self, batch_idx)-> str:
        return os.path.join(self._output_folder, self._batch[batch_idx].gender, f"{self._batch[batch_idx].sequence_id}", "results")
    
    def get_log_path(self,)-> str:
        return os.path.join(self._output_folder, 'log.txt')
    
    def get_metric_file_path(self, type, batch_idx, ext)-> str:
        return os.path.join(self._results_out_path, f"metrics_{type}_{self._batch[batch_idx].gender}_{self._batch[batch_idx].sequence_id}.{ext}")
    
    # Getting bones paths
    def get_bone_path(self, bone: int, batch_idx: str):
        return os.path.join(self._dataset_path, self._batch[batch_idx].gender, self._batch[batch_idx].sequence_id, "pc", f"{bone}_CONTOUR_pc_corrected.ply")
    
    # A batch of some bone (batch of subjects)
    def get_gt_bone_batch(self, bone: str):
        # Get all participants sids
        rudim_pcds_list = open_pcd_from_path_batch([self.get_bone_path(bone, i) for i in range(self._batch_size)])
        # Merge into pcd from torch
        return Pointclouds(points=[pcd.points for pcd in rudim_pcds_list]).to(device=self._device)
    
    # A batch of the full skeletons combined
    def get_gt_full_skeleton_batch(self, bone: str):
        # Get all participants sids
        full_pcd_list = [merge_pointclouds_from_paths([self.get_bone_path(bone, i) for bone in GT_BONES]) for i in range(self._batch_size)]                    
        # Create batch mesh object
        return Pointclouds(points=[pcd.points for pcd in full_pcd_list]).to(device=self._device)
    
    def get_skel_bone_batch(self, bone: str):
        return