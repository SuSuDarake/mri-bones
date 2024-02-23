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

# Notation
# s2m: pointcloud to mesh, point to triangle distance
# m2s: the inverse
# p2v, point to vertex

from dataclasses import dataclass, fields, Field
from collections.abc import Mapping
from typing import Optional, Tuple
from dataclasses import dataclass, asdict
import torch
import numpy as np
import os


#=========================================================================
# All lbfgs
default_optimizer= {
                    'lr':5e-1,
                    'max_iter': 1000 if 'FASTER_OPT' not in os.environ else 10,
                    'line_search_fn': 'strong_wolfe',
                    'tolerance_change': 1e-8 if 'FASTER_OPT' not in os.environ else 1.,
                }
#==========================================================================
# Mono stage for now
# Conformant with pack dataclass
def get_fitting_stages(poses=None, betas=None, trans=None, dJ=None, per_bone_scale=None, debug=False, **kwargs):
    fitting_stages = {
        "optim_JointsDisplacement":
            [{
                'id': 0,
                'optimizer': default_optimizer,
                'num_steps': 1,
                'bones': ['Pelvis'],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                },
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, ]
            },{
                'id': 1,
                'optimizer': default_optimizer,
                'num_steps': 1,
                'bones': ['Humerus', "Radius-Ulna"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                },
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, ]
            },]
            ,
        "optim_JointsDisplacement_Poses_Betas":
            [{
                'id': 0,
                'optimizer': default_optimizer,
                'num_steps': 1, # change this (num _steps)? no do another thing
                'bones': ['Humerus', "Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                },
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas,]
            }],
    }
    return fitting_stages


#==========================================================================
# Generic data class for optim packs
# Force rechecking by not implementing it generically!
@dataclass
class param_pack(Mapping):
    dJ: torch.tensor = None
    poses: torch.tensor = None
    betas: torch.tensor = None
    trans: torch.tensor = None
    per_bone_scale: torch.tensor = None
    
    def __getitem__(self, x):
        return self.__dict__[x]

    def __iter__(self):
        return iter(self.__dict__)

    def __len__(self):
        return len(self.__dict__)
    
    def batch_size(self,):
        return self.dJ.shape[0]
    
    def detach(self,):
        cls = param_pack()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if getattr(self, field.name) is not None:
                setattr(cls, field.name, getattr(self, field.name).detach().cpu().numpy())
        return cls
    
    def to_param(self, device='cuda', dtype=torch.float32):
        to_params = lambda x: x.float().to(device).to(dtype).requires_grad_(True)
        cls = param_pack()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if getattr(self, field.name) is not None:
                setattr(cls, field.name, to_params(getattr(self, field.name)))
        return cls
                
    def save(self, filename):
        np.savez(filename, **asdict(self))
        
    def save_dispatch(self, filenames):
        cls = self.detach()
        assert cls.batch_size() == len(filenames)
        for bidx, fn in zip(range(cls.batch_size()), filenames):
            cls.dJ = cls.dJ[bidx] if cls.dJ is not None else None
            cls.poses = cls.poses[bidx] if cls.poses is not None else None
            cls.betas = cls.betas[bidx] if cls.betas is not None else None
            cls.trans = cls.trans[bidx] if cls.trans is not None else None
            cls.per_bone_scale = cls.per_bone_scale[bidx] if cls.per_bone_scale is not None else None
        cls.save(fn)
        
@dataclass
class results_pack(param_pack):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
    
    def save_dispatch(self, filenames):
        cls = self.detach()
        assert cls.batch_size() == len(filenames)
        for bidx, fn in zip(range(cls.batch_size()), filenames):
            cls.v2p_dist = cls.dJ[bidx] if cls.dJ is not None else None
            cls.p2v_dist = cls.poses[bidx] if cls.poses is not None else None
            cls.s2m_dist = cls.betas[bidx] if cls.betas is not None else None
            cls.m2s_dist = cls.trans[bidx] if cls.trans is not None else None
            cls.per_bone_scale = cls.per_bone_scale[bidx] if cls.per_bone_scale is not None else None
        cls.save(fn)
                


