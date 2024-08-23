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

"""
Ftting stages class
Includes default optimizer weights, configuration and stages for the different opt schemes
As well as, the generic data classes for seamless interfacing
"""


#=========================================================================
# All lbfgs
default_optimizer= {
                    'lr': 0.5,
                    'max_iter': 100 if 'FASTER_OPT' not in os.environ else 10,
                    'line_search_fn': 'strong_wolfe',
                    'tolerance_change': 1e-6 if 'FASTER_OPT' not in os.environ else 1.,
                }

default_weights = {
                'w_s2m_full':0.0,
                'w_m2s_full': 0.0,

                'w_s2m_per_part': 0.0,
                'w_m2s_per_part': 0.0,

                'w_p2v_per_part': 5.0,
                'w_v2p_per_part': 0.0,
                
                'w_skin': 1.0,
                'w_dJ': 1e4,

            }
#==========================================================================
# Conformant with pack dataclass, gives back fitting stage config and passes variables
def get_fitting_stages(poses=None, betas=None, trans=None, dJ=None, per_bone_scale=None, debug=False, **kwargs):
    fitting_stages = {
        "optim_JointsDisplacement_hierarchical":
            [
            {
            'id': 0,
            'optimizer': default_optimizer,
            'num_steps': 5, # change this (num _steps)? no do another thing
            'bones': ['Humerus', "Radius-Ulna"], #"Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"
            'weights':
            {
                'w_s2m_full':0.0,
                'w_m2s_full': 0.0,

                'w_s2m_per_part': 0.0,
                'w_m2s_per_part': 0.0,

                'w_p2v_per_part': 5.0,
                'w_v2p_per_part': 0.0,
            },
            'freeze_rest': True,
            'rho_s2m': 0.01,
            'rho_m2s': 0.01,
            'rho_p2p': 0.01,
            'opt': [dJ,]
            },
            {
                'id': 1,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ['Pelvis'],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    'w_dJ': 1.,
                },
                'freeze_rest': True,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, ]
            },
            {
                'id': 2,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ["Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    'w_dJ': 0.,
                },
                'freeze_rest': True,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, ]
            },
            {
            'id': 3,
            'optimizer': default_optimizer,
            'num_steps': 5, # change this (num _steps)? no do another thing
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
            'freeze_rest': True,
            'rho_s2m': 0.01,
            'rho_m2s': 0.01,
            'rho_p2p': 0.01,
            'opt': [dJ,]
            }
            ]
            ,
        "optim_JointsDisplacement_Poses_Betas_hierarchical":
            [
            {
            'id': 0,
            'optimizer': default_optimizer,
            'num_steps': 5, # change this (num _steps)? no do another thing
            'bones': ['Pelvis'],
            'weights':
            {
                'w_s2m_full':0.0,
                'w_m2s_full': 0.0,

                'w_s2m_per_part': 0.0,
                'w_m2s_per_part': 0.0,

                'w_p2v_per_part': 5.0,
                'w_v2p_per_part': 0.0,
                
                'w_scapula_rot': 1.,
                'w_dJ': 1e4,
            },
            'freeze_rest': False,
            'rho_s2m': 0.01,
            'rho_m2s': 0.01,
            'rho_p2p': 0.01,
            'opt': [dJ, poses, betas,]
            },
            {
                'id': 1,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ['Humerus', "Radius-Ulna"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                                        
                    'w_scapula_rot': 10.,
                    'w_scapula_J': 1.,
                    'w_dJ': 1e4,
                },
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas, ]
            },
            {
                'id': 2,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ["Tibia-Fibula", "Femur", 'Humerus', "Radius-Ulna", 'Pelvis'],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    'w_scapula_rot': 10.,
                    'w_scapula_J': 1.,
                    'w_dJ': 1e4,
                },
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas, ]
            },
            ]
        ,
        "optim_JointsDisplacement_Poses_Betas_hierarchical_with_skin_surface_regularization":
            [
            {
            'id': 0,
            'optimizer': default_optimizer,
            'num_steps': 5, # change this (num _steps)? no do another thing
            'bones': ['Pelvis'],
            'weights':
            {
                'w_s2m_full':0.0,
                'w_m2s_full': 0.0,

                'w_s2m_per_part': 0.0,
                'w_m2s_per_part': 0.0,

                'w_p2v_per_part': 5.0,
                'w_v2p_per_part': 0.0,
                
                'w_skin_free': 1.0,
                'w_dJ': 1e4,
            },
            'freeze_rest': True,
            'rho_s2m': 0.01,
            'rho_m2s': 0.01,
            'rho_p2p': 0.01,
            'opt': [dJ, poses, betas,]
            },
            {
                'id': 1,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ['Humerus', "Radius-Ulna"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    'w_skin_free': 1.0,
                    'w_dJ': 1e4,
                },
                'freeze_rest': True,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas, ]
            },
            {
                'id': 2,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ["Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                                        
                    'w_skin_free': 1.0,
                    'w_dJ': 1e4,
                },
                'freeze_rest': True,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas, ]
            },
            ],
        "optim_JointsDisplacement_Poses_Betas":
            [{
                'id': 0,
                'optimizer': default_optimizer,
                'num_steps': 5 if 'FASTER_OPT' not in os.environ else 1, # change this (num _steps)? no do another thing
                'bones': ['Humerus', "Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    #'w_betas': 1.,
                    'w_dJ': 1e4,
                    #'w_betas_prev': 1.,
                },
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas,]
            }],
        "optim_JointsDisplacement_Poses_Betas_with_skin_regularization":
            [{
                'id': 0,
                'optimizer': default_optimizer,
                'num_steps': 4 if 'FASTER_OPT' not in os.environ else 1, # change this (num _steps)? no do another thing
                'bones': ['Humerus', "Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    #'w_betas': 1.,
                    #'w_dJ': 1e4,
                    #'w_betas_prev': 1.,
                    'w_skin': 1.0,
                },
                'freeze_rest': True,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas,]
            }],
        "optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization":
            [{
                'id': 0,
                'optimizer': default_optimizer,
                'num_steps': 5 if 'FASTER_OPT' not in os.environ else 1, # change this (num _steps)? no do another thing
                'bones': ['Humerus', "Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    #'w_betas': 1.,
                    'w_dJ': 1e4,
                    #'w_betas_prev': 1.,
                    'w_skin_free': 1.0,
                },
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas,]
            }],
        "optim_two_stage":
            [{
                'id': 0,
                'optimizer': default_optimizer,
                'num_steps': 5 if 'FASTER_OPT' not in os.environ else 1, # change this (num _steps)? no do another thing
                'bones': ['Humerus', "Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    #'w_betas': 1.,
                    'w_dJ': 1e4,
                    'w_scapula_rot': 1.,
                    #'w_betas_prev': 1.,
                    #'w_skin_free': 1.0,
                },
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses,betas]
            },
             {
                'id': 1,
                'optimizer': default_optimizer,
                'num_steps': 5 if 'FASTER_OPT' not in os.environ else 1, # change this (num _steps)? no do another thing
                'bones': ['Humerus', "Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"],
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 0.0,
                    
                    #'w_betas': 1.,
                    #'w_dJ': 1e4,
                    #'w_betas_prev': 1.,
                    'w_J_prev': 1.,
                    'w_skin_free': 1.0,
                },
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [betas]
            }],
        "optim_JointsDisplacement_Poses_Betas_with_skin_regularization_hierarchical":
            [
            {
            'id': 0,
            'optimizer': default_optimizer,
            'num_steps': 5, # change this (num _steps)? no do another thing
            'bones': ['Pelvis'],
            'weights': default_weights,
            'freeze_rest': False,
            'rho_s2m': 0.01,
            'rho_m2s': 0.01,
            'rho_p2p': 0.01,
            'opt': [dJ, poses, betas,]
            },
            {
                'id': 1,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ['Humerus', "Radius-Ulna"],
                'weights': default_weights,
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas, ]
            },
            {
                'id': 2,
                'optimizer': default_optimizer,
                'num_steps': 5,
                'bones': ["Tibia-Fibula", "Femur"],
                'weights': default_weights,
                'freeze_rest': False,
                'rho_s2m': 0.01,
                'rho_m2s': 0.01,
                'rho_p2p': 0.01,
                'opt': [dJ, poses, betas, ]
            },
            {
            'id': 3,
            'optimizer': default_optimizer,
            'num_steps': 10, # change this (num _steps)? no do another thing
            'bones': ['Pelvis', 'Humerus', "Radius-Ulna", "Tibia-Fibula", "Femur"],
            'weights': default_weights,
            #'freeze_rest': False,
            'rho_s2m': 0.01,
            'rho_m2s': 0.01,
            'rho_p2p': 0.01,
            'opt': [dJ, poses, betas,]
            },
            ],
        "optim_JointsDisplacement":
        [{
            'id': 0,
            'optimizer': default_optimizer,
            'num_steps': 5, # change this (num _steps)? no do another thing
            'bones': ['Humerus', "Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"], #"Radius-Ulna", "Pelvis", "Tibia-Fibula", "Femur"
            'weights':
            {
                'w_s2m_full':0.0,
                'w_m2s_full': 0.0,

                'w_s2m_per_part': 0.0,
                'w_m2s_per_part': 0.0,

                'w_p2v_per_part': 5.0,
                'w_v2p_per_part': 0.0,
                
                'w_dJ': 1e4,
            },
            'freeze_rest': False,
            'rho_s2m': 0.01,
            'rho_m2s': 0.01,
            'rho_p2p': 0.01,
            'opt': [dJ,]
        }],
    }
    return fitting_stages


#==========================================================================
# Generic data class for optim packs
# Force rechecking by not implementing it generically!
@dataclass 
class generic_pack(Mapping):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
        
    def __getitem__(self, x):
        return self.__dict__[x]

    def __iter__(self):
        return iter(self.__dict__)

    def __len__(self):
        return len(self.__dict__)
    
    def detach(self,):
        cls = type(self)()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if getattr(self, field.name) is not None:
                setattr(cls, field.name, getattr(self, field.name).detach().cpu().numpy())
        return cls
    
    def detach_cuda(self,):
        cls = type(self)()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if getattr(self, field.name) is not None:
                setattr(cls, field.name, getattr(self, field.name).detach())
        return cls
    
    # https://pytorch.org/blog/how-computational-graphs-are-executed-in-pytorch/
    def detach_ownership_cuda(self,):
        cls = type(self)()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if getattr(self, field.name) is not None:
                setattr(cls, field.name, getattr(self, field.name).detach().clone())
        return cls
    
    def to_torch(self,device='cpu', dtype=torch.float32):
        cls = type(self)()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if getattr(self, field.name) is not None and getattr(self, field.name).dtype.name is not 'object':
                setattr(cls, field.name, torch.tensor(getattr(self, field.name), device=device, dtype=dtype))
        return cls
    
    
    def save(self, filename):
        np.savez(filename, **asdict(self))
        
    def save_as_pkl(self, filename):
        import pickle
        with open(filename, 'wb') as handle:
            pickle.dump(handle, **asdict(self), protocol=pickle.HIGHEST_PROTOCOL)
            
    def save_dispatch(self, filenames):
        cls = self.detach()
        assert cls.batch_size() == len(filenames)
        for bidx, fn in zip(range(cls.batch_size()), filenames):
            cls_ = param_pack()
            cls_fields: Tuple[Field, ...] = fields(cls.__class__)
            for field in cls_fields:
                if getattr(self, field.name) is not None:
                    setattr(cls_, field.name, getattr(cls, field.name)[bidx])
            cls.save(fn)

# Generic param class 
@dataclass
class param_pack(generic_pack):
    dJ: torch.tensor = None
    poses: torch.tensor = None
    betas: torch.tensor = None
    trans: torch.tensor = None
    per_bone_scale: torch.tensor = None
        
    def batch_size(self,):
        return self.dJ.shape[0]
    
    def to_param(self, device='cuda', dtype=torch.float32):
        to_params = lambda x: x.float().to(device).to(dtype).requires_grad_(True)
        cls = param_pack()
        cls_fields: Tuple[Field, ...] = fields(self.__class__)
        for field in cls_fields:
            # This check is to avoid fields annotated with other types than torch.tensor
            if getattr(self, field.name) is not None:
                setattr(cls, field.name, to_params(getattr(self, field.name)))
        return cls
        
# Generic results class 
@dataclass
class results_pack(generic_pack):
    v2p_dist: torch.tensor = None
    p2v_dist: torch.tensor = None
    s2m_dist: torch.tensor = None
    m2s_dist: torch.tensor = None

    def batch_size(self,):
        return self.v2p_dist.shape[0]
                


