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

from deps.SKEL.skel.skel_model import SKEL
from mri_bones.utils.process_geom import get_submesh
from mri_bones.utils.bones import skel_color_arr_np, skel_joints_name
import deps.SKEL.skel.config as skel_config

from psbody.mesh import Mesh
import numpy as np
import torch

"""
Pre Compute lookup tables for the bone/pet to vertex/face in SKEL. These files are prvided but the scripts to compute them are made available. 
"""

for gender in ['male', 'female']:
    skel_layer = SKEL(model_path = skel_config.skel_folder, gender=gender, )
    #skel_layer = SKEL(model_path = f"deps/SKEL/models/skel_models_v1.1", gender=gender, )
    skel_mesh = Mesh(skel_layer.skel_template_v.cpu().numpy(), skel_layer.skel_f.cpu().numpy())
    faces_idx = np.ones(skel_layer.skel_f.shape[0])
    vertex_to_part = torch.argmax(skel_layer.skel_weights_rigid, dim=1).detach().cpu().numpy()
    for idx_, bone in enumerate(skel_joints_name):
            idx = np.where(vertex_to_part==idx_)[0]
            new_verts, new_faces, bool_faces, vertex_ids = get_submesh(skel_mesh.v, skel_mesh.f, verts_retained=idx)
            faces_idx[np.where(bool_faces)] = idx_
    np.save(f'./data/skel_verts_to_part_{gender}.npy', vertex_to_part) 
    np.save(f'./data/skel_faces_to_part_{gender}.npy', faces_idx) 
    
