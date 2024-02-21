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

# Mono stage for now
def get_fittiing_stages(params, debug):
    fitting_stages = {
        "optim_JointsDisplacement":
            {
                'lbfgs':
                {
                    'lr':1e-1,
                    'max_iter': 1000 if not debug else 10,
                    'line_search_fn': 'strong_wolfe',
                    'tolerance_change': 1e-4 if not debug else 1.,
                },
                'num_steps': 1,
                #'gmo_p2v': 
                'weights':
                {
                    'w_s2m_full':0.0,
                    'w_m2s_full': 0.0,

                    'w_s2m_per_part': 0.0,
                    'w_m2s_per_part': 0.0,

                    'w_p2v_per_part': 5.0,
                    'w_v2p_per_part': 1.0,
                }
            }
    }
    return fitting_stages