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
import numpy as np
from datetime import datetime
import torch

sys.path.append('./')
from mri_bones.core.skeleton_fitting import skeletonFitting
from mri_bones.utils.misc import chunks, _job, exception_handle_factory


def main(dataset_path, output_folder, optim_config, description, threads, debug, device='cpu'):
    # TODO: for now the skeleton inference and metric computation (distance and BBx) is sequential
    
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = []
    
    # Parse entire datase
    for gender in ['female', 'male']:
        list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, gender)))
        full_list.extend([ _job(sequence_id=sequence_id, gender=gender) for sequence_id in list_of_sids])
    process_batch = list(chunks(full_list, 1)) 
    # If start_from is added crop the list
    list_of_all_ids = [item.sequence_id for item in full_list]
        
    #-------------------------------------------------------------------------------------------
    # The last skeInf object is used only through static methods
    print("#########")
    print(f"Processing {len(full_list)} registrations from config {optim_config}")
    print("#########")
    
    log_path = "./log_registration_history.txt"
    log = open(log_path, "a")
    log.write(datetime.now().strftime('SkeletonReg_%H_%M_%d_%m_%Y.log\n'))
    log.flush()
    # Batch optimization
    per_sub_dict = {}
    
    for batch in process_batch:
        print()
        print(f"Running batch {batch}")
        print()
        try:
            # Run wrapper for batch packagig
            skel_fit = skeletonFitting(dataset_path, batch, output_folder, description, threads, debug, 0, device, visualize=False, force=False)
            skel_fit._optim_type = optim_config
            opt_result = np.load(skel_fit.get_optim_results_out_path_list(key='skel_opt', id=0)[0], allow_pickle=True)
            skel_input = np.load(os.path.join(skel_fit.get_skel_out_path(0), "skel_seq.pkl"), allow_pickle=True)
            to_torch = lambda x: torch.from_numpy(x).float().to('cuda')

            output = skel_fit._skel_layer.forward(poses=to_torch(opt_result['poses']), 
                                                  betas=to_torch(opt_result['betas']), 
                                                  trans=to_torch(opt_result['trans']), 
                                                  dJ=to_torch(opt_result['dJ']),
                                                  poses_type='skel', 
                                                  skelmesh=True)
            per_sub_dict[batch[0].sequence_id] = {
                'theta': opt_result['poses'],
                'beta': opt_result['betas'],
                'trans': opt_result['trans'],
                'dJ': opt_result['dJ'],
                'joints': output['joints'].detach().cpu().numpy(),
                'theta0': skel_input['poses'][0],
                'beta0': skel_input['betas'][0],
            }
            np.savez(os.path.join(output_folder, f"{batch[0].sequence_id}'.npz'"), **per_sub_dict[batch[0].sequence_id])
            print()
        except Exception as e:
            print(f"Skipped {batch}")
            continue
    
    # Compress archive
    import shutil
    shutil.make_archive(os.path.join(output_folder, 'archive.zip'), 'zip', output_folder)
            
            
    # CLose log
    log.close()
    return None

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
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--optim_config", "-oc", type=str, default='optim_JointsDisplacement', required=False)
    
    
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--debug", action="store_true", required=False)    
    args = parser.parse_args()
    
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(**vars(args), device=device) 