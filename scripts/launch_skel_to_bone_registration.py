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

import argparse
import os
import sys
import logging
sys.path.append('./')
sys.path.append('./deps/SKEL')
sys.path.append('./deps/OSSO')
from datetime import datetime
import torch

from mri_bones.core.skeleton_inf import skeletonInference
from mri_bones.core.skeleton_fitting import skeletonFitting
from mri_bones.utils.misc import chunks, _job, exception_handle_factory


"""
Launch Skeleton registration to bone ground truth data.
"""

#assert "RELEASE" in os.environ, "Specifiy RELEASE mode, 0 or 1"

@exception_handle_factory(debug=True)#bool(os.environ["RELEASE"]))
def per_batch_func(dataset_path, batch, output_folder, optim_config, description, threads, debug, watch_job, visualize, device='cpu', log=None, eval=False, force=False):
    skel_fit = skeletonFitting(dataset_path, batch, output_folder, description, threads, debug, watch_job, device, visualize=visualize, force=force)
    if(not eval):
        skel_fit.fit_skel_bones(optim_type=optim_config)
        
    if(eval):
        skel_fit._optim_type = optim_config
        print("Running eval ...")
        skel_fit.eval_optim()


def main(dataset_path, sequence_id, output_folder, optim_config, description, threads, debug, gender, eval, batch_size, start_from, watch_job, visualize, force, device='cpu'):
    # TODO: for now the skeleton inference and metric computation (distance and BBx) is sequential
    
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = []
    if(args.sequence_id == "all"):
        # Parse entire datase
        for set in ['train', 'test']:
            for gender in ['female', 'male']:
                list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, set, gender)))
                full_list.extend([ _job(sequence_id=sequence_id, gender=gender,set=set) for sequence_id in list_of_sids])
        process_batch = list(chunks(full_list, batch_size)) 
    else:
        full_list = [_job(sequence_id=sequence_id, gender=gender, set=None),]
        process_batch = list(chunks(full_list, batch_size)) 
        batch_size=1
    
    # If start_from is added crop the list
    list_of_all_ids = [item.sequence_id for item in full_list]
    if(start_from is not None):
        assert start_from in list_of_all_ids, f"The sequence_id {start_from} you specified as start from does not correspond to an actual sequence_id in the data"
        start_id = list_of_all_ids.index(start_from)
    else:
        start_id = 0
    
    #-------------------------------------------------------------------------------------------
    # The last skeInf object is used only through static methods
    print("#########")
    print(f"Processing {len(full_list)} registrations from parth {dataset_path}")
    print("#########")
    
    log_path = "./log_registration_history.txt"
    log = open(log_path, "a")
    log.write(datetime.now().strftime('SkeletonReg_%H_%M_%d_%m_%Y.log\n'))
    log.flush()
    # Batch optimization
    for batch in process_batch[start_id:]:
        print()
        print(f"Running batch {batch}")
        print()
        per_batch_func(dataset_path, batch, output_folder, optim_config, description, threads, debug, watch_job, visualize, device, log, eval, force)

        # Run wrapper for batch optim
        #try:
        #    per_batch_func(dataset_path, batch, output_folder, optim_config, description, threads, debug, watch_job, visualize, device, log, eval, force)
        #except Exception as e:
        #    print(e)
        #    continue        
            
            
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
    parser.add_argument("--sequence_id", "-sid", type=str, required=True)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--optim_config", "-oc", type=str, default='optim_JointsDisplacement', required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male','None'], )
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--batch_size", "-bs", type=int, default=1, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    parser.add_argument("--eval", action="store_true", required=False)
    parser.add_argument("--visualize", action="store_true", required=False)
    parser.add_argument("--force", action="store_true", required=False)
    parser.add_argument("--start_from", "-sm", type=str, default=None, required=False, help="Start from this sequence_id to avoid needless recomputing of metrics and such")
    parser.add_argument("--watch_job", "-wj", type=int, default=0, required=False, help="Visualize this job in the batch")
    
    args = parser.parse_args()
    
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(**vars(args), device=device) 