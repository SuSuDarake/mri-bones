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
sys.path.append('./')
sys.path.append('./deps/SKEL')
sys.path.append('./deps/OSSO')
from datetime import datetime
import torch

from mri_bones.core.skeleton_inf import skeletonInference, skeletonInference_v2
from mri_bones.utils.misc import chunks, _job


def main(dataset_path, sequence_id, output_folder, new_regressor, description, threads, debug, gender, just_fit_skel, batch_size, splits_path, start_from, device='cpu'):
    # TODO: for now the skeleton inference and metric computation (distance and BBx) is sequential
    
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = []
    if(args.sequence_id == "all" and new_regressor is None):
        # Parse entire datase
        for set in ['train', 'test']:
            for gender in ['female', 'male']:
                list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, set, gender)))
                full_list.extend([ _job(sequence_id=sequence_id, gender=gender, set=set) for sequence_id in list_of_sids])
        process_batch = list(chunks(full_list, batch_size)) 
    if(args.sequence_id == "all" and new_regressor is not None):
        # Parse entire dataseusing test set
        assert splits_path is not None and os.path.exists(splits_path)
        print()
        print("Running inference on test set")
        print()
        
        # regressors are gendered
        for gender in [gender]:
            train_set = open(f"{splits_path}//{gender}/test.txt", "r").read().split("\n")
            list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, gender)))
            # Filter list of sids with train set
            list_of_sids = [elem for elem in list_of_sids if elem in train_set]
            
            full_list.extend([ _job(sequence_id=sequence_id, gender=gender, set='test') for sequence_id in list_of_sids])
        process_batch = list(chunks(full_list, batch_size)) 
    if(args.sequence_id != "all"):
        full_list = [_job(sequence_id=sequence_id, gender=gender),]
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
    # Run the first sequential job: skeleton inference from surface registrations   
    for job in full_list[start_id:]:
        sequence_id_, gender_ = job.sequence_id, job.gender
        print()
        print(f"Processing {sequence_id_} from gender: {gender_} out of path {args.dataset_path}")
        print()
        # Set Up skeleton inference
        if new_regressor is not None:
            skel_inf = skeletonInference(dataset_path, sequence_id_, output_folder, description, threads, debug, gender_, just_fit_skel, device=device, new_regressor_path=new_regressor)
        else:
            skel_inf = skeletonInference_v2(dataset_path, job, output_folder, description, threads, debug, just_fit_skel, device=device,)
        # Open log and close it at the end of the loop with session
        if(not debug):
            with open(skel_inf._log_path, "a") as log:
                log.write(datetime.now().strftime('SkeletonReg_%H_%M_%d_%m_%Y.log'))
         
        if new_regressor is not None:       
            ret = skel_inf.run_new_skeleton_inference()
        else:        
            ret = skel_inf.run_skeleton_inference()
        if(not ret):
            continue

        
        if(just_fit_skel):
            continue
        #-------------------------------------------------------------------------------------------
        # Run metrics
        print()
        print("Computing Metrics")
        #skel_inf.compute_metrics(type='distance')
        #skel_inf.compute_metrics(type='rigid_optim')
    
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
    parser.add_argument("--new_regressor", "-nr", type=str, required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male','None'], )
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--batch_size", "-bs", type=int, default=2, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    parser.add_argument("--just_fit_skel", action="store_true", required=False, help="Stop at skeletohn fitting step")
    parser.add_argument("--splits_path", type=str, required=False, help="Splits file if running inference")
    parser.add_argument("--start_from", "-sm", type=str, default=None, required=False, help="Start from this sequence_id to avoid needless recomputing of metrics and such")
    
    args = parser.parse_args()
    
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(**vars(args), device=device) 
        
        
"""
x=np.save('hit.npy'); y=np.load('osso.npy')

# Get nice looking box plot
labels = ['OSSO', 'HIT']

fig, ax1 = plt.subplots()

# rectangular box plot
bplot1 = ax1.boxplot([x*1000.,y*1000.],
                     vert=True,  # vertical box alignment
                     patch_artist=True,  # fill with color
                     labels=labels,  # will be used to label x-ticks
                     showfliers=False,)
ax1.set_title('Mean prediction distance to ground truth bone segmentations (mm)')

# fill with colors
colors = ['pink', 'lightblue', 'lightgreen']
for bplot in (bplot1):
    for patch, color in zip(bplot1['boxes'], colors):
        patch.set_facecolor(color)

# adding horizontal grid lines
#ax1.yaxis.grid(True)
#ax1.set_xlabel('Three separate samples')
#ax1.set_ylabel('Observed values')


"""

"""
import matplotlib.pyplot as plt; fig = plt.figure()
ax = fig.add_subplot(111, projection = '3d')
p = ax.scatter(np.asarray(gt_pc.points)[:,0], np.asarray(gt_pc.points)[:,1], np.asarray(gt_pc.points)[:,2], c = np.asarray(pc_dists)*1000., vmin=5., vmax=20., s=0.5, cmap='viridis')
plt.colorbar(p, label="Point cloud distances",fraction=0.05)
fig.tight_layout()
ax.set_aspect('equal', adjustable='box'); 

# Hide grid lines
ax.grid(False)

# Hide axes ticks
ax.set_xticks([])
ax.set_yticks([])
ax.set_zticks([])
plt.axis('off')
plt.show()
"""
