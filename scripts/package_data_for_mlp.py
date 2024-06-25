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


def generate_splits(per_sub_dict, black_list, log):
    # Use betas as disc
    list_of_ids = []
    list_of_values = []
    for id in per_sub_dict:
        if(id not in black_list):
            list_of_ids.append(id) 
            list_of_values.append((per_sub_dict[id]['betas'][:,0] + per_sub_dict[id]['betas'][:,1])/2.)
        else:
            log.write(f'Skipped for blacklist: {id}\n')
            log.flush()
    # Take the third of the sorted
    indexes = np.argsort(np.array(list_of_values).reshape(-1))
    list_of_ids = np.array(list_of_ids)[indexes]
    train, validate, test = np.split(list_of_ids, [int(len(list_of_ids)*0.7), int(len(list_of_ids)*0.85)])
    return train, validate, test


def main(purpose, dataset_path, output_folder, optim_config, description, threads, debug, splits_folder, device='cpu'):
    # TODO: for now the skeleton inference and metric computation (distance and BBx) is sequential
    #package_path = os.path.join(output_folder,"packaged_data", optim_config)
    # @varora
    package_path = os.path.join(output_folder,"packaged_data", 'dj')
    os.makedirs(package_path, exist_ok=True)
    # Log
    log_path = os.path.join(package_path, "log_splits_history.txt")
    log = open(log_path, "w")
    log.write(datetime.now().strftime('Skeletonsplits_%H_%M_%d_%m_%Y.log\n'))
    log.flush()
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = {}
    
    # Parse entire datase
    for gender in ['female', 'male']:
        list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, gender)))
        full_list.extend([ _job(sequence_id=sequence_id, gender=gender) for sequence_id in list_of_sids])
        process_batch[gender] = list(chunks([ _job(sequence_id=sequence_id, gender=gender) for sequence_id in list_of_sids], 1)) 
        # If start_from is added crop the list
        list_of_all_ids = [item.sequence_id for item in full_list]
        
    for gender in ['female', 'male']:
        # The last skeInf object is used only through static methods
        print("#########")
        print(f"Processing {gender} registrations from config {optim_config}")
        print("#########")
        
        # Batch optimization
        per_sub_dict = {}
        from tqdm import tqdm
        
        if(purpose in ['all', 'package_data']):  
            #-------------------------------------------------------------------------------------------
            for batch in tqdm(process_batch[gender]):
                #print()
                #print(f"Running batch {batch}")
                #print()
                try:
                    # Run wrapper for batch packagig
                    skel_fit = skeletonFitting(dataset_path, batch, output_folder, description, threads, debug, 0, device, visualize=False, force=False)
                    skel_fit._optim_type = optim_config
                    opt_result = np.load(skel_fit.get_optim_results_out_path_list(key='skel_opt', id=0)[0], allow_pickle=True)
                    skel_input = np.load(os.path.join(skel_fit.get_skel_out_path(0), "skel_seq.pkl"), allow_pickle=True)
                    to_torch = lambda x: torch.from_numpy(x).float().to('cuda')

                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        output = skel_fit._skel_layer.forward(poses=to_torch(opt_result['poses']), 
                                                            betas=to_torch(opt_result['betas']), 
                                                            trans=to_torch(opt_result['trans']), 
                                                            dJ=to_torch(opt_result['dJ']),
                                                            poses_type='skel', 
                                                            skelmesh=True)
                    per_sub_dict[batch[0].sequence_id] = {
                        'poses': opt_result['poses'],
                        'betas': opt_result['betas'],
                        'trans': opt_result['trans'],
                        'dJ': opt_result['dJ'],
                        'joints': output['joints'].detach().cpu().numpy(),
                        'v_shaped': output['v_shaped'].detach().cpu().numpy(),
                        'poses0': skel_input['poses'][0],
                        'betas0': skel_input['betas'][0],
                    }
                    np.savez(os.path.join(package_path, f"{batch[0].sequence_id}"), **per_sub_dict[batch[0].sequence_id])
                except Exception as e:
                    print(f"Skipped {batch}")
                    log.write(f'Skipped for loop exception: {batch[0].sequence_id}\n')
                    log.flush()
                    print(e)
                    continue
         
        if(purpose in ['all', 'generate_splits']):
            #-------------------------------------------------------------------------------------------
            # Generate splits
            # Open black list
            black_list = open("data_processing/data/blacklist.txt", "r").read().split("\n")
            # Parse out the comments
            black_list = [elem for elem in black_list if "#" not in elem and len(elem)!= 0]
            """
            train, validate, test = open(f"/home/adakri/codePlayground/mri-bones/splits/splits_hit/{gender}/train.txt").read().split("\n"),\
            open(f"/home/adakri/codePlayground/mri-bones/splits/splits_hit/{gender}/validation.txt").read().split("\n"), \
            open(f"/home/adakri/codePlayground/mri-bones/splits/splits_hit/{gender}/test.txt").read().split("\n")
            #
            train = [elem.split(gender)[-1][1:-3] for elem in train]
            test = [elem.split(gender)[-1][1:-3] for elem in test]
            validate = [elem.split(gender)[-1][1:-3] for elem in validate]


            train_ = np.array([elem for elem in train if elem not in black_list])
            test_ = np.array([elem for elem in test if elem not in black_list])
            validate_ = np.array([elem for elem in validate if elem not in black_list])
            np.savetxt(f"./splits/splits_hit/{gender}/train.txt", train_, newline="\n", fmt="%s")
            np.savetxt(f"./splits/splits_hit/{gender}/validation.txt", validate_, newline="\n", fmt="%s")
            np.savetxt(f"./splits/splits_hit/{gender}/test.txt", test_, newline="\n", fmt="%s")
            print()
            continue
            """

            train, validate, test = generate_splits(per_sub_dict, black_list, log)
            print(f"len(train): {len(train)}, len(test): {len(test)}, len(validate): {len(validate)}")
            print(f"len(process_batch[{gender}]): {len(process_batch[gender])}, len(black_list): {len(black_list)}")

            
            os.makedirs(splits_folder, exist_ok=True)
            os.makedirs(f"{splits_folder}/{optim_config}", exist_ok=True)
            os.makedirs(f"{splits_folder}/{optim_config}/{gender}", exist_ok=True)
            np.savetxt(f"{splits_folder}/{optim_config}/{gender}/train.txt", train, newline="\n", fmt="%s")
            np.savetxt(f"{splits_folder}/{optim_config}/{gender}/validate.txt", validate, newline="\n", fmt="%s")
            np.savetxt(f"{splits_folder}/{optim_config}/{gender}/test.txt", test, newline="\n", fmt="%s")
            
    if(purpose in ['refine_hit_splits']):
        print("EXPERIMENTAL - Refining HIT sets")
        #-------------------------------------------------------------------------------------------
        path_to_hit_splits = "./packaged_data/splits_hit"
        # Generate splits
        # Open black list
        black_list = open("data_processing/data/blacklist.txt", "r").read().split("\n")
        # Parse out the comments
        black_list = [elem for elem in black_list if "#" not in elem and len(elem)!= 0]
        
        def read_splits(path_to_hit_splits):
            splits = {}
            for gender in ['male', 'female']:
                splits[gender] = {}
                for set in ['train', 'test', 'validation']:
                    splits[gender][set] = open(os.path.join(path_to_hit_splits, gender, f"{set}.txt"), "r").read().split("\n")
                    print(f"len({gender}_{set}): {len(splits[gender][set])}")
                    splits[gender][set] = [elem for elem in splits[gender][set] if elem not in black_list]
                    print(f"len({gender}_{set}) after blacklist refinement: {len(splits[gender][set])}")
                    print("================")

            return splits
        
        splits = read_splits(path_to_hit_splits=path_to_hit_splits)
        print(f"len(black_list): {len(black_list)}")

        
        os.makedirs(splits_folder, exist_ok=True)
        os.makedirs(f"{splits_folder}/{optim_config}", exist_ok=True)
        for gender in ['female', 'male']:
            os.makedirs(f"{splits_folder}/{optim_config}/{gender}", exist_ok=True)
            np.savetxt(f"{splits_folder}/{optim_config}/{gender}/train.txt", splits[gender]["train"], newline="\n", fmt="%s")
            np.savetxt(f"{splits_folder}/{optim_config}/{gender}/validation.txt", splits[gender]["validation"], newline="\n", fmt="%s")
            np.savetxt(f"{splits_folder}/{optim_config}/{gender}/test.txt", splits[gender]["test"], newline="\n", fmt="%s")

    # Compress archive
    import shutil
    if(purpose in ['all', 'package_data']):
        shutil.make_archive(os.path.join(output_folder,"packaged_data", f'archive_{optim_config}'), 'tar', package_path)
    if(purpose in ['all', 'generate_splits']):
        shutil.make_archive(os.path.join('./splits/', f'{optim_config}_archive'), 'tar', f"./{splits_folder}/{optim_config}")    
            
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
    parser.add_argument('--purpose', default='all', const='all', nargs='?',
                        choices=['package_data', 'generate_splits', 'all', 'refine_hit_splits'],
                        help='list of possible script usages, storage, or both (default: %(default)s)')
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--optim_config", "-oc", type=str, default='optim_JointsDisplacement', required=False)
    parser.add_argument("--splits_folder", "-sf", type=str, default='./splits', required=False)
    
    
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--debug", action="store_true", required=False)    
    args = parser.parse_args()
    
    # Add device
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(**vars(args), device=device) 
