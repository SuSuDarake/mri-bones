import argparse
import os
import sys
import logging
sys.path.append('./')

sys.path.append('./deps/SKEL')
sys.path.append('./deps/OSSO')

from data_processing.core.utils.io import parse_config
from datetime import datetime
import torch
from mri_bones.core.skeleton_inf import skeletonInference
from mri_bones.utils.misc import chunks, _job

def main(dataset_path, sequence_id, output_folder, description, threads, debug, gender, just_fit_skel, batch_size, start_from, device='cpu'):
    # TODO: for now the skeleton inference and metric computation (distance and BBx) is sequential
    
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = []
    if(args.sequence_id == "all"):
        # Parse entire datase
        for gender in ['female', 'male']:
            list_of_sids = sorted(os.listdir(os.path.join(dataset_path, gender)))
            full_list.extend([ _job(sequence_id=sequence_id, gender=gender) for sequence_id in list_of_sids])
        process_batch = list(chunks(full_list, batch_size)) 
    else:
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
    for job in full_list[start_id:]:
        sequence_id_, gender_ = job.sequence_id, job.gender
        print()
        print(f"Processing {sequence_id_} from gender: {gender_} out of path {dataset_path}")
        print()
        skel_inf = skeletonInference(dataset_path, sequence_id_, output_folder, description, threads, debug, gender_, just_fit_skel, device,)
        
        skel_inf.compute_metrics(type='distance')

if __name__ == "__main__":
    def str2bool(v):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
    config_file = './data_processing/config.yaml'
    config = parse_config(config_file)    
    parser = argparse.ArgumentParser()
    if 'processed' in os.listdir(config['data_root']):
        data_path=os.path.join(config['data_root'],'processed','segmented')
    else:
        data_path=config['data_root']
    #parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--sequence_id", "-sid", type=str, required=True)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male','None'], )
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--batch_size", "-bs", type=int, default=2, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    parser.add_argument("--just_fit_skel", action="store_true", required=False, help="Stop at skeletohn fitting step")
    parser.add_argument("--start_from", "-sm", type=str, default=None, required=False, help="STart from this sequence_id to avoid needless recomputing of metrics and such")
    
    args = parser.parse_args()
    
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(data_path,**vars(args), device=device) 