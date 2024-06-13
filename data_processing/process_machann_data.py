import argparse
from tqdm import tqdm
import json
from core.parse import ParseOriginalMachann
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
from core.process import ProcessMachann
import os

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument('-sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')

    if 'data_processing' in os.listdir(os.getcwd()):
        config_file = os.path.join(os.getcwd(), 'data_processing', 'config.yaml')
    else:

        config_file = './config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()

    parse_machann = ParseOriginalMachann(args.dataset_path)
    directory_handler = DirectoryHandler()

    # create the main output folder path: /processed
    # directory_handler.make_processed_folder(config['data_root'])

    # get all subject paths
    all_segmented_subject_fps = directory_handler.get_all_segmented_subject_filepaths(args.dataset_path)
    with open(config['palette_ply'],'r') as file:
        palette=json.load(file)
    process_machann = ProcessMachann(args.dataset_path)

    # output in folder path: /processed/segmented/gender/sid/BODY_CONTOURS

    # process
    count = 0
    pbar = tqdm(all_segmented_subject_fps, total=len(all_segmented_subject_fps))
    for segmented_subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(segmented_subject_path)
        print(sid)
        if (args.sid != '-1' and args.sid != sid) or sid in config['special_case_list']:
            if sid in config['special_case_list'] and not (args.sid != '-1' and args.sid != sid):
                print(f"Skipping {sid} due to special case.")
            continue
        if not os.path.isdir(os.path.join(segmented_subject_path, 'ALL')):
            continue
        # process contours
        pbar.set_description(f"Computing contours for {sid}")
        process_machann.get_contours(
            segmented_subject_path,
            force_recompute=args.force_recompute
        )
        
        process_machann.get_pointclouds(
            segmented_subject_path, palette,
            force_recompute=args.force_recompute
        )
        #process_machann.get_labels(
        #    segmented_subject_path,
        #    force_recompute=args.force_recompute
        #)
    print(f"Total subjects processed for contours and pcs: {count}")
    # print(f"Done. See {process_machann.log_file} for details.")
