import argparse
from tqdm import tqdm
from core.utils.io import parse_config, check_create_folders
from core.utils.data import DirectoryHandler
from core.smpl import SmplMachann


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('--registrations_path', type=str, default='')
    parser.add_argument('--align', action='store_true')
    config_file = './config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    # create the main output folder path: /processed
    directory_handler.make_processed_folder(config['data_root'])

    # get all subject paths
    all_segmented_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root_mpi'])

    registrations_folder = args.registrations_path
    assert check_create_folders(registrations_folder, option="check"), \
        f"Registrations folder {registrations_folder} does not exist."
    smpl_machann = SmplMachann(config)

    # process
    count = 0
    pbar = tqdm(all_segmented_subject_fps, total=len(all_segmented_subject_fps))
    for segmented_subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(segmented_subject_path)
        if args.sid != '-1' and args.sid != sid:
            continue
        # process contours
        pbar.set_description(f"Fetching SMPL data for {sid}")
        smpl_machann.from_registrations(
            segmented_subject_path,
            registrations_folder,
            force_recompute=args.force_recompute
        )
        if args.align:
            smpl_machann.align_mesh_to_pc(segmented_subject_path)
    print(f"Total subjects processed for SMPL: {count}")
    print(f"Done. See {smpl_machann.log_file} for details.")