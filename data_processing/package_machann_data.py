import argparse
from tqdm import tqdm
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
from core.package import PackageMachann


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('-O', '--with_offsets', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()

    directory_handler = DirectoryHandler()
    # create the main output folder path: /processed
    directory_handler.make_processed_folder(config['data_root_mpi'])
    # get all subject paths
    all_segmented_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root_mpi'])


    package_machann = PackageMachann(config)

    # output in folder path: /processed/packaged/gender/sid/
    output_packaged_folder = directory_handler.get_packaged_path(config['data_root_mpi'])

    # process
    count = 0
    pbar = tqdm(all_segmented_subject_fps, total=len(all_segmented_subject_fps))
    for segmented_subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(segmented_subject_path)
        if (args.sid != '-1' and args.sid != sid):
            continue
        # process contours
        pbar.set_description(f"Packaging data for {sid}")
        package_machann.package(
            segmented_subject_path,
            output_packaged_folder,
            force_recompute=args.force_recompute,
            with_offsets=False,
            normalize_mri_values=False,
        )
        count += 1
    print(f"Total subjects packaged: {count}")
    print(f"Done. See {package_machann.log_file} for details.")