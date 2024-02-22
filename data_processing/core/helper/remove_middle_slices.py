from glob import glob
from os.path import join
from shutil import copyfile
from core.helper.sort import get_feet_prefix, get_hands_prefix
from core.utils.io import parse_config


def remove_middle_slices(folder_in, folder_out, sid, special_case_list):

    bottom_filenames = sorted(glob(join(folder_in, get_feet_prefix() + '*.dcm')))
    upper_filenames = sorted(glob(join(folder_in, get_hands_prefix() + '*.dcm')))

    if sid not in special_case_list:
        all_files = bottom_filenames[:-5] + upper_filenames
    else:
        if sid == 'NASI_3179_SU':
            all_files = bottom_filenames[:-10] + bottom_filenames[-5:] + upper_filenames
        if sid == 'NASI_3319_FH':
            all_files = bottom_filenames[:-5] + bottom_filenames[-1:] + upper_filenames[:-2]
        else:
            return

    # Renaming and copying files
    for img_nb, file in enumerate(all_files):
        new_filename = join(folder_out, '{0:03}.dcm'.format(img_nb))

        # print 'copying ', file, 'to', new_filename
        copyfile(file, new_filename)

    # print(f"Copied {img_nb} files")


if __name__ == '__main__':
    import argparse
    from core.parse import OriginalMachann
    from os.path import exists
    from os import makedirs

    parser = argparse.ArgumentParser(description='Remove Middle slices and rename files')
    parser.add_argument('--data_root', type=str, default='/media/varora/LaCie1/Datasets/machann_/')
    parser.add_argument('-s', "--sid", help="the subject id", default="-1")
    parser.add_argument('-F', '--force_recompute', action='store_true')

    config_file = '../../config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()
    if args.sid is not None:
        config['sid'] = args.sid

    original_machann = OriginalMachann(config)

    for sid in original_machann.sid_dict:
        # check if sid if given is in the list. If not (new/corrupted sid) then skip
        if args.sid != '-1' and args.sid != sid:
            continue

        # check output folder does not exist
        renamed_folder_filename = original_machann.get_renamed_foldername(sid)

        if exists(renamed_folder_filename):
            if not args.force_recompute:
                print(sid, ' files computed at ', renamed_folder_filename)
                print('Use -F to force recompute')
                continue
        else:
            makedirs(renamed_folder_filename)

        print("Processing ", sid)

        # Get input folder
        input_folder = original_machann.get_sorted_foldername(sid)

        remove_middle_slices(input_folder, renamed_folder_filename, sid)