import argparse
import glob
import os
import json
import time
from os import path
from core.utils.io import check_create_folders, log_print, set_logging
from core.helper.gui import FilterGUI, summary_postprocessing
from core.utils.data import DirectoryHandler


class ScreenMachann:
    def __init__(self, config):
        self.data_root = config['data_root']
        self.log_dir = path.join(self.data_root, 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        # add timestamp to log file
        self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        set_logging(self.log_file)
        print("Scanning ", self.data_root, "for subjects.")

    @staticmethod
    def screen(nnunet_subject_path, scale=1.):
        sid = path.basename(nnunet_subject_path)
        gender = DirectoryHandler.get_gender_from_subject_path(nnunet_subject_path)
        # check if exists
        nnunetTr_path = path.join(nnunet_subject_path, 'imagesTr')
        labelsTr_path = path.join(nnunet_subject_path, 'labelsTr_predicted')
        labelsTr_bone_path = path.join(nnunet_subject_path, 'labelsTr_predicted_bone')
        mapping_filepath = path.join(nnunet_subject_path, "mapping.json")
        nnunetTr_exists = check_create_folders(nnunetTr_path, option='check')
        labelsTr_exists = check_create_folders(labelsTr_path, option='check')
        labelsTr_bone_exists = check_create_folders(labelsTr_bone_path, option='check')
        mapping_exists = check_create_folders(mapping_filepath, option='check')

        if not nnunetTr_exists:
            print(f"Data missing in ", nnunetTr_path)
        elif not labelsTr_exists:
            print(f"Data missing in ", labelsTr_path)
        #elif not labelsTr_bone_exists:
        #    print(f"Data missing in ", labelsTr_bone_path)
        elif not mapping_exists:
            print(f"Data missing in ", mapping_filepath)
        else:
            print(f"Screening subject {sid}.")
            data_type = 'tissue'
            assert data_type in ['tissue', 'bones'], print(
                f"Data type must be either tissue or bones. Found {data_type}")
            # load mapping as dict
            mapping = json.load(open(mapping_filepath, 'r'))
            summary = {name:[0.0, 0.0, 0.0] for name in mapping.keys()}

            filtered_filename = os.path.join(nnunet_subject_path, "files_to_clean.json")

            # read the images from the directory
            sample_list = glob.glob(path.join(nnunetTr_path, f'*.png'))
            prediction_list = glob.glob(path.join(labelsTr_path, f'*.png'))
            sample_list.sort()
            prediction_list.sort()

            assert len(sample_list) == len(prediction_list), \
                print(
                    f"Number of samples in the directories must be equal. Found {len(sample_list)}, {len(gt_list)}, {len(prediction_list)}")

            current_batch_idx = 0

            keep = dict()
            keep['keep_gt'] = []
            keep['keep_pred'] = []
            keep['keep_none'] = []

            # Create an object of the class
            gui = FilterGUI(
                current_batch_idx=current_batch_idx,
                sample_list=sample_list,
                gt_list=prediction_list,
                prediction_list=prediction_list,
                mapping=mapping,
                summary=summary,
                keep=keep,
                filtered_filename=filtered_filename,
                data_path=nnunet_subject_path,
                scale=scale,
                data_type=data_type
            )
            # Display the first batch of images
            gui.display_next_batch(idx=current_batch_idx)

            gui.mainloop()