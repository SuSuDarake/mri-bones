import os
from os import path
from glob import glob

from pydicom.filereader import read_file
from shutil import copyfile
from core.helper.sort import sort_dcm_files, sort_no_TP_metadata, sort_short_dicom_name
from core.helper.remove_middle_slices import remove_middle_slices
from core.utils.io import check_create_folders, set_logging, log_print
from core.utils.data import DirectoryHandler
import time

class ParseOriginalMachann:
    # init
    def __init__(self, config):
        self.data_root = config['data_root']
        # self.log_dir = DirectoryHandler.get_log_dir_path(self.data_root)
        # print('Making ', self.log_dir)
        # os.makedirs(self.log_dir, exist_ok=True)
        # # add timestamp to log file
        # self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        # set_logging(self.log_file)
        print("Scanning ", self.data_root, "for subjects.")
        skip_count = 0

    @staticmethod
    def map_gender(gender_key):
        assert gender_key in ['F', 'M'], print(f"Error in gender_key {gender_key}. Must be one of: F, M")
        gender_mapping = {
            'F': 'female',
            'M': 'male'
        }
        return gender_mapping[gender_key]

    @staticmethod
    def get_subject_dcm(subject_fp, for_training=False):
        if for_training:
            dcms = glob(path.join(subject_fp, 'dcm', '*.dcm'))
        else:
            dcms = glob(path.join(subject_fp, '*.dcm'))
        if len(dcms) == 0:
            return None, None
        else:
            dcm_path = dcms[0]
            dcm = read_file(dcm_path, force=True)
            return dcm, dcm_path

    @staticmethod
    def get_sid_gender(dcm):
        try:
            return dcm[0x0010, 0x0040].value
        except Exception:
            return None

    @staticmethod
    def get_sid_TP(dcm):
        try:
            return dcm[0x51, 0x1012].value
        except Exception:
            return None

    def count_skips(self, skip_count):
        skip_count += 1
        return skip_count

    @staticmethod
    def split_subjects(original_subject_path, output_split_folder, force_recompute=False):
        # TODO: deal with special cases
        sid = path.basename(original_subject_path)

        # read a single dicom from the subject path
        dcm, _ = ParseOriginalMachann.get_subject_dcm(original_subject_path)
        if not dcm:
            log_print(f'{sid} has no DICOM files. Skipping from splitting.', print_to_console=False)
            return None

        # get metadata
        gender_key = ParseOriginalMachann.get_sid_gender(dcm)
        gender = ParseOriginalMachann.map_gender(gender_key)

        if not gender_key:
            log_print(f'{sid} has issue with Gender key. Skipping from splitting.\n', print_to_console=False)
            return None

        # check if exists
        output_subject_path = path.join(output_split_folder, gender, sid)
        subject_exists = check_create_folders(output_subject_path, option='exists')

        if subject_exists and not force_recompute:
            log_print(f"Subject {gender}/{sid} exists in splitted. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Subject {gender}/{sid} exists. Force recomputing.")
            original_subject_dcms = glob(path.join(original_subject_path, '*.dcm'))
            for dcm in original_subject_dcms:
                splitted_subject_folder = path.join(output_split_folder, gender, sid)
                os.makedirs(splitted_subject_folder, exist_ok=True)
                splitted_subject_dcm_fn = path.join(splitted_subject_folder, os.path.basename(dcm))
                copyfile(dcm, splitted_subject_dcm_fn)

    @staticmethod
    def sort_dcms(splitted_subject_path, output_sorted_folder, force_recompute=False):
        # TODO: deal with special cases
        sid = path.basename(splitted_subject_path)
        # dcm, dcm_path = ParseOriginalMachann.get_subject_dcm(splitted_subject_path)

        # @varora: reading from filepath after split phase is better?
        # gender_key = ParseOriginalMachann.get_sid_gender(dcm)
        # gender = ParseOriginalMachann.map_gender(gender_key)
        gender = DirectoryHandler.get_gender_from_subject_path(splitted_subject_path)

        # check if exists
        output_subject_path = path.join(output_sorted_folder, gender, sid)
        subject_exists = check_create_folders(output_subject_path, option='exists')

        if subject_exists and not force_recompute:
            log_print(f"Subject {gender}/{sid} exists in sorted. Use --force_recompute")
            return

        log_print(f"Computing Subject {gender}/{sid}")

        try:
            did_work = sort_dcm_files(splitted_subject_path, output_subject_path)
        except KeyError:
            did_work = False
        except ValueError:
            did_work = False

        if did_work:
            log_print(f'Subject sorted in {output_subject_path}', print_to_console=False)
            return
        # otherwise try other strategies

        try:
            did_work = sort_no_TP_metadata(splitted_subject_path, output_subject_path)
        except KeyError:
            did_work = False
        except ValueError:
            did_work = False

        if did_work:
            log_print(f'Subject sorted in {output_subject_path}', print_to_console=False)
            return

        # otherwise try short dicom names strategy
        did_work = sort_short_dicom_name(splitted_subject_path, output_subject_path)
        if not did_work:
            log_print(f'ValueError: splitting name with _ did not work for {splitted_subject_path}', print_to_console=False)

        return


    @staticmethod
    def remove_middle_slices(sorted_subject_path, output_renamed_folder, special_case_list, force_recompute=False):
        # TODO: deal with special cases
        sid = path.basename(sorted_subject_path)
        #dcm, _ = ParseOriginalMachann.get_subject_dcm(sorted_subject_path)

        #if dcm is None:
        #    log_print(f"Error: No dicoms for sid {sid} in folder {sorted_subject_path}",
        #              print_to_console=False)
        #    return

        # TODO: why get the gender again if we stored it in the split phase?
        # @varora: reading from filepath after split phase is better?
        # gender_key = ParseOriginalMachann.get_sid_gender(dcm)
        # gender = ParseOriginalMachann.map_gender(gender_key)
        gender = DirectoryHandler.get_gender_from_subject_path(sorted_subject_path)


        # check if exists
        output_subject_path = path.join(output_renamed_folder, gender, sid)
        subject_exists = check_create_folders(output_subject_path, option='exists')

        if subject_exists and not force_recompute:
            log_print(f"Subject {gender}/{sid} exists in renamed. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Subject {gender}/{sid} exists. Force recomputing.")
            # create subject folder in sorted folder
            check_create_folders(output_subject_path, option='create')
            remove_middle_slices(sorted_subject_path, output_subject_path, sid, special_case_list)


    