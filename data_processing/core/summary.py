from os import path
from core.utils.io import log_print, set_logging
from core.utils.data import DirectoryHandler
import time
import pandas as pd
import os
import hashlib

class SummaryMachann:
    def __init__(self, config, checksum=False):
        self.data_root = config['data_root']
        self.log_dir = path.join(self.data_root, 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        # add timestamp to log file
        self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        set_logging(self.log_file)
        print("Summarizing ", self.data_root, "for subjects.")

        # paths
        self.splitted_path = DirectoryHandler.get_splitted_path(self.data_root)
        self.sorted_path = DirectoryHandler.get_sorted_path(self.data_root)
        self.renamed_path = DirectoryHandler.get_renamed_path(self.data_root)
        self.nnunet_path = DirectoryHandler.get_nnunet_path(self.data_root)
        self.segmented_path = DirectoryHandler.get_segmented_path(self.data_root)
        self.packaged_path = DirectoryHandler.get_packaged_path(self.data_root)

        # summary fp
        self.summary_fp = path.join(self.data_root, 'summary.csv')
        if path.exists(self.summary_fp):
            print(f"Loading summary from {self.summary_fp}")
            # load summary in a pandas dataframe
            self.summary_df = pd.read_csv(self.summary_fp, index_col=0)
        else:
            print(f"Creating summary at {self.summary_fp}")
            # create summary dataframe
            self.summary_df = pd.DataFrame(columns=[
                'splitted',
                'sorted',
                'renamed',
                'imagesTr',
                'labelsTr',
                'labelsTr_bone',
                'tissues',
                'contours',
                'bone',
                'part_label',
                'pc',
                'smpl',
            ])

        if checksum:
            # hash file
            # processed_hash = self.calculate_directory_hash(path.join(self.data_root, 'processed')) # this is slow
            self.hash_fp = path.join(self.data_root, 'hash.txt')
            if path.exists(self.hash_fp):
                print(f"Loading old hash from {self.hash_fp}")
                with open(self.hash_fp, 'r') as f:
                    old_hash = f.read()
                # count number of all files in processed
                print(f"Computing current hash")
                current_hash = self.count_files_parallel(path.join(self.data_root, 'processed'))
                if old_hash != current_hash:
                    print(f"Hash mismatch. Files changed probably. Recommended to run summary again on all subjects.")
                else:
                    print(f"Hash match. No files changed. No need to run summary again.")
            else:
                print(f"Creating hash at {self.hash_fp}")
                current_hash = self.count_files_parallel(path.join(self.data_root, 'processed'))
                # save to a text file
                with open(self.hash_fp, 'w') as f:
                    f.write(current_hash)
    def summarize_subject(self, sid, gender):
        splitted_subject_path = path.join(self.splitted_path, gender, sid)
        sorted_subject_path = path.join(self.sorted_path, gender, sid)
        renamed_subject_path = path.join(self.renamed_path, gender, sid)
        imagesTr_subject_path = path.join(self.nnunet_path, gender, sid, 'imagesTr')
        labelsTr_subject_path = path.join(self.nnunet_path, gender, sid, 'labelsTr_predicted')
        labelsTr_bone_subject_path = path.join(self.nnunet_path, gender, sid, 'labelsTr_predicted_bone')
        segmented_subject_path = path.join(self.segmented_path, gender, sid)

        # check if exists
        subject_splitted_exists = self.check_splitted_subject(splitted_subject_path)
        subject_sorted_exists = self.check_sorted_subject(sorted_subject_path)
        subject_renamed_exists = self.check_renamed_subject(renamed_subject_path)
        subject_imagesTr_exists = self.check_imagesTr_subject(imagesTr_subject_path)
        subject_labelsTr_exists = self.check_labelsTr_subject(labelsTr_subject_path)
        subject_labelsTr_bone_exists = self.check_labelsTr_bone_subject(labelsTr_bone_subject_path)
        subject_tissues_exists = self.check_tissues_subject(segmented_subject_path)
        subject_contours_exists = self.check_contours_subject(segmented_subject_path)
        subject_bones_exists = self.check_bones_subject(segmented_subject_path)
        subject_part_label_exists = self.check_part_label_subject(segmented_subject_path)
        subject_pc_exists = self.check_pc_subject(segmented_subject_path)
        subject_smpl_exists = self.check_smpl_subject(segmented_subject_path)

        # save to csv
        # add or update row
        self.summary_df.loc[sid] = [
            subject_splitted_exists,
            subject_sorted_exists,
            subject_renamed_exists,
            subject_imagesTr_exists,
            subject_labelsTr_exists,
            subject_labelsTr_bone_exists,
            subject_tissues_exists,
            subject_contours_exists,
            subject_bones_exists,
            subject_part_label_exists,
            subject_pc_exists,
            subject_smpl_exists,
        ]
        self.summary_df.to_csv(path.join(self.data_root, 'summary.csv'))

    def check_splitted_subject(self, splitted_subject_path):
        try:
            assert os.path.exists(splitted_subject_path)
            self.check_filetype_exists(splitted_subject_path, 'dcm')
            return True
        except AssertionError:
            log_print(f"Subject {splitted_subject_path} does not exist.")
            return False

    def check_sorted_subject(self, sorted_subject_path):
        try:
            assert os.path.exists(sorted_subject_path)
            self.check_filetype_exists(sorted_subject_path, 'dcm')
            return True
        except AssertionError:
            log_print(f"Subject {sorted_subject_path} does not exist.")
            return False

    def check_renamed_subject(self, renamed_subject_path):
        try:
            assert os.path.exists(renamed_subject_path)
            self.check_filetype_exists(renamed_subject_path, 'dcm')
            return True
        except AssertionError:
            log_print(f"Subject {renamed_subject_path} does not exist.")
            return False

    def check_imagesTr_subject(self, imagesTr_subject_path):
        try:
            assert os.path.exists(imagesTr_subject_path)
            self.check_filetype_exists(imagesTr_subject_path, 'png')
            return True
        except AssertionError:
            log_print(f"Subject {imagesTr_subject_path} does not exist.")
            return False

    def check_labelsTr_subject(self, labelsTr_subject_path):
        try:
            assert os.path.exists(labelsTr_subject_path)
            self.check_filetype_exists(labelsTr_subject_path, 'png')
            return True
        except AssertionError:
            log_print(f"Subject {labelsTr_subject_path} does not exist.")
            return False

    def check_labelsTr_bone_subject(self, labelsTr_bone_subject_path):
        try:
            assert os.path.exists(labelsTr_bone_subject_path)
            self.check_filetype_exists(labelsTr_bone_subject_path, 'png')
            return True
        except AssertionError:
            log_print(f"Subject {labelsTr_bone_subject_path} does not exist.")
            return False

    def check_tissues_subject(self, segmented_subject_path):
        try:
            assert os.path.exists(segmented_subject_path)
            LT_exists = self.check_filetype_exists(path.join(segmented_subject_path, 'LT'), 'png')
            AT_exists = self.check_filetype_exists(path.join(segmented_subject_path, 'AT'), 'png')
            VAT_exists = self.check_filetype_exists(path.join(segmented_subject_path, 'VAT'), 'png')
            ALL_exists = self.check_filetype_exists(path.join(segmented_subject_path, 'ALL'), 'png')
            dcm_exists = self.check_filetype_exists(segmented_subject_path, 'dcm')
            return LT_exists and AT_exists and VAT_exists and ALL_exists and dcm_exists
        except AssertionError:
            log_print(f"Subject {segmented_subject_path} does not exist.")
            return False

    def check_bones_subject(self, segmented_subject_path):
        try:
            assert os.path.exists(segmented_subject_path)
            bone_exists = self.check_filetype_exists(path.join(segmented_subject_path, 'bone'), 'png')
            return bone_exists
        except AssertionError:
            log_print(f"Subject {segmented_subject_path} does not exist.")
            return False

    def check_contours_subject(self, segmented_subject_path):
        try:
            assert os.path.exists(segmented_subject_path)
            contour_exists = self.check_filetype_exists(path.join(segmented_subject_path, 'BODY_CONTOUR'), 'png')
            return contour_exists
        except AssertionError:
            log_print(f"Subject {segmented_subject_path} does not exist.")
            return False

    def check_pc_subject(self, segmented_subject_path):
        try:
            assert os.path.exists(segmented_subject_path)
            pc_exists = self.check_filetype_exists(path.join(segmented_subject_path, 'pc'), 'ply')
            return pc_exists
        except AssertionError:
            log_print(f"Subject {segmented_subject_path} does not exist.")
            return False

    def check_smpl_subject(self, segmented_subject_path):
        try:
            assert os.path.exists(segmented_subject_path)
            img_0_freev_exists = os.path.exists(path.join(segmented_subject_path, 'img_0_freev.ply'))
            mri_smpl_pkl_exists = os.path.exists(path.join(segmented_subject_path, 'mri_smpl.ply'))
            mri_smpl_ply_exists = os.path.exists(path.join(segmented_subject_path, 'mri_smpl.pkl'))
            return img_0_freev_exists and mri_smpl_pkl_exists and mri_smpl_ply_exists
        except AssertionError:
            log_print(f"Subject {segmented_subject_path} does not exist.")
            return False

    def check_part_label_subject(self, segmented_subject_path):
        try:
            assert os.path.exists(segmented_subject_path)
            mri_label_exists = os.path.exists(path.join(segmented_subject_path, 'mri_labels.json'))
            mri_label_png_exists = os.path.exists(path.join(segmented_subject_path, 'mri_labels.png'))
            # mri_label_png_bone_exists = os.path.exists(path.join(segmented_subject_path, 'mri_labels_bone.png'))
            return mri_label_exists and mri_label_png_exists  # and mri_label_png_bone_exists
        except AssertionError:
            log_print(f"Subject {segmented_subject_path} does not exist.")
            return False

    def check_filetype_exists(self, path, filetype):
        assert filetype in ['dcm', 'png', 'ply'], f'Unknown filetype {filetype}'
        all_files = [os.path.join(root, filename) for root, _, filenames in os.walk(path) for filename
                     in filenames if filename.endswith('.'+filetype)]
        if filetype in ['dcm', 'png']:
            if len(all_files) > 10:  # check if folder is empty (has more than a heuristic 10 files)
                return True
            else:
                return False
        elif filetype in 'ply':
            if len(all_files) > 3:
                return True
            else:
                return False

    def calculate_directory_hash(self, directory):
        hash_object = hashlib.md5()
        for root, dirs, files in os.walk(directory):
            for file in files:
                file_path = os.path.join(root, file)
                with open(file_path, 'rb') as f:
                    hash_object.update(f.read())
        return hash_object.hexdigest()

    def count_files_in_directory(self, directory):
        count = 0
        for root, dirs, files in os.walk(directory):
            count += len(files)
        return count

    def count_files_parallel(self, directory):
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(self.count_files_in_directory, directory)
        file_count = future.result()
        print(f"Number of files in {directory} and its subfolders: {file_count}")
        return str(file_count)



