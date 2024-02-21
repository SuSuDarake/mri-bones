import os
from os import path
from glob import glob
import json

from pydicom.filereader import read_file
import cv2
import numpy as np
from PIL import Image

import pydicom.uid

from core.utils.io import check_create_folders, dump_files,  set_logging, log_print
from core.utils.data import normalize_image_uint8, generate_dataset_json, DirectoryHandler
from core.parse import ParseOriginalMachann
import time

class ConvertMachann:
    def __init__(self, config):
        self.data_root = config['data_root']
        self.log_dir = path.join(self.data_root, 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        # add timestamp to log file
        self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        set_logging(self.log_file)
        print("Scanning ", self.data_root, "for subjects.")

    @staticmethod
    def fetch_filedict(subject_fp, for_training=False):
        if for_training:
            dcm_filepaths = sorted(glob(path.join(subject_fp, 'dcm', '*.dcm')))
        else:
            dcm_filepaths = sorted(glob(path.join(subject_fp, '*.dcm')))
        filedict = dict((i, dcm_filepaths[i]) for i in range(len(dcm_filepaths)))
        return filedict

    @staticmethod
    def fetch_png(dcm_fp, normalize=True):
        dcm = read_file(dcm_fp, force=True)
        dcm.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
        dcm = dcm.pixel_array
        if normalize:
            img = normalize_image_uint8(dcm)
        else:
            img = dcm
        return img

    @staticmethod
    def arbitrate_overlaps(LT, AT, VAT, bone):
        mask = ConvertMachann.label_masks(LT, AT, VAT, bone)

        AT = ((mask == 2) * 255).astype(np.uint8)
        VAT = ((mask == 3) * 255).astype(np.uint8)
        LT =((mask == 1) * 255).astype(np.uint8)
        bone = ((mask == 4) * 255).astype(np.uint8)

        return LT, AT, VAT, bone


    @staticmethod
    def label_masks(LT, AT, VAT, bone, automatic=False):
        # ensure LT is numpy array
        assert isinstance(LT, np.ndarray), f"LT is not numpy array. Type: {type(LT)}"

        mask = np.zeros(LT.shape)
        mask[AT == 255] = 2
        mask[VAT == 255] = 3
        mask[LT == 255] = 1
        if not automatic:
            mask[bone == 255] = 4

        return mask

    @staticmethod
    def fetch_png_train(dcm_fp, use_fixed=False, use_automatic=False):
        if use_fixed:
            add_fixed = '_fixed'
        else:
            add_fixed = ''
        LT_fp = dcm_fp.replace('/dcm', f'/LT{add_fixed}').replace('.dcm', '.png')
        AT_fp = dcm_fp.replace('/dcm', f'/AT{add_fixed}').replace('.dcm', '.png')
        VAT_fp = dcm_fp.replace('/dcm', f'/VAT{add_fixed}').replace('.dcm', '.png')
        bone_fp = dcm_fp.replace('/dcm', f'/bone{add_fixed}').replace('.dcm', '.png')
        dcm = read_file(dcm_fp, force=True)
        dcm.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
        dcm = dcm.pixel_array
        dcm = normalize_image_uint8(dcm)

        l, w = dcm.shape

        AT = Image.open(AT_fp)
        AT = np.array(AT)

        VAT = Image.open(VAT_fp)
        VAT = np.array(VAT)

        LT = Image.open(LT_fp)
        LT = np.array(LT)

        bone = Image.open(bone_fp)
        bone = np.array(bone)

        mask = ConvertMachann.label_masks(LT, AT, VAT, bone, automatic=use_automatic)
        mask = mask[..., None]

        return dcm, mask

    @staticmethod
    def fetch_png_train_bone(dcm_fp, bone_data_type='bone'):
        assert bone_data_type in ['bone', 'bone_refined', 'bone_filled']
        bone_fp = dcm_fp.replace('/dcm', f'/{bone_data_type}').replace('.dcm', '.png')
        dcm = read_file(dcm_fp).pixel_array
        dcm = normalize_image_uint8(dcm)

        bone = Image.open(bone_fp)
        bone = np.array(bone)

        bone[bone == 255] = 1
        bone = bone * 1

        return dcm, bone

    @staticmethod
    def to_nnUNet_raw(renamed_subject_path, output_folder, force_recompute=False, for_training=False):
        # get metadata
        sid = path.basename(renamed_subject_path)
        dcm, _ = ParseOriginalMachann.get_subject_dcm(renamed_subject_path, for_training=for_training)
        #gender_key = ParseOriginalMachann.get_sid_gender(dcm)
        #gender = ParseOriginalMachann.map_gender(gender_key)
        gender = DirectoryHandler.get_gender_from_subject_path(renamed_subject_path)

        dcm_paths = ConvertMachann.fetch_filedict(renamed_subject_path, for_training=for_training)
        if len(dcm_paths) == 0:
            log_print(f"Could not find any dcm files in {renamed_subject_path}")
            return False
        total_dcms = len(dcm_paths)
        identifier_cds = [str(i).zfill(5) for i in range(total_dcms)]

        nnunet_subject_path = path.join(output_folder, gender, sid)
        subject_exists = check_create_folders(nnunet_subject_path, option='exists')

        if subject_exists and not force_recompute:
            log_print(f"Subject {gender}/{sid} exists in nnUNet_raw. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Subject {gender}/{sid} exists. Force recomputing.")
            mapping = dict()
            mapping_path = DirectoryHandler.get_mapping_path(nnunet_subject_path) # path.join(output_folder, "mapping.json")
            # create subject folder in sorted folder
            check_create_folders(nnunet_subject_path, option='create')
            imagestr = path.join(nnunet_subject_path, "imagesTr")
            check_create_folders(imagestr, option='create')

            for idx in range(total_dcms):
                dcm_path = dcm_paths[idx]
                dcm = ConvertMachann.fetch_png(dcm_path)
                dcm_filename = f"machann_{identifier_cds[idx]}_0000.png"
                cv2.imwrite(path.join(imagestr, dcm_filename), dcm)
                mapping[f"machann_{identifier_cds[idx]}"] = dcm_path

            dump_files(
                content=mapping,
                filename=mapping_path
            )

            generate_dataset_json(
                output_folder=nnunet_subject_path,
                channel_names={0: 'MRI'},
                labels={'background': 0, 'LT': 1, 'AT': 2, 'VAT': 3},
                num_training_cases=total_dcms,
                file_ending='.png',
                dataset_name='machann',
                description='A dataset of unlabeled MRI images from machann/renamed',
                overwrite_image_reader_writer='Hit2DIO'
            )
        return True

    @staticmethod
    def from_nnUNet_raw(nnunet_subject_path, output_folder, gender, force_recompute=False):
        # get metadata
        sid = path.basename(nnunet_subject_path)

        segmented_subject_path = path.join(output_folder, gender, sid)
        subject_exists = check_create_folders(segmented_subject_path, option='exists')

        if subject_exists and not force_recompute:
            log_print(f"Subject {gender}/{sid} exists in gender/sid. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Subject {gender}/{sid} exists. Force recomputing.")
            # labels
            labels_filelist = glob(path.join(nnunet_subject_path, 'labelsTr_predicted', '*.png'))
            # mapping file
            mapping_path = DirectoryHandler.get_mapping_path(nnunet_subject_path)
            with open(mapping_path, 'r') as f:
                mapping = json.load(f)
            for fp in labels_filelist:
                filename = path.basename(fp)
                mask = np.array(Image.open(fp))

                mapping_key = filename.split('.')[0]
                dcm_file = mapping[mapping_key]

                source_filename = path.basename(dcm_file).split('.')[0]
                out_filename = source_filename.zfill(5) + '.png'

                LT_dir = path.join(segmented_subject_path, 'LT')
                AT_dir = path.join(segmented_subject_path, 'AT')
                VAT_dir = path.join(segmented_subject_path, 'VAT')
                ALL_dir = path.join(segmented_subject_path, 'ALL')
                dcm_dir = path.join(segmented_subject_path, 'dcm')
                check_create_folders(LT_dir, option='create')
                check_create_folders(AT_dir, option='create')
                check_create_folders(VAT_dir, option='create')
                check_create_folders(ALL_dir, option='create')
                check_create_folders(dcm_dir, option='create')

                LT_fp = path.join(segmented_subject_path, 'LT', out_filename)
                AT_fp = path.join(segmented_subject_path, 'AT', out_filename)
                VAT_fp = path.join(segmented_subject_path, 'VAT', out_filename)
                ALL_fp = path.join(segmented_subject_path, 'ALL', out_filename)

                LT, AT, VAT, ALL = ConvertMachann.invert_mask(mask)

                cv2.imwrite(LT_fp, LT.astype(np.uint8))
                cv2.imwrite(AT_fp, AT.astype(np.uint8))
                cv2.imwrite(VAT_fp, VAT.astype(np.uint8))
                cv2.imwrite(ALL_fp, ALL.astype(np.uint8))

                # copy dcm_file to dcm_dir
                os.system(f'cp {dcm_file} {dcm_dir}')
                dcm_file_copied = os.path.join(dcm_dir, os.path.basename(dcm_file))
                new_dcm_filename = os.path.join(dcm_dir, out_filename.split('.')[0] + '.dcm')
                os.system(f'mv {dcm_file_copied} {new_dcm_filename}')

    @staticmethod
    def from_nnUNet_raw_train(nnunet_subject_path, output_folder, gender, force_recompute=False):
        # get metadata
        sid = path.basename(nnunet_subject_path)

        segmented_subject_path = path.join(output_folder, gender, sid)
        subject_exists = check_create_folders(segmented_subject_path, option='exists')

        if subject_exists and not force_recompute:
            log_print(f"Subject {gender}/{sid} exists in gender/sid. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Subject {gender}/{sid} exists. Force recomputing.")
            # labels
            labels_filelist = glob(path.join(nnunet_subject_path, 'labelsTr_predicted_all', '*.png'))
            # mapping file
            mapping_path = DirectoryHandler.get_mapping_path(nnunet_subject_path)
            with open(mapping_path, 'r') as f:
                mapping = json.load(f)
            for fp in labels_filelist:
                filename = path.basename(fp)
                mask = np.array(Image.open(fp))

                mapping_key = filename.split('.')[0]
                dcm_file = mapping[mapping_key]

                source_filename = path.basename(dcm_file).split('.')[0]
                out_filename = source_filename.zfill(5) + '.png'

                LT_dir = path.join(segmented_subject_path, 'LT')
                AT_dir = path.join(segmented_subject_path, 'AT')
                VAT_dir = path.join(segmented_subject_path, 'VAT')
                ALL_dir = path.join(segmented_subject_path, 'ALL')
                bone_dir = path.join(segmented_subject_path, 'bone')
                dcm_dir = path.join(segmented_subject_path, 'dcm')
                check_create_folders(LT_dir, option='create')
                check_create_folders(AT_dir, option='create')
                check_create_folders(VAT_dir, option='create')
                check_create_folders(ALL_dir, option='create')
                check_create_folders(dcm_dir, option='create')
                check_create_folders(bone_dir, option='create')

                LT_fp = path.join(segmented_subject_path, 'LT', out_filename)
                AT_fp = path.join(segmented_subject_path, 'AT', out_filename)
                VAT_fp = path.join(segmented_subject_path, 'VAT', out_filename)
                ALL_fp = path.join(segmented_subject_path, 'ALL', out_filename)
                bone_fp = path.join(segmented_subject_path, 'bone', out_filename)

                LT, AT, VAT, ALL, bone = ConvertMachann.invert_mask(mask, all=True)

                cv2.imwrite(LT_fp, LT.astype(np.uint8))
                cv2.imwrite(AT_fp, AT.astype(np.uint8))
                cv2.imwrite(VAT_fp, VAT.astype(np.uint8))
                cv2.imwrite(ALL_fp, ALL.astype(np.uint8))
                cv2.imwrite(bone_fp, bone.astype(np.uint8))

                # copy dcm_file to dcm_dir
                os.system(f'cp {dcm_file} {dcm_dir}')
                dcm_file_copied = os.path.join(dcm_dir, os.path.basename(dcm_file))
                new_dcm_filename = os.path.join(dcm_dir, out_filename.split('.')[0] + '.dcm')
                os.system(f'mv {dcm_file_copied} {new_dcm_filename}')

    @staticmethod
    def from_nnUNet_raw_bone(nnunet_subject_path, output_folder, gender, force_recompute=False):
        # get metadata
        sid = path.basename(nnunet_subject_path)

        segmented_subject_path = path.join(output_folder, gender, sid, 'bone')
        subject_exists = check_create_folders(segmented_subject_path, option='exists')

        if subject_exists and not force_recompute:
            log_print(f"Subject {gender}/{sid} exists in gender/sid/bone. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Subject {gender}/{sid} exists. Force recomputing.")
            # delete existing files in bone folder
            os.system(f'rm -rf {segmented_subject_path}/*')
            # labels
            labels_filelist = glob(path.join(nnunet_subject_path, 'labelsTr_predicted_bone', '*.png'))
            # mapping file
            mapping_path = DirectoryHandler.get_mapping_path(nnunet_subject_path)
            with open(mapping_path, 'r') as f:
                mapping = json.load(f)
            for fp in labels_filelist:
                filename = path.basename(fp)
                mask = np.array(Image.open(fp))

                mapping_key = filename.split('.')[0]
                dcm_file = mapping[mapping_key]

                source_filename = path.basename(dcm_file).split('.')[0]
                out_filename = source_filename.zfill(5) + '.png'

                bone_dir = path.join(segmented_subject_path)
                check_create_folders(bone_dir, option='create')

                bone_fp = path.join(segmented_subject_path, out_filename)
                bone = ConvertMachann.invert_mask_bone(mask)
                cv2.imwrite(bone_fp, bone.astype(np.uint8))

    @staticmethod
    def filter_bones(segmented_subject_path):
        sid = path.basename(segmented_subject_path)
        mri_labels_json = path.join(segmented_subject_path, 'mri_labels.json')
        mri_labels_png = path.join(segmented_subject_path, 'mri_labels.png')
        mri_labels_json_exist = check_create_folders(mri_labels_json, option='check')
        if not mri_labels_json_exist:
            log_print(f"MRI labels json for subject {sid} does not exist. Wont filter.")
            return
        else:
            # read json
            with open(mri_labels_json, 'r') as f:
                mri_labels = json.load(f)
            for ALL_path, label in mri_labels.items():
                if label not in ['calf', 'thigh', 'hips', 'head', 'arm', 'shoulder']:
                    # get im size
                    im = cv2.imread(ALL_path, cv2.IMREAD_UNCHANGED)
                    im_size = im.shape
                    bone_im_path = ALL_path.replace('ALL', 'bone')
                    # replace with a blank image
                    blank_im = np.zeros(im_size, dtype=np.uint8)
                    # save as png with a single channel
                    cv2.imwrite(bone_im_path, blank_im)

    @staticmethod
    def filter_skull_from_bone_masks(segmented_subject_path):
        sid = path.basename(segmented_subject_path)
        mri_labels_json = path.join(segmented_subject_path, 'mri_labels.json')
        mri_labels_png = path.join(segmented_subject_path, 'mri_labels.png')
        mri_labels_json_exist = check_create_folders(mri_labels_json, option='check')
        #TODO: check if inplace operations have been done already
        if not mri_labels_json_exist:
            log_print(f"MRI labels json for subject {sid} does not exist. Wont filter.")
            return
        else:
            # read json
            with open(mri_labels_json, 'r') as f:
                mri_labels = json.load(f)
            for ALL_path, label in mri_labels.items():
                if label in ['head', 'arm']:
                    # get im size
                    im = cv2.imread(ALL_path, cv2.IMREAD_UNCHANGED)
                    if np.array(im).sum() == 0:
                        continue
                    bone_im_path = ALL_path.replace('ALL', 'bone')
                    # replace with new mask
                    im_no_skull = ConvertMachann.remove_skull(bone_im_path)
                    cv2.imwrite(bone_im_path, im_no_skull)


    @staticmethod
    def remove_skull(im_path):
        masks = ConvertMachann.get_masks_from_connected_components(im_path)
        if not masks:
            return np.zeros((192, 256))
        i_min, i_max = ConvertMachann.get_mask_idx_that_correspond_to_arms(masks)
        new_bone_mask = ConvertMachann.get_new_bone_mask_from_arm_masks(masks, i_min, i_max)
        return new_bone_mask


    @staticmethod
    def get_masks_from_connected_components(im_path):
        masks = {}
        im = cv2.imread(im_path, cv2.IMREAD_UNCHANGED)
        ret, labels = cv2.connectedComponents(im)
        if ret <= 1:
            return {}
        for i in range(1, ret):
            mask = labels == i
            mask = np.array(mask * i)
            coords = np.argwhere(mask)
            masks[i] = {
                'mask': mask,
                'coords': coords,
            }
        # plot im
        #cv2.imshow('im', im)
        return masks


    @staticmethod
    def get_mask_idx_that_correspond_to_arms(masks: dict):
        x_min = masks[1]['coords'][:, 0].min()
        i_min = 1
        x_max = masks[1]['coords'][:, 0].max()
        i_max = 1

        for i, label in masks.items():
            new_min = label['coords'][:, 1].min()
            if new_min < x_min:
                x_min = new_min
                i_min = i
            new_max = label['coords'][:, 1].max()
            if new_max > x_max:
                x_max = new_max
                i_max = i
        # check if i_max mask is in the center of image
        mask_span = (masks[i_max]['coords'][:, 1].max() - masks[i_max]['coords'][:, 1].min()) / 2
        mask_center = masks[i_max]['coords'][:, 1].min() + mask_span
        im_center = 256 / 2
        im_center_range = (im_center - 25, im_center + 25)
        if mask_center > im_center_range[0] and mask_center < im_center_range[1]:
            # probably skull. zero it out
            masks[i_max]['mask'] = np.zeros_like(masks[i_max]['mask'])
        return i_min, i_max

    @staticmethod
    def get_new_bone_mask_from_arm_masks(masks: dict, i_min: int, i_max: int):
        mask = masks[i_min]['mask'] + masks[i_max]['mask']
        mask = mask > 0
        mask = mask.astype(np.uint8)
        mask = mask * 255
        return mask

    @staticmethod
    def invert_mask(mask, all=None):
        LT = (mask == 1) * 255
        AT = (mask == 2) * 255
        VAT = (mask == 3) * 255
        # we take union of LT, AT, and VAT to creat ALL
        ALL = np.maximum(np.maximum(LT, AT), VAT)
        if all:
            bone = (mask == 4) * 255
            ALL = np.maximum(np.maximum(np.maximum(LT, AT), VAT), bone)
            return LT, AT, VAT, ALL, bone
        return LT, AT, VAT, ALL

    @staticmethod
    def invert_mask_bone(mask):
        bone = (mask == 1) * 255
        return bone

    @staticmethod
    def filter_VAT(segmented_subject_path):
        sid = path.basename(segmented_subject_path)
        mri_labels_json = path.join(segmented_subject_path, 'mri_labels.json')
        mri_labels_json_exist = check_create_folders(mri_labels_json, option='check')
        if not mri_labels_json_exist:
            log_print(f"MRI labels json for subject {sid} does not exist. Wont filter VAT.")
            return
        else:
            # read json
            with open(mri_labels_json, 'r') as f:
                mri_labels = json.load(f)
            for ALL_path, label in mri_labels.items():
                if label in ['calf', 'foot', 'hand', 'head', 'arm']:
                    # get im size
                    im = cv2.imread(ALL_path, cv2.IMREAD_UNCHANGED)
                    im_size = im.shape
                    VAT_im_path = ALL_path.replace('ALL', 'VAT')
                    # replace with a blank image
                    blank_im = np.zeros(im_size, dtype=np.uint8)
                    # save as png with a single channel
                    cv2.imwrite(VAT_im_path, blank_im)


if __name__ == '__main__':
    from core.utils.io import parse_config
    config_file = '../config.yaml'
    config = parse_config(config_file)
    label_machann = ConvertMachann(config)
    filedict = label_machann.dcm_paths
    print(filedict)
    label_machann.to_nnUNet_raw()