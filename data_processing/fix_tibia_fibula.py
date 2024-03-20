import os
import argparse
import torch
import numpy as np
from tqdm import tqdm
from glob import glob
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
import cv2
import json
from PIL import Image
from pydicom.filereader import read_file
import matplotlib.pyplot as plt
from segment_forearms import get_forearm_dirs, get_num_ims, mask2img

def fix_tibiafibula_labels(subject_path, forearm_pred_filelist, sid_good_ims):
    forearm_pred_dir = os.path.dirname(forearm_pred_filelist[0])
    radius_ulna_dir = os.path.join(subject_path, 'Radius-Ulna')
    for idx in sid_good_ims:
        im_name = 'mri_slice_png_' + str(idx).zfill(5) + '.png'
        forearm_only_pred_im_name = 'machann_' + str(idx).zfill(5) + '.png'

        forearm_only_pred_path = os.path.join(forearm_pred_dir, forearm_only_pred_im_name)
        forearm_pred = np.asarray(Image.open(forearm_only_pred_path))

        radius_ulna_fixed_mask = (forearm_pred == 7)
        radius_ulna_fixed = radius_ulna_fixed_mask * 255
        # TODO: i also need to update all other masks by masking them zero if tibia-fibula is true
        AT_dir = os.path.join(subject_path, 'AT', im_name)
        if not os.path.exists(AT_dir):
            im_name = 'mri_slice_dicom_' + str(idx).zfill(5) + '.png'
            AT_dir = os.path.join(subject_path, 'AT', im_name)
        AT = np.asarray(Image.open(AT_dir))
        AT = ((AT == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(AT_dir, AT)

        LT_dir = os.path.join(subject_path, 'LT', im_name)
        LT = np.asarray(Image.open(LT_dir))
        LT = ((LT == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(LT_dir, LT)

        VAT_dir = os.path.join(subject_path, 'VAT', im_name)
        VAT = np.asarray(Image.open(VAT_dir))
        VAT = ((VAT == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(VAT_dir, VAT)

        Lung_dir = os.path.join(subject_path, 'Lung', im_name)
        Lung = np.asarray(Image.open(Lung_dir))
        Lung = ((Lung == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(Lung_dir, Lung)

        Femur_dir = os.path.join(subject_path, 'Femur', im_name)
        Femur = np.asarray(Image.open(Femur_dir))
        Femur = ((Femur == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(Femur_dir, Femur)

        Humerus_dir = os.path.join(subject_path, 'Humerus', im_name)
        Humerus = np.asarray(Image.open(Humerus_dir))
        Humerus = ((Humerus == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(Humerus_dir, Humerus)

        Pelvis_dir = os.path.join(subject_path, 'Pelvis', im_name)
        Pelvis = np.asarray(Image.open(Pelvis_dir))
        Pelvis = ((Pelvis == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(Pelvis_dir, Pelvis)

        Tibia_Fibula_dir = os.path.join(subject_path, 'Radius-Ulna', im_name)
        Tibia_Fibula = np.asarray(Image.open(Tibia_Fibula_dir))
        Tibia_Fibula = ((Tibia_Fibula == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(Tibia_Fibula_dir, Tibia_Fibula)

        Teeth_dir = os.path.join(subject_path, 'Teeth', im_name)
        Teeth = np.asarray(Image.open(Teeth_dir))
        Teeth = ((Teeth == 255) & (radius_ulna_fixed != 255))*255
        cv2.imwrite(Teeth_dir, Teeth)

        radius_ulna_im_path = os.path.join(radius_ulna_dir, im_name)
        cv2.imwrite(radius_ulna_im_path, radius_ulna_fixed)


def create_bone_label(subject_path):
    bone_dir = os.path.join(subject_path, 'bone')
    os.makedirs(bone_dir, exist_ok=True)
    n = len(glob(os.path.join(subject_path, 'ALL', '*.png')))
    for idx in range(n):
        im_name = 'mri_slice_png_' + str(idx).zfill(5) + '.png'

        # TODO: i also need to update all other masks by masking them zero if tibia-fibula is true

        AT_dir = os.path.join(subject_path, 'AT', im_name)
        if not os.path.exists(AT_dir):
            im_name = 'mri_slice_dicom_' + str(idx).zfill(5) + '.png'
            AT_dir = os.path.join(subject_path, 'AT', im_name)

        Femur_dir = os.path.join(subject_path, 'Femur', im_name)
        Femur = np.asarray(Image.open(Femur_dir))
        #Femur = (Femur == 255) *255
        #cv2.imwrite(Femur_dir, Femur)

        Humerus_dir = os.path.join(subject_path, 'Humerus', im_name)
        Humerus = np.asarray(Image.open(Humerus_dir))
        #Humerus = (Humerus == 255) *255
        #cv2.imwrite(Humerus_dir, Humerus)

        Pelvis_dir = os.path.join(subject_path, 'Pelvis', im_name)
        Pelvis = np.asarray(Image.open(Pelvis_dir))
        #Pelvis = (Pelvis == 255)*255
        cv2.imwrite(Pelvis_dir, Pelvis)

        Tibia_Fibula_dir = os.path.join(subject_path, 'Tibia-Fibula', im_name)
        Tibia_Fibula = np.asarray(Image.open(Tibia_Fibula_dir))
        #Tibia_Fibula = (Tibia_Fibula == 255) *255

        Radius_Ulna_dir = os.path.join(subject_path, 'Radius-Ulna', im_name)
        Radius_Ulna = np.asarray(Image.open(Radius_Ulna_dir))
        #Radius_Ulna = (Radius_Ulna == 255) *255

        merged = ((Femur == 255) | (Humerus == 255) | (Pelvis == 255) | (Tibia_Fibula == 255) | (Radius_Ulna == 255)) * 255

        bone_path = os.path.join(bone_dir, im_name)
        cv2.imwrite(bone_path, merged)


def recompute_colored_masks(subject_path):
    NUM_IMS = get_num_ims(subject_path)
    folders = {'AT', 'LT', 'VAT', 'Lung', 'Femur', 'Humerus', 'Pelvis', 'Radius-Ulna', 'Teeth', 'Tibia-Fibula'}
    colored_mask_new_dir = os.path.join(subject_path, 'colored_masks_forearm_fixed')
    os.makedirs(colored_mask_new_dir, exist_ok=True)
    for idx in range(NUM_IMS):
        im_name = 'mri_slice_png_' + str(idx).zfill(5) + '.png'
        if not os.path.exists(os.path.join(subject_path, 'AT', im_name)):
            im_name = 'mri_slice_dicom_' + str(idx).zfill(5) + '.png'
        AT = (np.asarray(Image.open(os.path.join(subject_path, 'AT', im_name))) == 255) * label_mapping['AT']['Pixel']
        LT = (np.asarray(Image.open(os.path.join(subject_path, 'LT', im_name))) == 255) * label_mapping['LT']['Pixel']
        VAT = (np.asarray(Image.open(os.path.join(subject_path, 'VAT', im_name))) == 255) * label_mapping['VAT']['Pixel']

        Lung = (np.asarray(Image.open(os.path.join(subject_path, 'Lung', im_name))) == 255) * label_mapping['Lung']['Pixel']
        Femur = (np.asarray(Image.open(os.path.join(subject_path, 'Femur', im_name))) == 255) * label_mapping['Femur']['Pixel']
        Humerus = (np.asarray(Image.open(os.path.join(subject_path, 'Humerus', im_name))) == 255) * label_mapping['Humerus']['Pixel']

        Pelvis = (np.asarray(Image.open(os.path.join(subject_path, 'Pelvis', im_name))) == 255) * label_mapping['Pelvis']['Pixel']
        Radius_Ulna = (np.asarray(Image.open(os.path.join(subject_path, 'Radius-Ulna', im_name))) == 255) * label_mapping['Radius-Ulna']['Pixel']
        Teeth = (np.asarray(Image.open(os.path.join(subject_path, 'Teeth', im_name))) == 255) * label_mapping['Teeth']['Pixel']

        Tibia_Fibula = (np.asarray(Image.open(os.path.join(subject_path, 'Tibia-Fibula', im_name))) == 255) * label_mapping['Tibia-Fibula']['Pixel']

        merged = AT + LT + VAT + Lung + Femur + Humerus + Pelvis + Radius_Ulna + Teeth + Tibia_Fibula
        colored_merged_mask = Image.fromarray((mask2img(merged, palette) * 255).astype(np.uint8))

        fn = os.path.join(colored_mask_new_dir, im_name)
        colored_merged_mask.save(fn)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('--device', type=str, default='cuda')


    config_file = './config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    with open('tibula-fibula-forearm-list.json','r') as file:
        forearm_good_ims = json.load(file)

    # palette
    with open(config['palette_color'],'r') as file:
        label_mapping = json.load(file)
    palette = {0: (0.0, 0.0, 0.0)}
    for key in label_mapping.keys():
        palette[label_mapping[key]['Pixel']] = tuple(label_mapping[key]['value'])

    # get all subject paths
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root_mpi'])
    pbar = tqdm(all_subject_fps, total=len(all_subject_fps))
    for subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(subject_path)
        if (args.sid != '-1' and args.sid != sid) or sid in config['special_case_list']:
            if sid in config['special_case_list'] and not (args.sid != '-1' and args.sid != sid):
                print(f"Skipping {sid} due to special case.")
            continue
        create_bone_label(subject_path)
        continue
        forearm_fix_paths = get_forearm_dirs(subject_path)
        forearm_prediction_path = forearm_fix_paths['forearm_only_predictions_dir']
        forearm_pred_filelist = glob(os.path.join(forearm_prediction_path, '*.png'))
        sid_good_ims = forearm_good_ims[sid]
        if len(sid_good_ims) == 0:
            print(f"No ims to be fixed for {sid}. Skipping.")
            continue
        merged_mask_arr = fix_tibiafibula_labels(subject_path,forearm_pred_filelist, sid_good_ims)
        recompute_colored_masks(subject_path)



