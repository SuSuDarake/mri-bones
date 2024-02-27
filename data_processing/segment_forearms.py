# read forearms
import os
import time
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
from core.helper.segmentation import get_predictor
import matplotlib.pyplot as plt
from core.convert import ConvertMachann

def get_im_idx_from_path(f_path):
    #return int(os.path.basename(f_path).split('.')[0].lstrip('0'))
    return int(os.path.basename(f_path).split('_')[-1].split('.')[0].lstrip('0'))

def get_forearm_idxs(subject_path):
    ALL_fps = glob(os.path.join(subject_path, 'ALL', '*.png'))
    ALL_fps.sort()
    s_idx = 30
    e_idx = 75
    # heuristic: ims with > 2 connected components b/w s_idx and e_idx are forearms if no lungs
    possible_forearms_fps = ALL_fps[s_idx:e_idx]
    forearms_fps = []
    for im_path in possible_forearms_fps:
        lung_path = im_path.replace('/ALL/', '/Lung/')
        lung_mask = cv2.imread(lung_path, cv2.IMREAD_GRAYSCALE)
        ALL_mask = cv2.imread(im_path, cv2.IMREAD_GRAYSCALE)
        nb_blobs, labels, stats, centroids = cv2.connectedComponentsWithStats(ALL_mask.astype('uint8'),
                                                                              connectivity=4)
        # remove background statistic
        nb_blobs -= 1

        if nb_blobs > 2:
            if not np.sum(lung_mask/255) > 1000:
                forearms_fps.append(im_path)
    new_s_idx = get_im_idx_from_path(forearms_fps[0])
    new_e_idx = get_im_idx_from_path(forearms_fps[-1])
    return new_s_idx, new_e_idx

def read_forearms(subject_path):
    s_idx, e_idx = get_forearm_idxs(subject_path)
    idx_start = s_idx
    idx_end = e_idx
    forearm_png_paths = glob(os.path.join(subject_path, 'png', '*.png'))
    forearm_png_paths.sort()
    return forearm_png_paths[idx_start:idx_end]

def get_trunk_mask_array(forearm_png_paths):
    kernel = np.ones((3, 3), np.uint8)
    trunk_mask_arr = []
    for png_path in forearm_png_paths:
        ALL_path = png_path.replace('/png/', '/ALL/')
        ALL_mask = cv2.imread(ALL_path, cv2.IMREAD_GRAYSCALE)
        ALL_mask_eroded = cv2.erode(ALL_mask, kernel, iterations=1)
        # connected components
        nb_blobs, labels, stats, centroids = cv2.connectedComponentsWithStats(ALL_mask.astype('uint8'),
                                                                              connectivity=4)
        # if no empty, nothing to be done
        assert nb_blobs >= 1, f"forearms area must have multiple blobs. Check {ALL_path}"

        # remove background statistics
        stats = stats[1:]
        nb_blobs -= 1
        sizes = stats[:, -1]
        max_size = np.max(sizes)

        trunk_mask = np.zeros(ALL_mask.shape)
        for blob in range(nb_blobs):
            if max_size == sizes[blob]:
                max_component_id = blob + 1
            else:
                continue

        trunk_mask = (labels == max_component_id) * 255
        trunk_mask_arr.append(trunk_mask)
    return trunk_mask_arr


def normalize_image_uint8(img):
    min_val = np.min(img)
    max_val = np.max(img)
    span = max_val - min_val
    if span == 0:
        span = 1
    return ((img.astype(float) - min_val) / span * 255).astype('uint8')

def get_forearm_only_ims(forearm_png_paths, trunk_mask_arr):
    save_folder_path = os.path.dirname(forearm_png_paths[0]).replace('/png', '/png_forearm_only')
    os.makedirs(save_folder_path, exist_ok=True)
    identifier_cds = [str(i).zfill(5) for i in range(len(forearm_png_paths))]
    for idx, png_path in enumerate(forearm_png_paths):
        dcm_path = png_path.replace('/png/', '/dcm/').replace('.png', '.dcm')
        dcm = read_file(dcm_path).pixel_array
        trunk_mask = trunk_mask_arr[idx] == 255
        dcm[trunk_mask] = 0
        png_forearms_only_normalized = normalize_image_uint8(dcm)
        dcm_filename = f"machann_{identifier_cds[idx]}_0000.png"
        save_str = os.path.join(save_folder_path, dcm_filename)
        cv2.imwrite(save_str , png_forearms_only_normalized)


def overlay_masks_on_dcm(dcm_array, mask_array, predictions_path=None):
    num = len(dcm_array)
    assert len(dcm_array) == len(mask_array)
    for i in tqdm(range(num)):
        im = mask_array[i]

        #if im.su
        im = Image.fromarray(im)

        sample = Image.fromarray(dcm_array[i])

        im.paste(sample, (0, 0), sample)

        comp_savepath = os.path.join(predictions_path, 'output_overlayed')
        os.makedirs(comp_savepath, exist_ok=True)
        im.save(os.path.join(comp_savepath, str(i).zfill(5) + '.png'))

def get_bone_mask_array(path):
    bone_folder_path = os.path.join(path, 'predictions_forearm_only', 'output')
    bone_paths = glob(os.path.join(bone_folder_path, '*'))
    bone_paths.sort()
    bone_masks_array = []
    for p in bone_paths:
        bone_mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        bone_masks_array.append(bone_mask)
    return bone_masks_array

def get_dcm_array(path):
    dcm_folder_path = os.path.join(path, 'png_forearm_only')
    dcm_paths = glob(os.path.join(dcm_folder_path, '*'))
    dcm_paths.sort()
    dcm_array = []
    for p in dcm_paths:
        dcm = cv2.imread(p)
        dcm_array.append(dcm)
    return dcm_array

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('--device', type=str, default='cuda')


    config_file = './config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    # get all subject paths
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root'])
    pbar = tqdm(all_subject_fps, total=len(all_subject_fps))
    for subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(subject_path)
        if (args.sid != '-1' and args.sid != sid) or sid in config['special_case_list']:
            if sid in config['special_case_list'] and not (args.sid != '-1' and args.sid != sid):
                print(f"Skipping {sid} due to special case.")
            continue

        # read forearm images
        forearm_png_paths = read_forearms(subject_path)

        # use ALL masks to detect the trunk blob (biggest component)
        trunk_mask_array = get_trunk_mask_array(forearm_png_paths)

        # use the above mask to mask the original dcm; set it to black
        get_forearm_only_ims(forearm_png_paths, trunk_mask_array)

        # infer again
        # get nnunet predictor
        predictor = get_predictor(
            nnUNet_results_path=config['nnUNet_results'],
            device=torch.device(args.device),
            data_type='all'
        )
        forearm_only_images_path = os.path.join(subject_path, 'png_forearm_only')
        assert os.path.exists(forearm_only_images_path)
        labels_path = forearm_only_images_path.replace('png_forearm_only', 'predictions_forearm_only')
        os.makedirs(labels_path, exist_ok=True)

        if not len(glob(os.path.join(labels_path, '*.png'))) > 2:
            predictor.predict_from_files(list_of_lists_or_source_folder=forearm_only_images_path,
                                         output_folder_or_list_of_truncated_output_files=labels_path,
                                         save_probabilities=False,
                                         overwrite=True,
                                         folder_with_segs_from_prev_stage=None,
                                         num_parts=1,
                                         part_id=0)

        # convert nnunet_raw predictions to valid masks
        labels_filelist = glob(os.path.join(labels_path, '*.png'))
        final_path = os.path.join(labels_path, 'output')
        os.makedirs(final_path, exist_ok=True)

        for fp in labels_filelist:
            filename = os.path.basename(fp)
            mask = np.array(Image.open(fp))
            LT, AT, VAT, ALL, bone = ConvertMachann.invert_mask(mask, all=True)
            bone_fp = os.path.join(final_path, filename)
            cv2.imwrite(bone_fp, bone.astype(np.uint8))

        bone_mask_array = get_bone_mask_array(subject_path)
        dcm_array = get_dcm_array(subject_path)

        overlay_masks_on_dcm(dcm_array, bone_mask_array, labels_path)


def idea():
    pass
    # For all cases
        # count componentns on ALL
        # if 3
            # run one prediction by removing the small ones -> improved hip prediction?
            # run one prediction by removing the big one -> improved arms

        # merge predictions into final candidate

    # -> generate pdf

    # select good examples / or remove bad cases to retrain




