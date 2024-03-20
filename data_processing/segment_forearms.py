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
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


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
    count_lung_seq = 0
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
                if count_lung_seq > 3:
                    break
                forearms_fps.append(im_path)
            if np.sum(lung_mask / 255) > 1000:
                count_lung_seq += 1

    new_s_idx = get_im_idx_from_path(forearms_fps[0])
    new_e_idx = get_im_idx_from_path(forearms_fps[-1])
    return new_s_idx, new_e_idx

def read_forearms(subject_path):
    s_idx, e_idx = get_forearm_idxs(subject_path)
    idx_start = s_idx
    idx_end = e_idx
    forearm_png_paths = glob(os.path.join(subject_path, 'png', '*.png'))
    forearm_png_paths.sort()
    return forearm_png_paths[idx_start:idx_end+1], idx_start, idx_end

def get_trunk_and_forearm_mask_array(forearm_png_paths):
    kernel = np.ones((3, 3), np.uint8)
    trunk_mask_arr = []
    forearm_mask_arr = []
    for png_path in forearm_png_paths:
        #print(png_path)
        ALL_path = png_path.replace('/png/', '/ALL/')
        ALL_mask = cv2.imread(ALL_path, cv2.IMREAD_GRAYSCALE)
        #ALL_mask_eroded = cv2.erode(ALL_mask, kernel, iterations=3)
        # connected components
        nb_blobs, labels, stats, centroids = cv2.connectedComponentsWithStats(ALL_mask.astype('uint8'),
                                                                              connectivity=4)
        # if no empty, nothing to be done
        assert nb_blobs >= 1, f"forearms area must have multiple blobs. Check {ALL_path}"

        # remove background statistics
        stats = stats[1:]
        nb_blobs -= 1
        sizes = stats[:, -1]

        if len(sizes) < 3:
            trunk_mask = (labels == top_3_blobs[-1] + 1) * 255
            onearm_mask = (labels == top_3_blobs[0] + 1) * 255
            forearm_mask = ((ALL_mask == 255) & (onearm_mask == 255)) * 255
        else:
            top_3_blobs = np.argsort(sizes)[-3:]
            trunk_mask = (labels == top_3_blobs[2] + 1) * 255

            # forearm mask
            # 1st forearm mask
            forearm_mask1 = (labels == top_3_blobs[1] + 1)
            # 2nd forearm mask
            forearm_mask2 = (labels == top_3_blobs[0] + 1)
            forearm_mask = (forearm_mask1 | forearm_mask2) * 255
        trunk_mask_arr.append(trunk_mask)
        forearm_mask_arr.append(forearm_mask)
        #Image.fromarray((forearm_mask).astype(np.uint8)).show()

    return trunk_mask_arr, forearm_mask_arr


def normalize_image_uint8(img):
    min_val = np.min(img)
    max_val = np.max(img)
    span = max_val - min_val
    if span == 0:
        span = 1
    return ((img.astype(float) - min_val) / span * 255).astype('uint8')

def get_forearm_only_ims(forearm_png_paths, trunk_mask_arr, idx_start, idx_end, forearm_fix_paths, NUM_IMS, IM_SIZE):
    save_folder_path = forearm_fix_paths['forearm_only_pngs_dir']
    os.makedirs(save_folder_path, exist_ok=True)
    save_folder_path_forearm_binary = forearm_fix_paths['forearm_only_pngs_dir'].replace('forearm_only_pngs','forearm_binary_mask')
    os.makedirs(save_folder_path_forearm_binary, exist_ok=True)
    c = 0
    for idx in range(NUM_IMS):
    #for idx, png_path in enumerate(forearm_png_paths):
        dcm_filename = f"machann_{str(idx).zfill(5)}_0000.png"
        save_str = os.path.join(save_folder_path, dcm_filename)
        save_str_forearm_binary = os.path.join(save_folder_path_forearm_binary, dcm_filename)
        if idx >= idx_start and idx <= idx_end:
            png_path = forearm_png_paths[c]
            # save png
            dcm_path = png_path.replace('/png/', '/dcm/').replace('.png', '.dcm')
            if 'mri_slice' in dcm_path:
                dcm_path = dcm_path.replace('_png_', '_dicom_')
            dcm = read_file(dcm_path).pixel_array
            trunk_mask = trunk_mask_arr[c] != 255
            dcm[trunk_mask] = 0
            png_forearms_only_normalized = normalize_image_uint8(dcm)
            cv2.imwrite(save_str, png_forearms_only_normalized)
            cv2.imwrite(save_str_forearm_binary, trunk_mask_arr[c])
            c+=1
        else:
            # save empty
            cv2.imwrite(save_str, np.zeros(IM_SIZE))


def get_trunk_only_ims(forearm_png_paths, trunk_mask_arr, idx_start, idx_end, forearm_fix_paths, NUM_IMS, IM_SIZE):
    save_folder_path = forearm_fix_paths['trunk_only_pngs_dir']
    os.makedirs(save_folder_path, exist_ok=True)
    save_folder_path_trunk_binary = forearm_fix_paths['trunk_only_pngs_dir'].replace('trunk_only_pngs', 'trunk_binary_mask')
    os.makedirs(save_folder_path_trunk_binary, exist_ok=True)
    c = 0
    for idx in range(NUM_IMS):
        dcm_filename = f"machann_{str(idx).zfill(5)}_0000.png"
        save_str = os.path.join(save_folder_path, dcm_filename)
        save_str_trunk_binary = os.path.join(save_folder_path_trunk_binary, dcm_filename)
        if idx >= idx_start and idx <= idx_end:
            png_path = forearm_png_paths[c]
            # save png
            dcm_path = png_path.replace('/png/', '/dcm/').replace('.png', '.dcm')
            if 'mri_slice' in dcm_path:
                dcm_path = dcm_path.replace('_png_', '_dicom_')
            dcm = read_file(dcm_path).pixel_array
            trunk_mask = trunk_mask_arr[c] != 255
            dcm[trunk_mask] = 0
            png_forearms_only_normalized = normalize_image_uint8(dcm)
            cv2.imwrite(save_str, png_forearms_only_normalized)
            c+=1
        else:
            # save empty
            cv2.imwrite(save_str, np.zeros(IM_SIZE))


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


def all_same_shape(list_of_arrays):
    return all(np.shape(arr) == np.shape(list_of_arrays[0]) for arr in list_of_arrays)

def get_dcm_array(path):
    dcm_folder_path = os.path.join(path, 'png_forearm_only')
    dcm_paths = glob(os.path.join(dcm_folder_path, '*'))
    dcm_paths.sort()
    dcm_array = []
    for p in dcm_paths:
        dcm = cv2.imread(p)
        dcm_array.append(dcm)
    homogeneous_imsize = all_same_shape(dcm_array)
    return dcm_array, homogeneous_imsize

def get_forearm_dirs(subject_path):
    forearm_dir_path = os.path.join(subject_path, 'forearm_fix')
    forearm_only_pngs_path = os.path.join(forearm_dir_path, 'forearm_only_pngs')
    trunk_only_pngs_path = os.path.join(forearm_dir_path, 'trunk_only_pngs')
    forearm_only_predictions_path = os.path.join(forearm_dir_path, 'forearm_only_predictions')
    trunk_only_predictions_path = os.path.join(forearm_dir_path, 'trunk_only_predictions')
    merge_path = os.path.join(forearm_dir_path, 'merged')
    return {
        'forearm_only_pngs_dir': forearm_only_pngs_path,
        'trunk_only_pngs_dir': trunk_only_pngs_path,
        'forearm_only_predictions_dir': forearm_only_predictions_path,
        'trunk_only_predictions_dir': trunk_only_predictions_path,
        'merged_dir': merge_path,
    }

def make_forearm_dirs(subject_path):
    forearm_dir_path = os.path.join(subject_path, 'forearm_fix')
    os.makedirs(forearm_dir_path, exist_ok=True)
    forearm_only_pngs = os.path.join(forearm_dir_path, 'forearm_only_pngs')
    trunk_only_pngs = os.path.join(forearm_dir_path, 'trunk_only_pngs')
    forearm_only_predictions = os.path.join(forearm_dir_path, 'forearm_only_predictions')
    trunk_only_predictions = os.path.join(forearm_dir_path, 'trunk_only_predictions')
    merge_path = os.path.join(forearm_dir_path, 'merged')
    os.makedirs(forearm_only_pngs, exist_ok=True)
    os.makedirs(trunk_only_pngs, exist_ok=True)
    os.makedirs(forearm_only_predictions, exist_ok=True)
    os.makedirs(trunk_only_predictions, exist_ok=True)
    os.makedirs(merge_path, exist_ok=True)


def get_num_ims(subject_path):
    dcm_path = os.path.join(subject_path, 'dcm', '*.dcm')
    n_ims = len(glob(dcm_path))
    assert n_ims > 0, f"Number of dcms in {subject_path} cannot be zero."
    return n_ims


def get_im_size(subject_path):
    ALL_path = os.path.join(subject_path, 'ALL', '*.png')
    ALL_masks = glob(ALL_path)
    ALL_masks.sort()
    sample = cv2.imread(ALL_masks[0], cv2.IMREAD_GRAYSCALE)
    return sample.shape


def mask2img(mask, palette):
    # ['black', 'gold', 'blue-grotto' 'chilli-pepper', 'mint-jelly', 'mint-jelly', 'mint-jelly','ivory','light-purple']
    # 8 color palette from here https://colorswall.com/fr/palette/171299
    # background,AT,VAT,LT,lung,teeth,tf,femur,pelvis

    if len(mask.shape) > 2:
        mask = mask[:, :, 0]
    rows = mask.shape[0]
    cols = mask.shape[1]
    image = np.zeros((rows, cols, 3))  # , dtype=np.uint8)

    for j in range(rows):
        for i in range(cols):
            if mask[j, i] > len(
                    palette):  # Si un pixel des labels de test vaut une valeur supérieure à la valeur maximum de l'entrainement, je place à 0 car valeur incertaine, cela a été corrigé dans la génération du dataset
                mask[j, i] = 0

            image[j, i] = palette[mask[j, i]]
    return image

def get_merged_labels(forearm_pred_filelist, trunk_pred_filelist, merge_path, NUM_IMS, save_colored_mask=False):
    forearm_pred_filelist.sort()
    os.makedirs(merge_path.replace('merged', 'trunk_colored_mask'), exist_ok=True)
    os.makedirs(merge_path.replace('merged', 'forearm_colored_mask'), exist_ok=True)
    merged_array = []
    for i in range(NUM_IMS):
        fp_merged = forearm_pred_filelist[i].replace('forearm_only_predictions', 'merged')
        fp_trunk = forearm_pred_filelist[i].replace('forearm_only_predictions', 'trunk_colored_mask')
        fp_forearm = forearm_pred_filelist[i].replace('forearm_only_predictions', 'forearm_colored_mask')
        forearm_pred = np.asarray(Image.open(forearm_pred_filelist[i]))
        trunk_pred = np.asarray(Image.open(trunk_pred_filelist[i]))
        merged = forearm_pred + trunk_pred
        merged_array.append(merged)
        #if (merged.max() > forearm_pred.max()) and (merged.max() > trunk_pred.max()):
        #    print()
        if save_colored_mask:
            colored_merged_mask = Image.fromarray((mask2img(merged, palette) * 255).astype(np.uint8))
            colored_merged_mask.save(fp_merged)
            colored_forearm_mask = Image.fromarray((mask2img(forearm_pred, palette) * 255).astype(np.uint8))
            colored_forearm_mask.save(fp_forearm)
            colored_trunk_mask = Image.fromarray((mask2img(trunk_pred, palette) * 255).astype(np.uint8))
            colored_trunk_mask.save(fp_trunk)
    return merged_array

def overwrite_new_masks(subject_path, merged_mask_arr, idx_start, idx_end, NUM_IMS):

    for idx in range(NUM_IMS):
        labels_present = np.unique(merged_mask_arr[idx])
        label_list = []
        for i in range(len(labels_present)):
            label = labels_present[i]
            for k, v in palette_raw.items():
                if v['Pixel'] == label:
                    mask_type = k
                    label_list.append(mask_type)
        print(label_list)



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('--device', type=str, default='cuda')


    config_file = './config.yaml'
    config = parse_config(config_file)

    # get nnunet predictor
    model_path = os.path.join(config['nnUNet_results'], config['model_path'])
    predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_gpu=True,
            device=torch.device('cuda', 0),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=True
            )
    predictor.initialize_from_trained_model_folder(
        model_path,
        use_folds=(0, ),
        checkpoint_name='checkpoint_final.pth',
    )

    # palette
    with open(config['palette_color'],'r') as file:
        palette = json.load(file)
    data = {0: (0.0, 0.0, 0.0)}
    for key in palette.keys():
        data[palette[key]['Pixel']] = tuple(palette[key]['value'])
    palette = data
    with open(config['palette_color'],'r') as file:
        palette_raw = json.load(file)

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    # get all subject paths
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root_mpi'])
    pbar = tqdm(all_subject_fps, total=len(all_subject_fps))
    for subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(subject_path)
        if (args.sid != '-1' and args.sid != sid) or sid in config['special_case_list']:
            if sid in config['special_case_list'] and not (args.sid != '-1' and args.sid != sid):
                print(f"Skipping {sid} due to special case.")
            continue
        pbar.set_description(f"Processing: {sid}")
        NUM_IMS = get_num_ims(subject_path)
        IM_SIZE = get_im_size(subject_path)

        make_forearm_dirs(subject_path)

        # read forearm images
        forearm_png_paths, idx_start, idx_end = read_forearms(subject_path)

        # list: [forearm_only_pngs_path, trunk_only_pngs_path, forearm_only_predictions_path, trunk_only_predictions_path]
        forearm_fix_paths = get_forearm_dirs(subject_path)

        # use ALL masks to detect the trunk blob (biggest component)
        trunk_mask_array, forearm_mask_arr = get_trunk_and_forearm_mask_array(forearm_png_paths)

        # use the above mask to mask the original dcm; set it to black
        # get forearm only mri pngs
        get_forearm_only_ims(forearm_png_paths, forearm_mask_arr, idx_start, idx_end, forearm_fix_paths, NUM_IMS,
                             IM_SIZE)
        # get trunk only mri pngs
        get_trunk_only_ims(forearm_png_paths, trunk_mask_array, idx_start, idx_end, forearm_fix_paths, NUM_IMS,
                             IM_SIZE)

        # infer on forearm only
        forearm_only_images_path = forearm_fix_paths['forearm_only_pngs_dir']
        assert os.path.exists(forearm_only_images_path)
        forearm_prediction_path = forearm_fix_paths['forearm_only_predictions_dir']

        if len(glob(os.path.join(forearm_prediction_path, '*.png'))) > 2 and not args.force_recompute:
            print(f"Data exists for {sid}. Skipping.")
        else:
            predictor.predict_from_files(list_of_lists_or_source_folder=forearm_only_images_path,
                                         output_folder_or_list_of_truncated_output_files=forearm_prediction_path,
                                         save_probabilities=False,
                                         overwrite=True,
                                         folder_with_segs_from_prev_stage=None,
                                         num_parts=1,
                                         part_id=0)

        # infer on trunk only
        trunk_only_images_path = forearm_fix_paths['trunk_only_pngs_dir']
        assert os.path.exists(trunk_only_images_path)
        trunk_prediction_path = forearm_fix_paths['trunk_only_predictions_dir']

        if len(glob(os.path.join(trunk_prediction_path, '*.png'))) > 2 and not args.force_recompute:
            print(f"Data exists for {sid}. Skipping.")
        else:
            predictor.predict_from_files(list_of_lists_or_source_folder=trunk_only_images_path,
                                         output_folder_or_list_of_truncated_output_files=trunk_prediction_path,
                                         save_probabilities=False,
                                         overwrite=True,
                                         folder_with_segs_from_prev_stage=None,
                                         num_parts=1,
                                         part_id=0)

        # convert nnunet_raw predictions to valid masks
        forearm_pred_filelist = glob(os.path.join(forearm_prediction_path, '*.png'))
        forearm_pred_filelist.sort()
        trunk_pred_filelist = glob(os.path.join(trunk_prediction_path, '*.png'))
        assert len(forearm_pred_filelist) == len(trunk_pred_filelist)
        merge_path = os.path.join(forearm_fix_paths['merged_dir'])
        # merge masks
        merged_mask_arr = get_merged_labels(forearm_pred_filelist, trunk_pred_filelist, merge_path, NUM_IMS, save_colored_mask=True)
        #overwrite_new_masks(subject_path, merged_mask_arr, idx_start, idx_end, NUM_IMS)

        #for fp in forearm_pred_filelist:
        #    filename = os.path.basename(fp)
        #    mask = np.array(Image.open(fp))
        #    LT, AT, VAT, ALL, bone = ConvertMachann.invert_mask(mask, all=True)
        #    bone_fp = os.path.join(final_path, filename)
        #    cv2.imwrite(bone_fp, bone.astype(np.uint8))

        #bone_mask_array = get_bone_mask_array(subject_path)
        #dcm_array = get_dcm_array(subject_path)

        #overlay_masks_on_dcm(dcm_array, bone_mask_array, labels_path)


def idea():
    pass
    # For all cases
        # count componentns on ALL
        # if 3
            # run one prediction by removing the small ones -> improved hip prediction?
            # run one prediction by removing the big one -> improved arms

        # merge predictions into final candidate

    # use start and end idx to replace the bone and tissue masks in individual folders for forearm+trunk ims only
    # do it for all subjects
    # create pdf of colored mask and create a whitelist
    # use images from whitelist to train a new model

    # -> generate pdf

    # select good examples / or remove bad cases to retrain




