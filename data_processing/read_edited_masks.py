import os
import time
import argparse
from tqdm import tqdm
from glob import glob
from os import path
from os.path import join
import json
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
from core.convert import ConvertMachann
from core.utils.io import check_create_folders, log_print, set_logging
from core.helper.segmentation import get_predictor
import numpy as np
from PIL import Image
import cv2

palette = {
    0: (0.0, 0.0, 0.0),
    1: (0.803921568627451, 0.3607843137254902, 0.3607843137254902),
    2: (0.8549019607843137, 0.6470588235294118, 0.12549019607843137),
    3: (0.27450980392156865, 0.5098039215686274, 0.7058823529411765),
    4: (0.9725490196078431, 0.9725490196078431, 1.0)
}

def mask2img_4labels(mask):
    if len(mask.shape) > 2:
        mask = mask[:, :, 0]
    rows = mask.shape[0]
    cols = mask.shape[1]
    image = np.zeros((rows, cols, 3))
    for j in range(rows):
        for i in range(cols):
            image[j, i] = palette[mask[j, i]]
    return image

class BoneMasks:
    def __init__(self, config):
        self.data_root = config['data_root']
        self.log_dir = path.join(self.data_root, 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        # add timestamp to log file
        self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        set_logging(self.log_file)
        print("Scanning ", self.data_root, "for subjects.")

    @staticmethod
    def get_colored_masks_and_pngs(subject_path, use_fixed=False):
        dcm_path = path.join(subject_path, 'dcm')
        png_path = path.join(subject_path, 'png')
        colored_mask_path = path.join(subject_path, 'colored_mask')
        os.makedirs(colored_mask_path, exist_ok=True)
        os.makedirs(png_path, exist_ok=True)
        dcm_fps = glob(path.join(dcm_path, '*.dcm'))
        dcm_fps.sort()
        for p in dcm_fps:
            png, mask = ConvertMachann.fetch_png_train(p, use_fixed=use_fixed)
            colored_mask = mask2img_4labels(mask)
            png_fp = p.replace('/dcm/', '/png/').replace('.dcm', '.png')
            colored_mask_fp = p.replace('/dcm/', '/colored_mask/').replace('.dcm', '.png')
            cv2.imwrite(png_fp, png.astype(np.uint8))
            Image.fromarray((colored_mask * 255).astype(np.uint8)).save(colored_mask_fp)

    @staticmethod
    def get_labels_from_edited(subject_path):
        edited_mask_path = os.path.join(subject_path, 'colored_masks_forearm_fixed_cleaned')
        if not os.path.exists(edited_mask_path):
            print(f"Edited mask path {edited_mask_path} does not exist.")
            return
        sid = os.path.basename(subject_path)
        bone_fp = os.path.join(subject_path, 'bone_refined')
        os.makedirs(bone_fp, exist_ok=True)
        color_masks = glob(os.path.join(edited_mask_path, '*.png'))
        color_masks.sort()
        c=0
        for color_mask in tqdm(color_masks):
            if c not in [41]:
                c+=1
                continue
            im_name = color_mask.split('/')[-1]
            mask_labels = []
            mask = Image.open(color_mask)
            # get rounded pixel rgb values
            mask_pixel_values = list(mask.getdata())
            mask_pixel_values = [np.array(list(pixel)) / 255. for pixel in mask_pixel_values]
            mask_pixel_values = np.array(mask_pixel_values)
            mask_pixel_values = np.round(mask_pixel_values, 3)
            # map pixels to integers from palette
            for pixel in mask_pixel_values:
                if not pixel.shape == (3,):
                    pixel = pixel[:3]
                for label, value in palette.items():
                    if np.allclose(pixel, value, atol=0.01):
                        mask_labels.append(label)
                        break
                    # fix for accidental brush strokes during editing
                    #if np.allclose(pixel, np.array([0.867, 0.325, 0.345]), atol=0.001):
                    #    mask_labels.append(1)
                    #    break
            mask = np.array(mask_labels)
            mask = mask.reshape((352, 512))
            unique_labels = list(np.unique(mask))
            print(f"SID: {sid} Labels: {unique_labels} in {os.path.basename(color_mask)}")

            # get all masks again
            for label in unique_labels:
                if label == 0:
                    continue
                mask_name = label_mapping[label]
                mask_path = color_mask.replace('/colored_masks_forearm_fixed_cleaned/',f'/{mask_name}/')
                part_mask = np.zeros_like(mask)
                part_mask[mask == label] = 1
                # save part mask
                part_mask = np.array(part_mask * 255, dtype=np.uint8)
                cv2.imwrite(mask_path, part_mask)
            c+=1

            # save retrieved mask for visual inspection
            #mask_recolored = mask2img_4labels(mask)
            #mask_recolored = np.array(mask_recolored * 255, dtype=np.uint8)
            #Image.fromarray(mask_recolored).save(os.path.join(retrieved_mask_path, im_name))



    @staticmethod
    def get_number_from_im_path(im_path):
        im_name = im_path.split('/')[-1]
        im_number = int(im_name.split('.')[0])
        return im_number

    @staticmethod
    def fill_empty_regions_with_bone(subject_path):
        labels_path = join(subject_path, 'mri_labels.json')
        with open(labels_path, 'r') as f:
            labels = json.load(f)
        labels = {BoneMasks.get_number_from_im_path(k): v for k, v in labels.items()}
        ALL_paths = glob(join(subject_path, 'ALL', '*.png'))

        bone_filled_folder = join(subject_path, 'bone_filled')
        os.makedirs(bone_filled_folder, exist_ok=True)
        ALL_filled_folder = join(subject_path, 'ALL_filled')
        os.makedirs(ALL_filled_folder, exist_ok=True)

        for p in tqdm(ALL_paths):
            ALL_im_number = BoneMasks.get_number_from_im_path(p)
            part = labels.get(ALL_im_number, None)
            if part is None:
                part = 'None'
            image_name = p.split('/')[-1]
            bone = cv2.imread(p.replace('ALL', 'bone'), cv2.IMREAD_UNCHANGED)
            all = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if part not in ['calf', 'thigh', 'hips', 'head', 'arm']:
                cv2.imwrite(join(bone_filled_folder, image_name), bone)
                cv2.imwrite(join(ALL_filled_folder, image_name), all)
            else:
                if part in ['head', 'arm']:
                    sample = ConvertMachann.remove_skull(p)
                else:
                    sample = cv2.imread(p, cv2.IMREAD_UNCHANGED)
                empty_regions = BoneMasks.find_empty_regions(sample)
                new_bone = np.maximum(bone, empty_regions)
                new_all = np.maximum(all, new_bone)
                cv2.imwrite(join(bone_filled_folder, image_name), new_bone)
                cv2.imwrite(join(ALL_filled_folder, image_name), new_all)

    @staticmethod
    def check_pixel_inside(sample, query):
        # given a mask and a query pixel, check if the pixel is inside the mask
        contours, _ = cv2.findContours(sample, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        is_inside = False
        for contour in contours:
            if cv2.pointPolygonTest(contour, query, False) >= 0:
                is_inside = True
                break
        return is_inside

    @staticmethod
    def find_empty_regions(sample):
        empty_regions = np.zeros_like(np.array(sample))
        len_x, len_y = sample.shape
        # make a coordinate grid
        coords = np.mgrid[0:len_x, 0:len_y].reshape(2, -1).T
        for coord in coords:
            x = int(coord[0])
            y = int(coord[1])
            query = tuple([x, y])
            if BoneMasks.check_pixel_inside(sample, query) and sample[y, x] != 255:
                empty_regions[y, x] = 255
        return empty_regions


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()

    directory_handler = DirectoryHandler()
    label_machann = ConvertMachann(config)

    # palette
    with open(config['palette_color'],'r') as file:
        label_mapping = json.load(file)
    palette = {0: (0.0, 0.0, 0.0)}
    for key in label_mapping.keys():
        palette[label_mapping[key]['Pixel']] = tuple(label_mapping[key]['value'])
    label_mapping = {v['Pixel']:k for k, v in label_mapping.items()}

    # get all subject paths
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root_mpi'])
    #loop over all subjects
    count = 0
    pbar = tqdm(all_subject_fps, total=len(all_subject_fps))
    for subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(subject_path)
        if (args.sid != '-1' and args.sid != sid) or sid in config['special_case_list']:
            if sid in config['special_case_list'] and not (args.sid != '-1' and args.sid != sid):
                print(f"Skipping {sid} due to special case.")
            continue
        pbar.set_description(f"Getting labels from refined masks for {sid}")
        BoneMasks.get_labels_from_edited(subject_path)