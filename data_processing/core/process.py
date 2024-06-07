from core.helper.body_contours import build_mesh_from_dcm
from core.helper.point_clouds import generate_pcs, get_subject_dicom_resolution_center_offset_corrected
from core.utils.io import check_create_folders, log_print, set_logging
from os import path
import time
import os
import open3d as o3d
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from PIL import Image
import json

class ProcessMachann:
    def __init__(self, config):
        self.data_root = config['data_root']
        # self.log_dir = path.join(self.data_root, 'logs')
        # os.makedirs(self.log_dir, exist_ok=True)
        # # add timestamp to log file
        # self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        # set_logging(self.log_file)
        print("Scanning ", self.data_root, "for subjects.")

    @staticmethod
    def get_contours(segmented_subject_path, force_recompute=False):
        sid = path.basename(segmented_subject_path)
        contour_path = path.join(segmented_subject_path, 'BODY_CONTOUR')
        contours_exist = check_create_folders(contour_path, option='exists')
        if contours_exist and not force_recompute:
            log_print(f"Contours for subject {sid} exists in segmented. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Contours for subject {sid} exists. Force recomputing.")
                # remove BODY and BODY_CONTOUR folders
                try:
                    os.system(f"rm -rf {path.join(segmented_subject_path, 'BODY')}")
                    os.system(f"rm -rf {path.join(segmented_subject_path, 'BODY_CONTOUR')}")
                except Exception as e:
                    log_print(f"Error removing BODY and BODY_CONTOUR folders: {e}")
            build_mesh_from_dcm(segmented_subject_path)

    @staticmethod
    def get_pointclouds(segmented_subject_path, palette, force_recompute=False, from_contours=False):
        sid = path.basename(segmented_subject_path)
        pc_folder = path.join(segmented_subject_path, 'pc')
        contours_exist = check_create_folders(pc_folder, option='exists')
        if contours_exist and not force_recompute:
            log_print(f"Contours for subject {sid} exists in segmented. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Contours for subject {sid} exists. Force recomputing.")
            generate_pcs(segmented_subject_path, palette, with_offsets=True, label=False)

    @staticmethod
    def get_labels(segmented_subject_path, force_recompute=False):
        sid = path.basename(segmented_subject_path)
        mri_labels_json = path.join(segmented_subject_path, 'mri_labels.json')
        mri_labels_png = path.join(segmented_subject_path, 'mri_labels.png')
        mesh_file = path.join(segmented_subject_path, 'img_0_freev.ply')
        mri_labels_json_exist = check_create_folders(mri_labels_json, option='check')
        mri_labels_png_exist = check_create_folders(mri_labels_png, option='check')
        mesh_file_exist = check_create_folders(mesh_file, option='check')
        if not mesh_file_exist:
            log_print(f"Mesh file {mesh_file} does not exist. Get registrations first to get labels.")
            return
        if (mri_labels_json_exist and mri_labels_png_exist) and not force_recompute:
            log_print(f"MRI labels for subject {sid} exists in segmented. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"MRI labels for subject {sid} exists. Force recomputing.")
            generate_pcs(segmented_subject_path, with_offsets=False, label=True)

    @staticmethod
    def correct_pc(segmented_subject_path, special_case_list=None, force_recompute=False):
        out_pc_file = path.join(segmented_subject_path, 'pc', 'BODY_CONTOUR_pc_corrected.ply')
        corrected_pc_exists = check_create_folders(out_pc_file, option='check')
        mesh_file = path.join(segmented_subject_path, 'img_0_freev.ply')
        mesh_file_exist = check_create_folders(mesh_file, option='check')
        if not mesh_file_exist:
            log_print(f"Mesh file {mesh_file} does not exist. Get registrations first to get labels.")
            return
        if corrected_pc_exists and not force_recompute:
            log_print(f"Corrected pc for subject {out_pc_file} exists in segmented. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Corrected pc for subject {out_pc_file} exists. Force recomputing.")
            # recompute pc
            generate_pcs(segmented_subject_path, with_offsets=True, label=False)

    @staticmethod
    def compute_pixel_offsets(pcd_offset_all, res_all):
        pixel_offset = {}
        for i, (k, v) in enumerate(pcd_offset_all.items()):
            pc_offset = v
            resolution = np.diag(res_all[i])
            zero_mask = resolution == 0
            resolution[zero_mask] = np.nan
            pc_offset_uncentered = pc_offset / np.diag(resolution)
            x_offset, y_offset = pc_offset_uncentered[0], pc_offset_uncentered[1]
            print(f"X offset: {x_offset}, Y offset: {y_offset}")
            pixel_offset[k] = [x_offset, y_offset]
        return pixel_offset

    @staticmethod
    def contour_correction(segmented_subject_path, pixel_offset):
        BODY_CONTOUR_corrected_path = path.join(segmented_subject_path, 'BODY_CONTOUR_corrected')
        BODY_CONTOUR_path = path.join(segmented_subject_path, 'BODY_CONTOUR')
        if not path.exists(BODY_CONTOUR_corrected_path):
            os.makedirs(BODY_CONTOUR_corrected_path)
        BODY_CONTOUR_images = glob(path.join(BODY_CONTOUR_path, '*.png'))
        for i, (k, v) in enumerate(pixel_offset.items()):
            img = Image.open(BODY_CONTOUR_images[i])
            img_corrected = np.array(img)
            img_corrected = np.roll(img_corrected, round(v[0]), axis=0)
            img_corrected = np.roll(img_corrected, round(v[1]), axis=1)
            img_corrected = Image.fromarray(img_corrected)
            img_corrected.save(BODY_CONTOUR_images[i].replace('BODY_CONTOUR', 'BODY_CONTOUR_corrected'))

    @staticmethod
    def mask_correction(segmented_subject_path, pixel_offset, seg_type='ALL'):
        assert seg_type in ['ALL', 'BODY', 'VAT', 'LT', 'AT', 'bone']
        mask_path = path.join(segmented_subject_path, seg_type)
        mask_images = glob(path.join(mask_path, '*.png'))
        for i, (k, v) in enumerate(pixel_offset.items()):
            img = Image.open(mask_images[i])
            img_corrected = np.array(img)
            img_corrected = np.roll(img_corrected, round(v[0]), axis=0)
            img_corrected = np.roll(img_corrected, round(v[1]), axis=1)
            img_corrected = Image.fromarray(img_corrected)
            img_corrected.save(mask_images[i])

    @staticmethod
    def correct_all_masks(segmented_subject_path, pixel_offset):
        for seg_type in ['ALL', 'BODY', 'VAT', 'LT', 'AT', 'bone']:
            ProcessMachann.mask_correction(segmented_subject_path, pixel_offset, seg_type)

    @staticmethod
    def vis_correction(segmented_subject_path, pixel_offset, slices_all):
        ALL_path = path.join(segmented_subject_path, 'ALL')
        ALL_images = glob(path.join(ALL_path, '*.png'))
        for k, v in pixel_offset.items():
            if not k in slices_all:
                continue
            print(f"Slice: {k}")
            print(f"Offset: {v}")
            print(f"Image: {ALL_images[k]}")
            img = Image.open(ALL_images[k])
            img_corrected = np.array(img)
            img_corrected = np.roll(img_corrected, round(v[0]), axis=0)
            img_corrected = np.roll(img_corrected, round(v[1]), axis=1)
            img_corrected = Image.fromarray(img_corrected)
            img_corrected_red = ProcessMachann.black_to_red(img_corrected)
            #img.paste(img_corrected, (0, 0), img_corrected)
            #img.show()
            img = Image.fromarray(np.repeat(np.array(img)[..., np.newaxis], 3, axis=2))
            Image.blend(img, img_corrected_red, alpha=0.3).show()
            print(f"Corrected image: {ALL_images[k]}")

    @staticmethod
    def black_to_red(img_corrected):
        # Create a new RGB image with the same size
        red_image = Image.new('RGB', img_corrected.size)

        # Define the red color (255, 0, 0)
        red = (255, 0, 0)

        # Iterate through the pixels in the mask image
        for x in range(img_corrected.width):
            for y in range(img_corrected.height):
                # Get the pixel value at (x, y)
                pixel_value = img_corrected.getpixel((x, y))

                # Check if the pixel is white (255 in the mask)
                if pixel_value == 255:
                    red_image.putpixel((x, y), red)
                else:
                    # Keep the pixel as is (black or any other value)
                    red_image.putpixel((x, y), pixel_value)
        return red_image

    def get_mesh(self):
        pass

    def package(self):
        pass

