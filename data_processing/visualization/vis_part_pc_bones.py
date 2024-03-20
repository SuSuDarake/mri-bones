import os
import argparse
from tqdm import tqdm
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
from core.convert import ConvertMachann
from matplotlib import pyplot as plt
from PIL import Image, ImageOps
import cv2
import numpy as np
import json
from glob import glob
import time
import pydicom

def get_pc_bones_colored(subject_fp, vis_only=False, uniform=False):
    import open3d as o3d
    import numpy as np

    n=7
    bones = ['Femur', 'Humerus', 'Pelvis','Radius-Ulna','Tibia-Fibula']

    pc_path = os.path.join(subject_fp, 'pc')

    Femur_dir = os.path.join(pc_path, 'Femur_CONTOUR_pc.ply')

    Humerus_dir = os.path.join(pc_path, 'Humerus_CONTOUR_pc.ply')

    Pelvis_dir = os.path.join(pc_path, 'Pelvis_CONTOUR_pc.ply')

    Radius_Ulna_dir = os.path.join(pc_path, 'Radius-Ulna_CONTOUR_pc.ply')

    Tibia_Fibula_dir = os.path.join(pc_path, 'Tibia-Fibula_CONTOUR_pc.ply')

    Teeth_dir = os.path.join(pc_path, 'Teeth_CONTOUR_pc.ply')


    # Load the point cloud files
    pc1 = o3d.io.read_point_cloud(Femur_dir)
    pc1.paint_uniform_color(label_mapping['Femur']['value'])
    colors = np.tile(np.array(label_mapping['Femur']['value']), (len(pc1.points), 1))
    pc1.colors = o3d.utility.Vector3dVector(colors)

    pc2 = o3d.io.read_point_cloud(Humerus_dir)
    pc2.paint_uniform_color(label_mapping['Humerus']['value'])
    colors = np.tile(np.array(label_mapping['Humerus']['value']), (len(pc2.points), 1))
    pc2.colors = o3d.utility.Vector3dVector(colors)

    pc3 = o3d.io.read_point_cloud(Pelvis_dir)
    pc3.paint_uniform_color(label_mapping['Pelvis']['value'])
    colors = np.tile(np.array(label_mapping['Pelvis']['value']), (len(pc3.points), 1))
    pc3.colors = o3d.utility.Vector3dVector(colors)

    pc4 = o3d.io.read_point_cloud(Tibia_Fibula_dir)
    pc4.paint_uniform_color(label_mapping['Tibia-Fibula']['value'])
    colors = np.tile(np.array(label_mapping['Tibia-Fibula']['value']), (len(pc4.points), 1))
    pc4.colors = o3d.utility.Vector3dVector(colors)

    pc5 = o3d.io.read_point_cloud(Radius_Ulna_dir)
    pc5.paint_uniform_color(label_mapping['Radius-Ulna']['value'])
    colors = np.tile(np.array(label_mapping['Radius-Ulna']['value']), (len(pc5.points), 1))
    pc5.colors = o3d.utility.Vector3dVector(colors)

    if os.path.exists(Teeth_dir):
        pc6 = o3d.io.read_point_cloud(Teeth_dir)
        pc6.paint_uniform_color(label_mapping['Pelvis']['value'])
        colors = np.tile(np.array(label_mapping['Pelvis']['value']), (len(pc6.points), 1))
        pc6.colors = o3d.utility.Vector3dVector(colors)

    else:
        n=6

    merged_pc = o3d.geometry.PointCloud()
    merged_points = []
    merged_colors = []

    # Create a new point cloud that combines all the bones
    combined_pc = []#o3d.geometry.PointCloud()

    for i in range(1,n):
        combined_pc.append((eval(f"pc{i}")))
        merged_points.append(eval(f"np.array(pc{i}.points)"))
        merged_colors.append(eval(f"np.array(pc{i}.colors)"))

    merged_points  = np.concatenate(merged_points)
    merged_colors = np.concatenate(merged_colors)
    # Create a new point cloud with merged data
    merged_pc.points = o3d.utility.Vector3dVector(merged_points)
    merged_pc.colors = o3d.utility.Vector3dVector(merged_colors)

    if uniform:
        merged_pc.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        vis.add_geometry(merged_pc)
        vis.poll_events()
        vis.update_renderer()
        vis.run()
        vis.destroy_window()
    # Visualize the point cloud
    if vis_only:
        vis = o3d.visualization.Visualizer()
        vis.create_window()
        vis.add_geometry(merged_pc)
        view_control = vis.get_view_control()
        view_control.set_front([0, 0, -1])  # Sets the camera's front direction
        view_control.set_lookat([1, 1, 1])  # Sets the position the camera is looking at
        view_control.set_up([0, -1, 0])  # Sets the camera's up direction
        view_control.set_zoom(0.5)  # Sets the zoom level
        #vis.update_geometry(merged_pc)
        vis.poll_events()
        vis.update_renderer()
        vis.run()
        #time.sleep(1)
        #vis.capture_screen_image('cameraparams.png')
        vis.destroy_window()
        #o3d.visualization.draw_geometries(combined_pc)
    else:
        o3d.visualization.draw_geometries(combined_pc)
        fixed_pointcloud_path = os.path.join(pc_path, 'cleaned_bones_pc.ply')
        o3d.io.write_point_cloud(fixed_pointcloud_path, merged_pc)

def clean_pc_bones(subject_path, slices=None):
    # 03414
    #slices = {
    #    'Humerus': [51, 50, 49, 48, 45]
    #}
    # 03344
    slices = {
        'Pelvis': [73,74],
        'Radius-Ulna': [33],
        'Femur': [5],
        'Tibia-Fibula': [5,6],
        'Humerus': [50,51,52,53,54,55,56,57,58],
    }

    # 03265
    slices = {
        'Pelvis': [47,64,75,76],
        'Radius-Ulna': [76,77,37,38,39,40],
        'Femur': [28],
        'Humerus': [53,54,55,56,57,58,59,60,61],
    }
    for k,v in slices.items():
        for idx in v:
            im = str(idx).zfill(5)
            slice_path = os.path.join(subject_path, k, f'mri_slice_png_{im}.png')
            slice_im = np.asarray(Image.open(slice_path))
            blank_im = np.zeros(slice_im.shape)
            cv2.imwrite(slice_path, blank_im)

def merge_masks_bones(subject_path, slices=None):
    slices = {
        ('Humerus', 'Femur'): [52]
    }
    for k,v in slices.items():
        for idx in v:
            im = str(idx).zfill(5)
            source_mask_name, target_mask_name = k  # femur gets merged to humerus
            source_slice_path = os.path.join(subject_path, source_mask_name, f'mri_slice_png_{im}.png')
            target_slice_path = os.path.join(subject_path, target_mask_name, f'mri_slice_png_{im}.png')

            source_slice_im = np.asarray(Image.open(source_slice_path))
            target_slice_im = np.asarray(Image.open(target_slice_path))
            merged_im = source_slice_im + target_slice_im
            blank_im = np.zeros(source_slice_im.shape)
            cv2.imwrite(source_slice_path, merged_im)
            cv2.imwrite(target_slice_path, blank_im)


def compute_pixel_spacing(dicom_file_path):
    # Load DICOM file
    ds = pydicom.dcmread(dicom_file_path)

    # Get pixel spacing (row and column)
    pixel_spacing = ds.PixelSpacing
    row_spacing, col_spacing = pixel_spacing

    return row_spacing, col_spacing

def compute_pixel_size_mm(dicom_file_path):
    # Load DICOM file
    ds = pydicom.dcmread(dicom_file_path)

    # Get pixel spacing (row and column)
    pixel_spacing = ds.PixelSpacing
    row_spacing, col_spacing = pixel_spacing

    # Get slice thickness
    slice_thickness = ds.SliceThickness

    # Convert pixel spacing to millimeters
    row_spacing_mm = float(row_spacing) * slice_thickness
    col_spacing_mm = float(col_spacing) * slice_thickness

    return row_spacing_mm, col_spacing_mm


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)

    with open(config['palette_miccai'],'r') as file:
        label_mapping = json.load(file)

    with open('blacklist_mpi.txt', 'r') as f:
        blacklist = [line.rstrip() for line in f]

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    # get all subject paths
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
        #merge_masks_bones(subject_path)
        #clean_pc_bones(subject_path)
        get_pc_bones_colored(subject_path, vis_only=True, uniform=False)

        # Example usage:
        #dicom_file_path = "/media/varora/LaCie/Datasets/machann_v4/processed/segmented/female/GKF5_AK_1614/dcm/00050.dcm"#""os.path.join(subject_path, 'dcm', 'mri_slice_dicom_00040.dcm')
        #row_spacing, col_spacing = compute_pixel_spacing(dicom_file_path)
        #print("Pixel spacing (row, column):", row_spacing, col_spacing)

        #row_spacing_mm, col_spacing_mm = compute_pixel_size_mm(dicom_file_path)
        #print("Pixel size in mm (row, column):", row_spacing_mm, col_spacing_mm)