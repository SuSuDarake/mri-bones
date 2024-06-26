import os
import argparse
from tqdm import tqdm
from helper import parse_config, DirectoryHandler, get_subject_paths
from matplotlib import pyplot as plt
from PIL import Image, ImageOps
import cv2
import json
from glob import glob
import time
import pydicom
import open3d as o3d
import numpy as np


def get_pc_bones_colored(subject_fp, vis_only=False, uniform=False):


    bones = ['Femur', 'Humerus', 'Pelvis','Radius-Ulna','Tibia-Fibula']

    pc_path = os.path.join(subject_fp, 'per_part_pc')

    Femur_dir = os.path.join(pc_path, 'Femur_pc.ply')

    Humerus_dir = os.path.join(pc_path, 'Humerus_pc.ply')

    Pelvis_dir = os.path.join(pc_path, 'Pelvis_pc.ply')

    Radius_Ulna_dir = os.path.join(pc_path, 'Radius-Ulna_pc.ply')

    Tibia_Fibula_dir = os.path.join(pc_path, 'Tibia-Fibula_pc.ply')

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

    merged_points = np.concatenate(merged_points)
    merged_colors = np.concatenate(merged_colors)
    # Create a new point cloud with merged data
    merged_pc.points = o3d.utility.Vector3dVector(merged_points)
    merged_pc.colors = o3d.utility.Vector3dVector(merged_colors)

    return merged_pc

def vis_multi_pcs(subject_paths):
    import open3d as o3d
    merged_pcs = []
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.get_render_option().point_size = 2
    xyz = (0,-np.pi /2,0)
    R = o3d.geometry.get_rotation_matrix_from_xyz(xyz)
    c = 0
    for i, p in enumerate(subject_paths):
        c+=1.2
        colored_pc = get_pc_bones_colored(p)
        uniform_pc = colored_pc.__copy__()
        uniform_pc = uniform_pc.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])

        vis.add_geometry(uniform_pc.translate((0, c, 0)))
        vis.add_geometry(colored_pc.translate((0, c-0.5, 0)))

    # Set camera to front view
    ctr = vis.get_view_control()
    ctr.set_up(np.array([0, 0, 1]))
    ctr.set_front(np.array([-1, 0, 0]))

    vis.poll_events()
    vis.update_renderer()
    vis.run()

    # Get the current camera view angle
    camera_params = vis.get_view_control().convert_to_pinhole_camera_parameters()
    # Save the camera parameters to a JSON file
    o3d.io.write_pinhole_camera_parameters("camera_params.json", camera_params)

    vis.destroy_window()


if __name__ == '__main__':
    config_file = './config.yaml'
    config = parse_config(config_file)
    # fetch color palette
    with open(config['palette_miccai'], 'r') as file:
        label_mapping = json.load(file)
    # subjects to vis
    sids = ['OR1135', 'NUP_2326_SS', 'TULIP002_1585_MS', 'NASI_3249_DK', 'NASI_3394_JW']
    # get paths of the subjects
    sid_paths = get_subject_paths(config['data_release'], sids)
    print(sid_paths)
    # vis
    vis_multi_pcs(sid_paths)