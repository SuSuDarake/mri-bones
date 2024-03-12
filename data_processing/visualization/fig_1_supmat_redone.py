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
import open3d as o3d


def get_pc_bones_colored(subject_fp, vis_only=False, uniform=False):
    import numpy as np

    bones = ['Femur', 'Humerus', 'Pelvis','Radius-Ulna','Tibia-Fibula']

    pc_path = os.path.join(subject_fp, 'pc')

    Femur_dir = os.path.join(pc_path, 'Femur_CONTOUR_pc.ply')

    Humerus_dir = os.path.join(pc_path, 'Humerus_CONTOUR_pc.ply')

    Pelvis_dir = os.path.join(pc_path, 'Pelvis_CONTOUR_pc.ply')

    Radius_Ulna_dir = os.path.join(pc_path, 'Radius-Ulna_CONTOUR_pc.ply')

    Tibia_Fibula_dir = os.path.join(pc_path, 'Tibia-Fibula_CONTOUR_pc.ply')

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

def get_subject_pc_skin_mesh(subject_path):
    # pc
    #colored_pc_skel = get_pc_bones_colored(subject_path)

    # skin
    skin_path = os.path.join(subject_path, "pc", "BODY_CONTOUR_pc.ply")
    skin_pc = o3d.io.read_point_cloud(skin_path)
    skin_pc = skin_pc.paint_uniform_color([0.24313725490196078, 0.3764705882352941, 0.24705882352941178])

    # mesh
    mesh_path = os.path.join(subject_path, "mri_smpl.ply")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    return skin_pc, mesh

def save_subject_pc_skin_mesh(subject_path):
    dir = "/home/varora/PythonProjects/mri-bones/miccai_figs/fig_1_supmat_redone"
    os.makedirs(dir, exist_ok=True)
    sid = os.path.basename(subject_path)
    save_path = os.path.join(dir, sid)
    os.makedirs(save_path, exist_ok=True)
    skin_pc, mesh = get_subject_pc_skin_mesh(subject_path)

    skin_path = os.path.join(save_path, "skin_pc.png")
    skel_path = os.path.join(save_path, "skel_pc.png")
    mesh_path = os.path.join(save_path, "mesh.png")
    mesh_skel_path = os.path.join(dir, f"mesh_pc_{sid}.png")

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    ctr = vis.get_view_control()
    filename = "/home/varora/PythonProjects/mri-bones/data_processing/camera_params_fig3_supmat.json"
    param = o3d.io.read_pinhole_camera_parameters(filename)
    # For mesh
    mesh.paint_uniform_color([0.5019607843137255, 0.48627450980392156, 0.47843137254901963])
    mesh.compute_vertex_normals()
    vis.add_geometry(mesh)

    skin_pc.paint_uniform_color([0.24313725490196078, 0.3764705882352941, 0.24705882352941178])
    vis.add_geometry(skin_pc)

    xyz = (0, 0, -np.pi / 2)
    R = o3d.geometry.get_rotation_matrix_from_xyz(xyz)
    mesh2 = mesh.__copy__()
    skin_pc2 = skin_pc.__copy__()
    vis.add_geometry(mesh2.translate((0, 0.5, 0)).rotate(R, center=(0, 0, 0)))
    vis.add_geometry(skin_pc2.translate((0, 0.5, 0)).rotate(R, center=(0, 0, 0)))


    # For skel pointcloud
    #vis.add_geometry(colored_pc_skel.translate((0, -0.5, 0)))

    # Set the camera view to the frontal plane
    #view_control = vis.get_view_control()
    #view_control.set_front([1, 0, -1])
    #view_control.set_lookat([1, 0, 0])
    #view_control.set_up([0, -1, 0])
    #view_control.set_zoom(0.7)

    ctr.convert_from_pinhole_camera_parameters(param)

    #vis.poll_events()
    #vis.update_renderer()
    vis.run()

    # Capture the image and save it as a PNG file
    #img = vis.capture_screen_float_buffer()
    vis.capture_screen_image(mesh_skel_path)

    # Get the current camera view angle
    #camera_params = vis.get_view_control().convert_to_pinhole_camera_parameters()
    # Save the camera parameters to a JSON file
    #o3d.io.write_pinhole_camera_parameters("camera_params_fig3_supmat.json", camera_params)

    vis.destroy_window()

    #exit()

    # Save the image
    #o3d.io.write_image(mesh_path, img)


def vis_subject_pc_skin_mesh(subject_path):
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
        #colored_pc.rotate(R, center=(0, 0, 0))
        uniform_pc = colored_pc.__copy__()
        uniform_pc = uniform_pc.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])

        vis.add_geometry(uniform_pc.translate((0, c, 0)))
        vis.add_geometry(colored_pc.translate((0, c-0.5, 0)))


    vis.poll_events()
    vis.update_renderer()
    vis.run()

    # Get the current camera view angle
    camera_params = vis.get_view_control().convert_to_pinhole_camera_parameters()
    # Save the camera parameters to a JSON file
    o3d.io.write_pinhole_camera_parameters("camera_params.json", camera_params)

    vis.destroy_window()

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
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root'])
    #loop over all subjects
    count = 0
    pbar = tqdm(all_subject_fps, total=len(all_subject_fps))
    for segmented_subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(segmented_subject_path)
        if (args.sid != '-1' and args.sid != sid):
            continue

        save_subject_pc_skin_mesh(segmented_subject_path)