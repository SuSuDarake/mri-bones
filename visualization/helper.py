import yaml
from os import path
import json
import pickle as pkl
import numpy as np
from typing import Tuple
import os
from os import makedirs
from os import path
from glob import glob
import open3d as o3d

def save_snap(dir, subject_path, sid, gender, view='frontal', type='osso'):
    pc = get_pc_bones_colored(subject_path)

    assert type in ['osso', 'skel', 'hit', 'smpl', "skelJ", "skel_mri"]
    assert view in ['frontal', 'lateral']

    save_path = os.path.join(dir, f"{sid}_{type}_{view}.png")

    if type == 'osso':
        mesh_path = os.path.join(subject_path, "osso.ply")
    elif type == 'skel':
        mesh_path = os.path.join(subject_path, "skel.ply")
    elif type == 'smpl':
        mesh_path = os.path.join(subject_path, 'mri_smpl.ply')
    elif type == 'skelJ':
        mesh_path = os.path.join(subject_path, "skel_j.ply")
    elif type == 'skel_mri':
        mesh_path = os.path.join(subject_path, "skel_mri.ply")
    elif type == 'hit':
        mesh_path = os.path.join(subject_path, "hit.ply")


    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])
    mesh.compute_vertex_normals()

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.get_render_option().point_size = 2.3

    if not type == 'smpl':
        vis.add_geometry(pc)
    vis.add_geometry(mesh)

    # Set camera to front view
    ctr = vis.get_view_control()

    if view == 'frontal':
        ctr.set_up(np.array([0, 0, 1]))
        ctr.set_front(np.array([-1, 0, 0]))
    else:
        ctr.set_up(np.array([0, 0, 1]))
        ctr.set_front(np.array([0, 1, 0]))

    vis.poll_events()
    vis.update_renderer()
    vis.run()

    # Capture the image and save it as a PNG file
    vis.capture_screen_image(save_path)

    vis.destroy_window()


def get_pc_bones_colored(subject_fp, vis_only=False, uniform=False):
    bones = ['Femur', 'Humerus', 'Pelvis', 'Radius-Ulna', 'Tibia-Fibula']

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


def get_subject_paths(base_dir, sids):
    subject_paths = []

    # Define subdirectories to search within
    subdirs = ['train/male', 'train/female', 'test/male', 'test/female']

    # Traverse each subdirectory
    for subdir in subdirs:
        dir_path = os.path.join(base_dir, subdir)
        if os.path.exists(dir_path):
            for sid in sids:
                sid_path = os.path.join(dir_path, sid)
                if os.path.exists(sid_path):
                    subject_paths.append(sid_path)

    return subject_paths


def parse_config(config_file):
    """Parse the configuration file
    Args:
        config_file (str): path to the configuration file
    Returns:
        dict: configuration dictionary
    """
    with open(config_file) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config


def dump_files(content=None, filename=''):
    assert content is not None, 'Content is empty.'

    ext = filename.split('.')[-1]
    assert ext in ['json', 'pkl'], f'Unknown file extension {filename}'
    if ext == 'json':
        with open(path.join(filename), 'w') as f:
            json.dump(content, f, indent=4)
    elif ext == 'pkl':
        with open(path.join(filename), 'wb') as f:
            pkl.dump(content, f)
    print(f'\nSaved {filename}')



class DirectoryHandler:
    def __init__(self):
        pass

    @staticmethod
    def get_data_stats_filename(data_root: str) -> str:
        return path.join(data_root, 'processed', 'original_data-stats.json')

    @staticmethod
    def get_sid_dict_filename(data_root: str) -> str:
        return path.join(data_root, 'processed', 'sid_dict.pkl')

    @staticmethod
    def get_log_dir_path(data_root: str) -> str:
        return path.join(data_root, 'processed', 'logs')

    @staticmethod
    def get_all_original_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'original', '*'))

    @staticmethod
    def get_all_sorted_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'sorted', '**', '*'))

    @staticmethod
    def get_all_splitted_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'splitted', '**', '*'))

    @staticmethod
    def get_all_renamed_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'renamed', '**', '*'))

    @staticmethod
    def get_all_segmented_subject_filepaths(data_root: str) -> [str]:
        if 'processed' in os.listdir(data_root):
            return glob(path.join(data_root, 'processed', 'segmented', '**', '*'))
        else:
            return glob(path.join(data_root, '**', '*'))

    @staticmethod
    def get_all_nnunet_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'nnUNet_raw', '**', '*'))

    @staticmethod
    def get_all_machann_paired_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, '**', '*'))

    @staticmethod
    def get_all_registered_subject_filepaths(registered_path: str) -> [str]:
        return glob(path.join(registered_path, '*'))

    @staticmethod
    def get_splitted_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'splitted')

    @staticmethod
    def get_sorted_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'sorted')

    @staticmethod
    def get_renamed_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'renamed')

    @staticmethod
    def get_nnunet_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'nnUNet_raw')

    @staticmethod
    def get_segmented_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'segmented')

    @staticmethod
    def get_packaged_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'packaged')

    @staticmethod
    def get_hit_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'hit')

    @staticmethod
    def get_mapping_path(subject_nnunet_path: str) -> [str]:
        return path.join(subject_nnunet_path, "mapping.json")

    @staticmethod
    def get_sid_from_subject_path(subject_path: str) -> str:
        # we use foldernames as sid
        return path.basename(subject_path)

    @staticmethod
    def make_processed_folder(data_root: str) -> [str]:
        processed_path = path.join(data_root, 'processed')
        makedirs(processed_path, exist_ok=True)

    @staticmethod
    def get_gender_from_subject_path(subject_path: str) -> str:
        gender = path.basename(path.dirname(subject_path))
        assert gender in ['male', 'female'], "Assure data pipeline is followed in order."
        return path.basename(path.dirname(subject_path))

config_file = './config.yaml'
config = parse_config(config_file)

with open(config['palette_miccai'], 'r') as file:
    label_mapping = json.load(file)



