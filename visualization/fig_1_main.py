import os
import argparse
from tqdm import tqdm
from helper import parse_config, DirectoryHandler, get_subject_paths, get_pc_bones_colored
from matplotlib import pyplot as plt
from PIL import Image, ImageOps
import cv2
import json
from glob import glob
import time
import pydicom
import open3d as o3d
import numpy as np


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
    os.makedirs("/home/varora/PythonProjects/mri-bones/miccai_figs/tmp/fig1_main/", exist_ok=True)
    save_path = "/home/varora/PythonProjects/mri-bones/miccai_figs/tmp/fig1_main/fig1_main.png"
    # Capture the image and save it as a PNG file
    vis.capture_screen_image(save_path)

    vis.destroy_window()


if __name__ == '__main__':
    config_file = './config.yaml'
    config = parse_config(config_file)
    # subjects to vis
    sids = ['OR1135', 'NUP_2326_SS', 'TULIP002_1585_MS', 'NASI_3249_DK', 'NASI_3394_JW']
    # get paths of the subjects
    sid_paths = get_subject_paths(config['data_release'], sids)
    print(sid_paths)
    # vis
    vis_multi_pcs(sid_paths)