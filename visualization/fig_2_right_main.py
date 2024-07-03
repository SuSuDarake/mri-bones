import os
import argparse
from tqdm import tqdm
from helper import parse_config, DirectoryHandler, get_subject_paths, get_pc_bones_colored, save_snap
from matplotlib import pyplot as plt
from PIL import Image, ImageOps
import cv2
import numpy as np
import json
from glob import glob
import time
import pydicom
import open3d as o3d


def save_skelJ_pc(subject_path, sid, gender):
    dir = "/home/varora/PythonProjects/mri-bones/miccai_figs/tmp/fig2_right_main"
    os.makedirs(dir, exist_ok=True)
    print(sid)

    save_snap(dir, subject_path, sid, gender, view='frontal', type='skel_mri')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    # get all subject paths
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root'])
    #loop over all subjects
    with open('./../data/splits/female/test.txt', 'r') as f:
        test_sids_female = f.read().splitlines()

    with open('./../data/splits/male/test.txt', 'r') as f:
        test_sids_male = f.read().splitlines()

    female_sids5 = test_sids_female
    male_sids5 = test_sids_male

    test_sids = female_sids5 + male_sids5

    figs = ['NASI_3277_MD', 'TULIP00_1812_SS', 'PLIS_3074_AL', 'MS695']

    test_sids = [sid for sid in test_sids if sid in figs]
    sid_paths = get_subject_paths(config['data_release'], test_sids)

    print(sid_paths)

    pbar = tqdm(sid_paths, total=len(all_subject_fps))
    for segmented_subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(segmented_subject_path)
        gender = os.path.basename(os.path.dirname(segmented_subject_path))
        save_skelJ_pc(segmented_subject_path, sid, gender)