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


def save_skel_osso_skelJ_hit_pc(subject_path, sid, gender):
    #dir = "/home/varora/PythonProjects/mri-bones/miccai_figs/fig_6_supmat_mpi"
    dir = "/home/varora/PythonProjects/mri-bones/miccai_figs/tmp/fig_supmat_lying_3"
    os.makedirs(dir, exist_ok=True)
    print(sid)

    save_snap(dir, subject_path, sid, gender, view='frontal', type='osso')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='osso')

    save_snap(dir, subject_path, sid, gender, view='frontal', type='skel')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='skel')

    save_snap(dir, subject_path, sid, gender, view='frontal', type='skelJ')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='skelJ')

    save_snap(dir, subject_path, sid, gender, view='frontal', type='smpl')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='smpl')

    save_snap(dir, subject_path, sid, gender, view='frontal', type='hit')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='hit')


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


    figs = ['GKF_TSneu_', 'NASI_3394_JW'] # main
    #figs = ['TULIP00_1812_SS', 'NASI_3277_MD'] # supmat
    #figs = ['NASI_3421_MK', 'PREG_3184_MW'] # supmat 2


    test_sids = [sid for sid in test_sids if sid in figs]

    sid_paths = get_subject_paths(config['data_release'], test_sids)

    print(sid_paths)

    pbar = tqdm(sid_paths, total=len(all_subject_fps))
    for segmented_subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(segmented_subject_path)
        gender = os.path.basename(os.path.dirname(segmented_subject_path))
        save_skel_osso_skelJ_hit_pc(segmented_subject_path, sid, gender)