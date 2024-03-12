import matplotlib.colors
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

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)

    white = "F9F9F9"
    list_colors_1 = ['e4c1f9', 'a9def9', 'd0f4de', 'fcf6bd', 'ff99c8']
    list_colors_2 = ['EDD3C4', 'C8ADC0', '7765E3', '3B60E4', '686963']
    list_colors_3 = ['735d78', 'b392ac', 'd1b3c4', 'e8c2ca', 'f7d1cd']
    list_colors_4 = ['ff99c8', 'affc41', '1dd3b0', '086375', '3c1642']
    list_colors_5 = ['EDD3C4', 'C8ADC0', '06D6A0', '118AB2', '073B4C']
    list_colors_6 = ['6a4c93', 'ff595e', 'ffca3a', '8ac926', '1982c4']
    list_bones = ['Tibia-Fibula', 'Femur', 'Pelvis', 'Radius-Ulna', 'Humerus']

    list_colors = list_colors_6

    with open(config['palette_color'], 'r') as file:
        label_mapping = json.load(file)

    for idx, label in enumerate(list_bones):
        for k, v in label_mapping.items():
            if label != k:
                continue
            label_mapping[k]['value'] = matplotlib.colors.to_rgb('#' + list_colors[idx])

    # save color_rgb to json
    with open('data/palette_miccai.json', 'w') as f:
        json.dump(label_mapping, f, indent=4)

