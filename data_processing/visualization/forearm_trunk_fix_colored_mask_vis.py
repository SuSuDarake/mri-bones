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

def get_colored_masks_pdf(all_subject_paths, root_path, blacklist):
    from matplotlib.backends.backend_pdf import PdfPages

    pdf_filename = "dcm_vis_mpi.pdf"
    pdf_filepath = os.path.join(root_path, pdf_filename)

    with PdfPages(pdf_filepath) as pdf:
        for subject_folder in tqdm(all_subject_paths):
            if not is_homogeneous_array(subject_folder):
                print(f"{subject_folder} not homogeneous. Skipping")
                continue
            subject = os.path.basename(subject_folder)
            gender = os.path.basename(os.path.dirname(subject_folder))
            if subject in blacklist:
                print(f"{subject} blacklisted. Skipping")
                continue
            if os.path.isdir(subject_folder):
                colored_mask_folder = os.path.join(subject_folder, 'png')#'colored_masks_forearm_fixed')#'forearm_fix', 'merged')
                if not os.path.isdir(colored_mask_folder):
                    print(f"Colored mask folder {colored_mask_folder} does not exist.")
                    colored_mask_folder = os.path.join(subject_folder, 'colored_masks')
                    print(f"using {colored_mask_folder}")
                    #continue
                # Gather all PNG files
                all_files = [f for f in os.listdir(colored_mask_folder) if f.endswith('.png')]
                all_files.sort()
                # Select 100 files uniformly
                if len(all_files) > 100:
                    selected_files = np.linspace(0, len(all_files) - 1, 100, dtype=int)
                    files_to_plot = [all_files[i] for i in selected_files]
                else:
                    files_to_plot = all_files

                # Create a figure for each file
                fig, axs = plt.subplots(10, 10, figsize=(30, 30))  # Adjust the subplot grid as needed
                # fig.suptitle(f"Subject: {subject}", fontsize=16)
                txt = f"Subdirectory Name:\n{gender}/{os.path.basename(subject)}"
                tb = fig.text(.5, 1.0, txt, ha="center", va="top", fontdict={'fontweight': 'bold', 'color': 'red'},
                              wrap=False, fontsize=10)
                for i, file in enumerate(files_to_plot):
                    img_path = os.path.join(colored_mask_folder, file)
                    ax = axs[i // 10, i % 10]  # Change indexes based on your grid size
                    ax.imshow(plt.imread(img_path))
                    ax.set_title(file.split('_')[-1].split('.')[0], fontsize=10)
                    ax.axis('off')

                # Adjust layout
                plt.tight_layout()
                # decrese margins between subplots
                plt.subplots_adjust(hspace=0.05, wspace=0)
                # plt.savefig(os.path.join(root_path, f"supmat_{subject}.png"), dpi=200)
                # plt.subplots_adjust(top=0.95)

                # Save the current subject's page to the PDF
                pdf.savefig(fig)

                # Close the figure to free memory
                plt.close(fig)

    print(f"PDF saved as {pdf_filename}")

def all_same_shape(list_of_arrays):
    return all(np.shape(arr) == np.shape(list_of_arrays[0]) for arr in list_of_arrays)

def is_homogeneous_array(path):
    dcm_folder_path = os.path.join(path, 'ALL')
    dcm_paths = glob(os.path.join(dcm_folder_path, '*'))
    dcm_paths.sort()
    dcm_array = []
    for p in dcm_paths:
        dcm = cv2.imread(p)
        dcm_array.append(dcm)
    homogeneous_imsize = all_same_shape(dcm_array)
    return homogeneous_imsize


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)

    with open('blacklist_mpi.txt', 'r') as f:
        blacklist = [line.rstrip() for line in f]

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    # get all subject paths
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root_mpi'])

    get_colored_masks_pdf(all_subject_fps, config['data_root_mpi'], blacklist)