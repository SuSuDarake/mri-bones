# Author 2024 Abdelmouttaleb Dakri
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     https://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import os
import sys
import logging
sys.path.append('./')
sys.path.append('./deps/SKEL')
sys.path.append('./deps/OSSO')

import torch
import seaborn as sns
import matplotlib.pyplot as plt
from tabulate import tabulate
import pandas as pd
from datetime import datetime
import pickle
import torch
import numpy as np
from mri_bones.core.skeleton_inf import skeletonInference
from mri_bones.utils.misc import chunks, _job
from mri_bones.utils.bones import colour_bones
from glob import glob
from tqdm import tqdm


"""
Compute metrics for evaluation
"""

def main(dataset_path, sequence_id, force_recompute, output_folder, optim_config, description, threads, debug, gender, batch_size, test, device='cpu'):
    # NOTE: for now the skeleton inference and metric computation (distance and BBx) is sequential
    
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = []
    if(sequence_id == "all"):
        # Parse entire datase
        for gender in ['female', 'male']:
            if test:
                list_of_sids_path = os.path.join(output_folder, 'packaged_data', 'splits', gender, 'test.txt')
                with open(list_of_sids_path, 'r') as file:
                    list_of_sids = [line.strip() for line in file]
            else:
                list_of_sids = sorted([j for j in os.listdir(os.path.join(dataset_path, gender)) if os.path.isdir(os.path.join(dataset_path, gender,j))])
            full_list.extend([ _job(sequence_id=sequence_id, gender=gender) for sequence_id in list_of_sids])
        process_batch = list(chunks(full_list, batch_size)) 
    else:
        full_list = [_job(sequence_id=sequence_id, gender=gender),]
        process_batch = list(chunks(full_list, batch_size)) 
        batch_size=1
    
    full_ds = {
        'male': [],
        'female': []
    }
    pdf_list = {
        'male': [],
        'female': []
    }
    skin_pdf_list = {
        'male': [],
        'female': []
    }
    for job in full_list:
        if job.sequence_id not in os.listdir(os.path.join(output_folder,job.gender)):
            continue
        sequence_id_, gender_ = job.sequence_id, job.gender
        
        if gender_ == 'female':
            models_to_test = ['osso', 'skel', 'skel_dj_female_lin_regressor']
        else:
            models_to_test = ['osso', 'skel', 'skel_dj_male_lin_regressor']
        
        print()
        print(f"Processing {sequence_id_} from gender: {gender_} out of path {dataset_path}")
        print()
        skel_inf = skeletonInference(dataset_path, sequence_id_, output_folder, description, threads, debug, gender_, just_fit_skel=False, device = device,)
        # Compute metrics
        ds, pdf_path, skin_pdf_path = skel_inf.compute_metrics_simple(F=force_recompute, optim_config = optim_config, test=test)
        full_ds[job.gender].append(ds)
        pdf_list[job.gender].append(pdf_path)
        skin_pdf_list[job.gender].append(skin_pdf_path)
        
    print()

    if test:
        palette = ["r", "g", "b", "yellow"]  # ['#a1c9f4', '#8de5a1', '#ff9f9b', '#d0bbff']
        test_nametag = "test"
    else:
        palette = ["r", "g", "b"]  # ['#a1c9f4', '#8de5a1', '#ff9f9b'] #
        test_nametag = "train"

    # Export all pdfs to same
    from pypdf import PdfMerger
    # Gather all pdfs
    for gender in ['female', 'male']:
        # Order using mean distance (manual)
        order_list = np.argsort([elem[2]['s2m_mean']+elem[5]['s2m_mean']+elem[8]['s2m_mean']+elem[11]['s2m_mean']+elem[14]['s2m_mean'] for elem in full_ds[gender]])
        merger = PdfMerger()
        pdfs = np.array(pdf_list[gender])[order_list]

        for pdf in pdfs:
            merger.append(pdf)

        merger.write(os.path.join(output_folder, "metrics", f"comparison_{gender}_subject-wise_{test_nametag}.pdf"))
        merger.close()
        
    # Gather all skin pdfs
    for gender in ['female', 'male']:
        # Order using mean distance (manual)
        merger = PdfMerger()
        pdfs = np.array(skin_pdf_list[gender])

        for pdf in pdfs:
            merger.append(pdf)

        merger.write(os.path.join(output_folder, "metrics", f"skin_comparison_{gender}.pdf"))
        merger.close()
    # Export aggreaate boxplot
    for gender in ['female', 'male']:
        full_ds_flat = [subelem for elem in full_ds[gender] for subelem in elem]
        df = pd.DataFrame(full_ds_flat)
        # Do plots
        import seaborn as sns
        plt.ioff()
        sns.set_theme(style="darkgrid")
        ax = sns.boxplot(x="bone", y="s2m",
            hue="model", palette=palette,
            data=df.explode('s2m'),
            showfliers=False)
        ax.set(ylim=(0, 40))
        # Add a title
        #plt.title(f"Distances from baselines to GT for the entire dataset for gender: {gender}")
        #plt.ylabel("Distance to ground truth in (mm)")
        # @varora
        plt.title(f"Point2Face distances between GT bone pc and skeleton models for the entire dataset for gender: {gender}")
        plt.ylabel("Point2Face Distances in (mm)")
        plt.xlabel('Bones')
        plt.savefig(os.path.join(output_folder, "metrics", f"comparison_{gender}_all-subjects_{test_nametag}.pdf"), format="pdf", bbox_inches="tight")
        plt.close()

if __name__ == "__main__":
    def str2bool(v):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
 
    parser = argparse.ArgumentParser()
    # TODO : DOCUMENTATION on everything
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--sequence_id", "-sid", type=str, required=True)
    parser.add_argument('-F', '--force_recompute', action='store_true',required=False)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--optim_config", "-oc", type=str, default='results_optim_JointsDisplacement', nargs='+',required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male','None'], )
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--batch_size", "-bs", type=int, default=2, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    parser.add_argument("--test", action="store_true", required=False)
    args = parser.parse_args()
    
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(**vars(args), device=device)