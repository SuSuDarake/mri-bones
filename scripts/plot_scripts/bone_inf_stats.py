# Author 2024 Abdelmouttaleb Dakri
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import torch
import argparse
import numpy as np
import os
import sys
import pandas as pd
import traceback


sys.path.append('./')
sys.path.append('./deps/SKEL')
sys.path.append('./deps/OSSO')

from mri_bones.core.skeleton_inf import skeletonInference
from mri_bones.utils.misc import exception_handle
from mri_bones.utils.bones import colour_bones


def main(dataset_path, exclude, output_folder, description, threads, debug, metric, device='cpu'):
    # Parse for each gender
    data = {'male': [], 'female': []}
    for gender in ['female', 'male']:
        list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, gender)))
        # Initialize metrics
        for j,model in enumerate(['osso', 'skel']):
            for i,bone in enumerate(colour_bones):
                for sid in list_of_sids:
                    if(exclude is not None):
                        if sid in exclude:
                            continue

                    # Set Up skeleton inference
                    just_fit_skel = True
                    skel_inf = skeletonInference(dataset_path, sid, output_folder, description, threads, 
                                                debug, gender, just_fit_skel, device=device,)
                    try:
                        # Get results path
                        distances = np.load(skel_inf.get_metric_file_path('distance', gender, sid, "npz"), allow_pickle=True)
                        data_struct = []
                        for arr in distances.files:
                            data_struct.append(distances[arr].item())
                        data[gender].append({'distance': data_struct[2*i+j]['metrics_mm'][metric],
                                            'model' : model,
                                            'bone' : bone,})
                    except Exception as e:
                        print(f" Bone {bone} from subject {sid} from {gender} skipped!")
                        #print(traceback.format_exc())
    
    import seaborn as sns
    import matplotlib.pyplot as plt
    from tabulate import tabulate
    
    df=pd.DataFrame(data['male'])
    print(tabulate(df, headers='keys', tablefmt='psql'))

    sns.set(style="darkgrid")
    ax = sns.boxplot(x="bone", 
                y="distance",
                hue="model", 
                palette=["r", "b"],
                data=df,
                width=0.6,
                showmeans=False,
                showfliers=False)

    # Add a title
    plt.title("Box Plot of OSSO/SKEL prediction distance to GT")

    # Add labels to the axes
    plt.ylabel(f"Distance {metric} in (mm)")
    plt.xlabel("Bone groups")
    # Sometimes ou just love Python for doing unhinged stuff like this!
    #[plt.vlines(x=x+.5, ymin=df['distance'].min(), ymax=df['distance'].max(), colors='green', ls=':', lw=2,) for x in ax.get_xticks()]
    plt.savefig(os.path.join(output_folder,f"distance_{gender}_{metric}.pdf"), format="pdf", bbox_inches="tight")
    #plt.show()
    plt.clf()



if __name__ == "__main__":
    def str2bool(v):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
        
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--exclude", "-sid", type=str, required=False)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    
    args = parser.parse_args()
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Output plots for different metrics
    for metric in ['s2m_mean', 's2m_max', 'm2s_mean', 'm2s_max']:
        main(**vars(args), device=device, metric=metric) 