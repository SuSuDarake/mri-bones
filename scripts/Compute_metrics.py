import argparse
import os
import sys
import logging
sys.path.append('./')

sys.path.append('./deps/SKEL')
sys.path.append('./deps/OSSO')
import seaborn as sns
import matplotlib.pyplot as plt
from tabulate import tabulate
import pandas as pd
from datetime import datetime
import torch
import numpy as np
from mri_bones.core.skeleton_inf import skeletonInference
from mri_bones.utils.misc import chunks, _job
from mri_bones.utils.bones import colour_bones


def main(dataset_path, sequence_id, output_folder, description, threads, debug, gender, just_fit_skel, batch_size, start_from, device='cpu'):
    # TODO: for now the skeleton inference and metric computation (distance and BBx) is sequential
    
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = []
    if(args.sequence_id == "all"):
        # Parse entire datase
        for gender in ['female', 'male']:
            list_of_sids = sorted(os.listdir(os.path.join(dataset_path, gender)))
            full_list.extend([ _job(sequence_id=sequence_id, gender=gender) for sequence_id in list_of_sids])
        process_batch = list(chunks(full_list, batch_size)) 
    else:
        full_list = [_job(sequence_id=sequence_id, gender=gender),]
        process_batch = list(chunks(full_list, batch_size)) 
        batch_size=1
    
    # If start_from is added crop the list
    list_of_all_ids = [item.sequence_id for item in full_list]
    if(start_from is not None):
        assert start_from in list_of_all_ids, f"The sequence_id {start_from} you specified as start from does not correspond to an actual sequence_id in the data"
        start_id = list_of_all_ids.index(start_from)
    else:
        start_id = 0
    # df=pd.DataFrame(columns=['bone', 'model', 's2m_mean', 's2m_max', 'm2s_mean', 'm2s_max'])
    for job in full_list[start_id:]:
        if job.sequence_id not in os.listdir(os.path.join(output_folder,job.gender)):
            continue
        sequence_id_, gender_ = job.sequence_id, job.gender
        
        print()
        print(f"Processing {sequence_id_} from gender: {gender_} out of path {dataset_path}")
        print()
        skel_inf = skeletonInference(dataset_path, sequence_id_, output_folder, description, threads, debug, gender_, just_fit_skel, device,)
        
        skel_inf.compute_metrics(type='distance')


def generate_boxplots(dataset_path,  output_folder, metric, description='', threads=1, debug=False,  exclude= None, device='cpu'):
    # Parse for each gender
    data = {'male': [], 'female': []}
    for gender in ['female', 'male']:
        list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, gender)))
        # Initialize metrics
        for j,model in enumerate(['osso', 'skel','new-skel']):
            for i,bone in enumerate(colour_bones):
                for sid in list_of_sids:
                    if(exclude is not None):
                        if sid in exclude:
                            continue
                    if sid not in os.listdir(os.path.join(output_folder,gender)):
                        continue
                    # Set Up skeleton inference
                    just_fit_skel = True
                    skel_inf = skeletonInference(dataset_path, sid, output_folder, description, threads, 
                                                debug, gender, just_fit_skel, device,)
                    try:
                        distances = pd.read_csv(skel_inf.get_metric_file_path('distance', gender, sid,'csv'),index_col=0,skiprows=1, sep='\t')
                        data[gender].append({'distance':distances.loc[(distances['bone']==bone)&(distances['model']==model),metric].values[0],
                                             'model': model,
                                              'bone': bone, })
                        # Get results path
                        # distances = np.load(skel_inf.get_metric_file_path('distance', gender, sid, "npz"), allow_pickle=True)
                        # data_struct = []
                        # for arr in distances.files:
                        #     data_struct.append(distances[arr].item())
                        # data[gender].append({'distance': data_struct[2*i+j]['metrics_mm'][metric],
                        #                     'model' : model,
                        #                     'bone' : bone,})
                    except Exception as e:
                        print(f" Bone {bone} from subject {sid} from {gender} skipped!")
                        #print(traceback.format_exc())
    df=pd.DataFrame(data['male'])
    print(tabulate(df, headers='keys', tablefmt='psql'))
    df=pd.concat([df,pd.DataFrame(data['female'])]).reset_index(drop=True)
    sns.set(style="darkgrid")
    ax = sns.boxplot(x="bone", 
                y="distance",
                hue="model", 
                palette=["r", "b", "g"],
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
    parser.add_argument("--sequence_id", "-sid", type=str, required=True)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male','None'], )
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--batch_size", "-bs", type=int, default=2, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    parser.add_argument("--just_fit_skel", action="store_true", required=False, help="Stop at skeletohn fitting step")
    parser.add_argument("--start_from", "-sm", type=str, default=None, required=False, help="STart from this sequence_id to avoid needless recomputing of metrics and such")
    
    args = parser.parse_args()
    
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(**vars(args), device=device)
    for metric in ['s2m_mean', 's2m_max', 'm2s_mean', 'm2s_max']:
        generate_boxplots(dataset_path = args.dataset_path,output_folder=args.output_folder, device=device, metric=metric) 