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


def main(dataset_path, sequence_id, force_recompute, output_folder, description, threads, debug, gender, just_fit_skel, batch_size, start_from, device='cpu', metrics=[]):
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
    for metric in metrics:
        if f'{metric}_male.csv' in os.listdir(output_folder):
            os.remove(os.path.join(output_folder, f'{metric}_male.csv'))
        if f'{metric}_female.csv' in os.listdir(output_folder):
            os.remove(os.path.join(output_folder, f'{metric}_female.csv'))
    for job in full_list[start_id:]:
        if job.sequence_id not in os.listdir(os.path.join(output_folder,job.gender)):
            continue
        sequence_id_, gender_ = job.sequence_id, job.gender
        
        print()
        print(f"Processing {sequence_id_} from gender: {gender_} out of path {dataset_path}")
        print()
        skel_inf = skeletonInference(dataset_path, sequence_id_, output_folder, description, threads, debug, gender_, just_fit_skel, device,)
        for metric in metrics:
            skel_inf.compute_metrics(type=metric, F=force_recompute)
            n=pd.read_csv(skel_inf.get_metric_file_path(metric, gender_, sequence_id_,'csv'),index_col=0,skiprows=1, sep='\t')
            if f'{metric}_{gender_}.csv' not in os.listdir(output_folder):
                n.to_csv(os.path.join(output_folder,f'{metric}_{gender_}.csv'))
            else:
                df=pd.read_csv(os.path.join(output_folder,f'{metric}_{gender_}.csv'),index_col=0)
                df=pd.concat([df,n]).reset_index(drop=True)
                df.to_csv(os.path.join(output_folder,f'{metric}_{gender_}.csv'))


def generate_boxplots(dataset_path,  output_folder, metric, key='',description='', threads=1, debug=False,  exclude= None, device='cpu'):
    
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
                        distances = pd.read_csv(skel_inf.get_metric_file_path(key, gender, sid,'csv'),index_col=0,skiprows=1, sep='\t')
                        data[gender].append({'distance':distances.loc[(distances['bone']==bone)&(distances['model']==model),metric].values[0],
                                             'model': model,
                                              'bone': bone, })
                    except Exception as e:
                        print(f" Bone {bone} from subject {sid} from {gender} skipped!")
                        #print(traceback.format_exc())
        df=pd.DataFrame(data[gender])
        df.rename({'new-skel': 'ours'}, inplace=True)
        # print(tabulate(df, headers='keys', tablefmt='psql'))
        # df=pd.concat([df,pd.DataFrame(data['female'])]).reset_index(drop=True)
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
        plt.title(f"Box Plot of OSSO/SKEL prediction {key} to GT for {gender}")

        # Add labels to the axes
        plt.ylabel(f"Distance {metric} in (mm)")
        plt.xlabel("Bone groups")
        # Sometimes ou just love Python for doing unhinged stuff like this!
        #[plt.vlines(x=x+.5, ymin=df['distance'].min(), ymax=df['distance'].max(), colors='green', ls=':', lw=2,) for x in ax.get_xticks()]
        plt.savefig(os.path.join(output_folder,f"{key}_{gender}_{metric}.pdf"), format="pdf", bbox_inches="tight")
        #plt.show()
        plt.clf()

def generate_LATEX(metrics, output_folder):
    models=['skel','osso','new-skel']
    for metric in metrics.keys():
        with open(os.path.join(output_folder,f'LATEX_{metric}.txt'),'w') as latex:
            latex.write('\\begin{table}[]\n')
            latex.write('\\centering\n')
            latex.write('\\begin{tabular}{@{}ccccccccc@{}}\n')
            latex.write('\\toprule\n')
        df_male = pd.read_csv(os.path.join(output_folder,f'{metric}_male.csv'),index_col=0)
        df_female = pd.read_csv(os.path.join(output_folder,f'{metric}_female.csv'),index_col=0)
        with open(os.path.join(output_folder,f'LATEX_{metric}.txt'),'a') as latex:
            if metric == 'distance':
                s=r" & \multicolumn{4}{c}{male} & \multicolumn{4}{c}{female} \\ \midrule"
                s+='\n'
                latex.write(s)
                s=r'Statistics & Mean & Max & Std & Median & Mean & Max & Std & Median \\'
                s+='\n'
                latex.write(s)

            else:
                s=' & '
                s+=' & '.join([e.replace('_',' ') for e in df_male.columns[2:]])
                s+=r" \\ \midrule"
                latex.write(s)
                latex.write('\n')
            for i,model in enumerate(models):
                if model=='new-skel':
                    s='OURS &'
                else:
                    s=f'{model.upper()} & '

                sub_df = df_male.loc[df_male['model']==model,metrics[metric]]
                s+=' & '.join(str(round(e, 1)) for e in sub_df.mean())
                s+=' & '
                sub_df = df_female.loc[df_female['model']==model,metrics[metric]]
                s+=' & '.join(str(round(e, 1)) for e in sub_df.mean())
                s+=r" \\ "
                latex.write(s)
                if i==len(models)-1:

                    latex.write('\\bottomrule')
                latex.write('\n')
            latex.write('\\end{tabular}\n')
            latex.write('\\end{table}\n')




    return

if __name__ == "__main__":
    def str2bool(v):
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')
 
    parser = argparse.ArgumentParser()
    # TODO : Implement testing of various metrics that could be added by having for loop in the functions with potential new metrics
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--sequence_id", "-sid", type=str, required=True)
    parser.add_argument('-F', '--force_recompute', action='store_true',required=False)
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
    # Store the name of the dataframe columns of interest
    metrics = {'distance':['s2m_mean', 's2m_max', 's2m_std', 's2m_median'],}
    
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    main(**vars(args), device=device, metrics = metrics.keys())
    for key in metrics.keys():
        for metric in metrics[key]:
            generate_boxplots(dataset_path = args.dataset_path,output_folder=args.output_folder, device=device, metric=metric, key=key)

    generate_LATEX(metrics, args.output_folder)