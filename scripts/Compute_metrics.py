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
import pickle
import json
import torch
import numpy as np
from mri_bones.core.skeleton_inf import skeletonInference,skeletonInference_v2
from mri_bones.utils.misc import chunks, _job
from mri_bones.utils.bones import colour_bones
from glob import glob
from tqdm import tqdm


from scipy.stats import t
from scipy import stats


from statannot import add_stat_annotation


def main(dataset_path, sequence_id, force_recompute, output_folder, optim_config, description, threads, debug, gender, just_fit_skel, batch_size, start_from, hit_path, device='cpu', metrics_list=[],test_set = [], models_to_test = []):
    # TODO: for now the skeleton inference and metric computation (distance and BBx) is sequential
    
    #-------------------------------------------------------------------------------------------
    # Split you data into chunks
    full_list = []
    process_batch = []
    if(sequence_id == "all"):
        # Parse entire datase
        for set in ['train', 'test']:
            for gender in ['female', 'male']:
                list_of_sids = sorted([j for j in os.listdir(os.path.join(dataset_path, set, gender)) if os.path.isdir(os.path.join(dataset_path, gender,set, j))])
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
    if type(optim_config) == str:
        optim_config = [optim_config]
    for job in full_list[start_id:]: # TODO
        
        if job.sequence_id not in os.listdir(os.path.join(output_folder,job.gender)):
            continue
        if job.sequence_id not in test_set and len(test_set)!=0:
            continue
        
        sequence_id_, gender_ = job.sequence_id, job.gender
        
        if gender_ == 'female':
            models_to_test = ['osso', 'skel', 'skel_dj_female_lin_regressor']
        else:
            models_to_test = ['osso', 'skel', 'skel_dj_male_lin_regressor']
        
        print()
        print(f"Processing {sequence_id_} from gender: {gender_} out of path {dataset_path}")
        print()
        skel_inf = skeletonInference_v2(dataset_path, sequence_id_, output_folder, description, threads, debug, gender_, just_fit_skel, device = device,)
        for metric in metrics_list:
            if metric=='skel_optim_distance' and not set(optim_config).issubset(set(os.listdir(
                                                          os.path.join(output_folder,gender_,sequence_id_)
                                                      ))):
                print(f'The metric {metric} was not used because some folders are missing for {sequence_id_}')
                continue
            if metric == 'skel_optim_distance' and os.path.exists(skel_inf.get_metric_file_path(metric, gender_, sequence_id_,'csv')) and not force_recompute:
                continue

            skel_inf.compute_metrics(type=metric, F=force_recompute, optim_config = optim_config, hit_path = hit_path)
    
def compute_pvalues(dataset_path: str, output_path: str):
    from visualization.pvalues import interpret_p_value, calculate_degrees_of_freedom, calculate_p_value, calculate_t_score    
    from scipy.stats import t
    from scipy import stats

    genders = ['male', 'female']
    methods = ['osso', 'skel_skin_lin_regressor', 'skel']
    male_paths = glob(os.path.join(output_path, 'male', '**', 'results'))
    female_paths = glob(os.path.join(output_path, 'female', '**', 'results'))

    male_test_splits = os.path.join(dataset_path,'male', 'test.txt')
    female_test_splits = os.path.join(dataset_path,'female', 'test.txt')

    with open(male_test_splits, 'r+') as f:
        male_test_sids = [line.rstrip() for line in f]
    #male_test_sids = [line.split('male_')[1].split('.')[0] for line in male_test_sids]

    with open(female_test_splits, 'r+') as f:
        female_test_sids = [line.rstrip() for line in f]
    #female_test_sids = [line.split('male_')[1].split('.')[0] for line in female_test_sids]

    male = {}
    male_pval_dict = {}
    for m in methods:
        tibia = []
        pelvis = []
        femur = []
        radius = []
        humerus = []
        for idx, p in enumerate(male_paths):
            sid = os.path.basename(os.path.dirname(p))
            if sid not in male_test_sids:
                continue
            f = os.path.join(p, f'metrics_bone_distances_{m}.pickle')
            if m == 'skel_skin_lin_regressor':
                f = os.path.join(p, f'metrics_distance_new-skel.pickle')
            with open(f, 'rb') as pickle_file:
                results = pickle.load(pickle_file)
            tibia.append(np.asarray(results['Tibia-Fibula']).mean())
            pelvis.append(np.asarray(results['Pelvis']).mean())
            femur.append(np.asarray(results['Femur']).mean())
            radius.append(np.asarray(results['Radius-Ulna']).mean())
            humerus.append(np.asarray(results['Humerus']).mean())
        male[m] = {
            'Tibia-Fibula': np.asarray(tibia),
            'Pelvis': np.asarray(pelvis),
            'Femur': np.asarray(femur),
            'Radius-Ulna': np.asarray(radius),
            'Humerus': np.asarray(humerus)
        }

    print("###########")
    print("For MALES:")
    print("###########")
    print()
    p_males = {}
    for m in methods:
        if m == 'skel_skin_lin_regressor':
            continue
        sample1 = male['skel_skin_lin_regressor']
        sample2 = male[m]
        male_pval_dict[m] = {}
        print("##############################################################")
        print(f"p-values for each bone for skel_skin_lin_regressor and {m}:")
        for bone in ['Tibia-Fibula', 'Pelvis', 'Femur', 'Radius-Ulna', 'Humerus']:
            t_stat, p_value = stats.ttest_rel(sample1[bone], sample2[bone])
            #t_stat, p_value = stats.wilcoxon(sample1[bone], sample2[bone])
            #p_males[m] = p_value
            result = interpret_p_value(p_value)
            print(f"{bone}: {p_value}")
            male_pval_dict[m][bone] =  p_value
            print(result)
            print()
        print("##############################################################")
        print()
        print()
    female_pval_dict = {}
    female = {}
    for m in methods:
        tibia = []
        pelvis = []
        femur = []
        radius = []
        humerus = []
        for idx, p in enumerate(female_paths):
            sid = os.path.basename(os.path.dirname(p))
            if sid not in female_test_sids:
                continue
            f = os.path.join(p, f'metrics_bone_distances_{m}.pickle')
            if m == 'skel_skin_lin_regressor':
                f = os.path.join(p, f'metrics_distance_new-skel.pickle')
            with open(f, 'rb') as pickle_file:
                results = pickle.load(pickle_file)
            tibia.append(np.asarray(results['Tibia-Fibula']).mean())
            pelvis.append(np.asarray(results['Pelvis']).mean())
            femur.append(np.asarray(results['Femur']).mean())
            radius.append(np.asarray(results['Radius-Ulna']).mean())
            humerus.append(np.asarray(results['Humerus']).mean())
        female[m] = {
            'Tibia-Fibula': np.asarray(tibia),
            'Pelvis': np.asarray(pelvis),
            'Femur': np.asarray(femur),
            'Radius-Ulna': np.asarray(radius),
            'Humerus': np.asarray(humerus)
        }

    print("###########")
    print("For FEMALES:")
    print("###########")
    print()
    for m in methods:
        if m == 'skel_skin_lin_regressor':
            continue
        sample1 = female['skel_skin_lin_regressor']
        sample2 = female[m]
        female_pval_dict[m] = {}
        print("##############################################################")
        print(f"p-values for each bone for skel_skin_lin_regressor and {m}:")
        for bone in ['Tibia-Fibula', 'Pelvis', 'Femur', 'Radius-Ulna', 'Humerus']:
            t_stat, p_value = stats.ttest_rel(sample1[bone], sample2[bone])
            #t_stat, p_value = stats.wilcoxon(sample1[bone], sample2[bone])
            #p_males[m] = p_value
            result = interpret_p_value(p_value)
            print(f"{bone}: {p_value}")
            female_pval_dict[m][bone] =  p_value
            print(result)
            print()
        print("##############################################################")
        print()
        print()


    with open(os.path.join(output_path, 'pvalues_male.json'), 'w') as fp:
        json.dump(male_pval_dict, fp)
    with open(os.path.join(output_path, 'pvalues_female.json'), 'w') as fp:
        json.dump(female_pval_dict, fp)    

     
def generate_boxplots(dataset_path,  output_folder, metric, key='',description='', threads=1, debug=False,  exclude= None, device='cpu', test_set=None):
    
    # Parse for each gender
    data = {'male': [], 'female': []}
    for gender in ['female', 'male']:
        list_of_sids = sorted(os.listdir(os.path.join(args.dataset_path, gender)))
        # Initialize metrics
        for j,model in enumerate(['osso', 'skel','new-skel', 'hit', 'osso_whole', 'skel_whole', 'new-skel_whole']):
            for i,bone in enumerate(colour_bones):
                for sid in list_of_sids:
                    if not os.path.isdir(os.path.join(args.dataset_path, gender, sid)):
                        continue
                    if(exclude is not None):
                        if sid in exclude:
                            continue
                    if sid not in os.listdir(os.path.join(output_folder,gender)):
                        continue
                    if sid not in test_set and len(test_set)!=0:
                        continue
                    # Set Up skeleton inference
                    just_fit_skel = True
                    skel_inf = skeletonInference(dataset_path, sid, output_folder, description, threads, 
                                                debug, gender, just_fit_skel, device,)
                    
                    try:
                        distances = pd.read_csv(skel_inf.get_metric_file_path(key, gender, sid,'csv'),index_col=0,skiprows=1, sep='\t')
                        
                        
                        data[gender].append({'distance':distances.loc[(distances['bone']==bone)&(distances['model']==model),distances.columns.str.contains(metric)].values[0][0],
                                             'model': model,
                                              'bone': bone, })
                        
                    except Exception as e:
                        print(f" Bone {bone} from subject {sid} from {gender} skipped!")
                        #print(traceback.format_exc())
        df=pd.DataFrame(data[gender])
        df['model']=df['model'].str.upper()
        df['model']=df['model'].str.replace('NEW-SKEL','ours')
        # print(tabulate(df, headers='keys', tablefmt='psql'))
        # df=pd.concat([df,pd.DataFrame(data['female'])]).reset_index(drop=True)
        sns.set(style="darkgrid")
        print(metric); print(gender); print(df.groupby('model').describe())
        # Save table
        from tabulate import tabulate
        table = tabulate(
                df.groupby('model').describe(),
                headers=df.groupby('model').describe().columns,
                floatfmt=".5f",
                showindex=True,
                tablefmt="psql",
            )
        if(metric == 'mean'):
            file_txt = open(os.path.join(output_folder, f"metrics_reproduceable_{gender}.txt"), 'w')
            file_txt.write(table)
            print(table)
            file_txt.close()
        
        # Remove whole
        df = df[df['model']!='ours_WHOLE']
        df = df[df['model']!='SKEL_WHOLE']
        df = df[df['model']!='OSSO_WHOLE']
        df = df[df['model']!='HIT']
        
        # Pvalues
        if('MPI' not in os.environ):
            json_file_female = os.path.join(output_folder, 'pvalues_female.json')
            json_file_male = os.path.join(output_folder, 'pvalues_male.json')
            p_male = json.load(open(json_file_male, 'r'))
            p_female = json.load(open(json_file_female, 'r'))
        
        def convert_pvalue_to_asterisks(pvalue):
            if pvalue <= 0.0001:
                return "****"
            elif pvalue <= 0.001:
                return "***"
            elif pvalue <= 0.01:
                return "**"
            elif pvalue <= 0.05:
                return "*"
            return "ns"
        
        # Boxplots
        ax = sns.boxplot(x="bone", 
                    y="distance",
                    hue="model", 
                    palette=["r", "b", "g"],
                    data=df,
                    width=0.6,
                    showmeans=False,
                    showfliers=False)

        # Add a title
        #plt.title(f"Box Plot of OSSO/SKEL prediction {key} to GT for {gender}")

        # Add labels to the axes
        plt.ylabel(f"Distance {metric} in (mm)")
        plt.xlabel("Bone groups")
        # Sometimes ou just love Python for doing unhinged stuff like this!
        #[plt.vlines(x=x+.5, ymin=df['distance'].min(), ymax=df['distance'].max(), colors='green', ls=':', lw=2,) for x in ax.get_xticks()]
        plt.savefig(os.path.join(output_folder,f"{key}_{gender}_{metric}.pdf"), format="pdf", bbox_inches="tight")
        #plt.show()
        plt.clf()


def generate_boxplots_skel_optim(dataset_path,  output_folder, metric, key='',description='', threads=1, debug=False,  exclude= None, device='cpu'):
    data = {'male': [], 'female': []}
    global_df = None
    for gender in ['female', 'male']:
        list_of_sids = sorted(os.listdir(os.path.join(dataset_path, gender)))
        # Initialize metrics  
        for sid in list_of_sids:
            if not os.path.isdir(os.path.join(dataset_path, gender, sid)):
                continue
            if(exclude is not None):
                if sid in exclude:
                    continue
            if sid not in os.listdir(os.path.join(output_folder,gender)):
                continue
            just_fit_skel = True
            try:
                skel_inf = skeletonInference(dataset_path, sid, output_folder, description, threads, 
                                                    debug, gender, just_fit_skel, device = device,)
                distances = pd.read_csv(skel_inf.get_metric_file_path(key, gender, sid,'csv'),skiprows=0, index_col=0)
            except:
                print(f'Distance file not available for {gender}/{sid}')
                continue
            for i in distances.index:
                for j in distances.columns:
                    if i == metric:
                        data[gender].append({'distance':distances.loc[i,j],
                                                    'model': j,
                                                    'stat': i, })
        df=pd.DataFrame(data[gender])
        if global_df is None:
            global_df = df.copy()
        else:
            global_df = pd.concat([global_df, df])
        df['model'] = df['model'].str.replace('results_optim_','')
        df['model'] = df['model'].str.replace('JointsDisplacement_Poses_','')
        df['model'] = df['model'].str.replace('Betas_with_skin','Skin')
        df = df.sort_values('model')
        sns.set_theme(style="darkgrid")
        ax = sns.boxplot(x="model", 
                    y="distance",
                    hue='model',
                    palette=["r",],
                    data=df,
                    width=0.6,
                    showmeans=False,
                    legend=False,
                    showfliers=False)

        # Add a title
        plt.title(f"Box Plot of the {metric} distances to GT for multiple SKEL optimisation for {gender}")

        plt.ylabel("Distance in (mm)")
        plt.xlabel('Optimisation function used')
        plt.xticks(rotation=90)
        plt.savefig(os.path.join(output_folder,f"{key}_{gender}_{metric}.pdf"), format="pdf", bbox_inches="tight")
        # plt.show()
        plt.clf()
    if metric == 'mean':
        ax = sns.boxplot(x="model", 
                        y="distance",
                        hue='stat',
                        palette=["r",],
                        data=global_df.loc[global_df['model']=='results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization'],
                        width=0.6,
                        showmeans=False,
                        legend=True,
                        showfliers=False)
        ax.set(xlabel = None)
        ax.set(ylabel = 'Distance in mm')
        ax.set_xticklabels([])
        plt.savefig(os.path.join(output_folder,"skin_surface_regularization_both_gender.pdf"), format="pdf", bbox_inches="tight")


def generate_LATEX(metrics, output_folder, exclude, test_set, models_to_test, hit_path):
    def get_data_s2m(gender, metric, model):
        data=[]
        mean_list = []
        if gender == 'female':
            model = 'skel_dj_female_lin_regressor'
        else:
            model = 'skel_dj_male_lin_regressor'
        for patient in sorted(os.listdir(os.path.join(output_folder, gender))):
            if not os.path.isdir(os.path.join(output_folder, gender)):
                 continue
            if f"metrics_{metric}_{model}.pickle" not in os.listdir(os.path.join(output_folder,gender,patient,'results'))  and metric != 'mean_distances':
                continue
            if patient not in test_set or patient in exclude:
                continue
            
            if metric != 'mean_distances':
                with open(os.path.join(output_folder,gender,patient,'results',f"metrics_{metric}_{model}.pickle"),'rb') as handle:
                        p = pickle.load(handle)
            else:
                with open(os.path.join(output_folder,gender,patient,'results',f"metrics_skel_distances_{model}.pickle"),'rb') as handle:
                        p = pickle.load(handle)
            if metric=='bone_distances':
                for key in p.keys():
                    
                    data.extend(p[key])
            elif metric == 'skel_distances':
                
                data.extend(p.tolist())
            else:
                mean_list.append(np.mean(p.tolist()))

        if len(data)==0:
            data=0
        if metric == 'mean_distances':
            mean, mx, std, mn = np.mean(mean_list), np.max(mean_list), np.std(mean_list), np.median(mean_list)
        else:
            mean, mx, std, mn = np.mean(data), np.max(data), np.std(data), np.median(data)
        return mean, mx, std, mn
    

    def get_data_joint(gender, metric, model):
        data=[]
        for patient in sorted(os.listdir(os.path.join(output_folder, gender))):
            
            if f"metrics_{metric}_{gender}_{patient}.csv" not in os.listdir(os.path.join(output_folder,gender,patient,'results')) or patient in exclude:
                continue
            if patient not in test_set:
                continue
            df = pd.read_csv(os.path.join(output_folder,gender,patient,'results',f"metrics_{metric}_{gender}_{patient}.csv"), skiprows=1,index_col=0,sep='\t')
            data.append(df.loc[df['model']==model,'Distance'].values[0])
        mean, mx, std, min = np.mean(data), np.max(data), np.std(data), np.min(data)
        return mean, mx, std, min
    
    
    
    new_metrics = list(metrics.keys())

    if 'distance' in new_metrics:
        new_metrics.remove('distance')
        new_metrics.extend(['skel_distances', 'bone_distances', 'mean_distances'])
    for metric in new_metrics:
        if metric=='skel_optim_distance':
            continue
        with open(os.path.join(output_folder,f'LATEX_{metric}.tex'),'w') as latex:
            latex.write('\\begin{table}[]\n')
            latex.write('\\centering\n')
            latex.write('\\begin{tabular}{@{}cccccccccccc@{}}\n')
            latex.write('\\toprule\n')
        with open(os.path.join(output_folder,f'LATEX_{metric}.tex'),'a') as latex:
            if metric == 'skel_distances' or metric == "bone_distances" or metric == 'joint_distance' or metric == 'mean_distances':
                s=r" & \multicolumn{5}{c}{Female} & & \multicolumn{5}{c}{Male} \\ \cmidrule(lr){2-6} \cmidrule(l){8-12} "
                s+='\n'
                latex.write(s)
                s=r' & Mean & Std & & Median & Max & & Mean & Std & & Median & Max \\ \midrule'
                s+='\n'
                latex.write(s)

            else:
                s=' & '
                s+=' & '.join([e.replace('_',' ') for e in metrics[metric]])
                s+=r" \\ \midrule"
                latex.write(s)
                latex.write('\n')
        if metric == 'skel_distances' or metric == "bone_distances" or metric == 'mean_distances':
            if hit_path is not None and (metric == 'skel_distances' or metric == 'mean_distances'):
                models = models_to_test.copy()
                models.append('hit')
                try:
                    models[1], models[2], models[3] = models[3], models[1], models[2]
                except:
                    pass
            else:
                models = models_to_test.copy()
            
            for i,model in enumerate(models):
                
                mean_female, mx_female, std_female, median_female = get_data_s2m('female', metric,model)
                mean_male, mx_male, std_male, median_male = get_data_s2m('male', metric, model)
                with open(os.path.join(output_folder,f'LATEX_{metric}.tex'),'a') as latex:
                    if model=='skel_skin_lin_regressor':
                        s=r'\SKELP & '
                    elif model=='hit':
                        s=r'\HIT & '
                    else:
                        m = model.replace('_',' ')
                        s=f'{m.upper()} & '
                    s+=' & '.join(str(round(e, 1)) for e in [mean_female, std_female])
                    s+=' & & '
                    s+=' & '.join(str(round(e, 1)) for e in [median_female, mx_female])
                    s+=' & & '
                    
                    s+=' & '.join(str(round(e, 1)) for e in [mean_male, std_male])
                    s+=' & & '
                    s+=' & '.join(str(round(e, 1)) for e in [median_male, mx_male])
                    s+=r" \\ "
                    latex.write(s)
                    if i==len(models)-1:

                        latex.write('\\bottomrule')
                    latex.write('\n')
        elif metric=='joint_distance':
            
            models = models_to_test.copy()
            for i,model in enumerate(models):
                if model == 'osso':
                    continue
                mean_female, mx_female, std_female, median_female = get_data_joint('female', 'joint_distance',model)
                mean_male, mx_male, std_male, median_male = get_data_joint('male', 'joint_distance',model)
                with open(os.path.join(output_folder,f'LATEX_{metric}.tex'),'a') as latex:
                    if model=='skel_skin_lin_regressor':
                        s='OURS &'
                    else:
                        s=f'{model.upper()} & '
                    s+=' & '.join(str(round(e, 1)) for e in [mean_female, std_female])
                    s+=' & & '
                    s+=' & '.join(str(round(e, 1)) for e in [median_female, mx_female])
                    s+=' & & '
                    
                    s+=' & '.join(str(round(e, 1)) for e in [mean_male, std_male])
                    s+=' & & '
                    s+=' & '.join(str(round(e, 1)) for e in [median_male, mx_male])
                    s+=r" \\ "
                    latex.write(s)
                    if i==len(models)-1:

                        latex.write('\\bottomrule')
                    latex.write('\n')
        with open(os.path.join(output_folder,f'LATEX_{metric}.tex'),'a') as latex:
            latex.write('\\end{tabular}\n')
            if metric == 'distance':
                latex.write('\\caption{Mean, standard deviation, median and max distances, in mm, \
                            between the test set bone ground truth point-clouds and the predicted meshes.}')
                latex.write('\n')
                latex.write('\\label{table:PCdistance}\n')
            elif metric=='joint_distance':
                latex.write('\\label{table:Jointdistance}\n')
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
    # TODO : DOCUMENTATION on everything
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--sequence_id", "-sid", type=str, required=True)
    #parser.add_argument("--path_skelpp", "-skel_pp", type=str, required=False)
    parser.add_argument('-F', '--force_recompute', action='store_true',required=False)
    parser.add_argument("--output_folder", "-o", type=str, default='./output', required=False)
    parser.add_argument("--optim_config", "-oc", type=str, default='results_optim_JointsDisplacement', nargs='+',required=False)
    parser.add_argument("--description", "-d", type=str, default="", required=False,
                        help="Optional description to add to the output file.")
    parser.add_argument('-g', '--gender', help='Gender of the subject to infer', required=True, choices=['female', 'male','None'], )
    parser.add_argument("--threads", "-t", type=int, default=1, required=False)
    parser.add_argument("--batch_size", "-bs", type=int, default=2, required=False)
    parser.add_argument("--debug", action="store_true", required=False)
    parser.add_argument("--just_fit_skel", action="store_true", required=False, help="Stop at skeleton fitting step")
    parser.add_argument("--start_from", "-sm", type=str, default=None, required=False, help="STart from this sequence_id to avoid needless recomputing of metrics and such")
    parser.add_argument("--hit_path", "-hit", type=str, default=None, required=False, help="The path where the HIT prediction are located")
    parser.add_argument("--metrics", "-m", type=str, default='distance', nargs='+',required=False, choices = ['distance', 'skel_optim_distance', 'joint_distance'])
    args = parser.parse_args()

    if('MPI' not in os.environ):
        with open(os.path.join('data','blacklist.txt'),'r') as file:
            exclude = file.read()
            exclude = exclude.split('\n')
        with open(os.path.join(args.dataset_path,'male', 'test.txt'),'r') as file:
            test_set = file.read()
            test_set = test_set.split('\n')
        with open(os.path.join(args.dataset_path,'female', 'test.txt'),'r') as file:
            test_set.extend(file.read().split('\n'))
    else:
        exclude = []
        test_set = []

    # Store the name of the dataframe columns of interest
    metric_name = {'distance':['mean', 'max', 'std', 'median'], 'skel_optim_distance':['mean','max'], 'joint_distance':['Distance']}
    metrics_list = {}
    m = args.metrics
    if type(m)==str:
        m = [m]
    for i in m:
        metrics_list[i]= metric_name[i]
    del args.metrics #Remove useless metrics now that the variable is assigned in a dictionnary
    metrics = {'distance':['mean', 'max', 'std', 'median']}
    # DO NOT PUT HIT IN LIST OF MODELS TO TEST, only specify the HIT data path in script call
    #models_to_test = ['osso', 'skel', 'skel_skin_lin_regressor'] #['osso', 'skel', 'skel_skin_lin_regressor',  ] # 'refined_data' Regular models to test with the name of the folder in which they can be found for the distance metric
    # Add device
    #device = 'cpu'
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    compute_metrics = True
    if compute_metrics:
        main(**vars(args), device=device, metrics_list = metrics_list.keys(), test_set=test_set,)
    
    for key in metrics.keys():
        if key == 'distance':
            for metric in metrics[key]:
                json_file_female = os.path.join(args.output_folder, 'pvalues_female.json')
                json_file_male = os.path.join(args.output_folder, 'pvalues_male.json')
                if(os.path.exists(json_file_male) and os.path.exists(json_file_female) and not args.force_recompute):
                    print(f"Loading cached p_values from {json_file_female} and {json_file_male}")
                else:      
                    compute_pvalues(dataset_path=args.dataset_path, output_path=args.output_folder)
                generate_boxplots(dataset_path = args.dataset_path,output_folder=args.output_folder, exclude=exclude, device=device, metric=metric, key=key,test_set=test_set)
        elif key ==  'skel_optim_distance':
            for metric in metrics_list[key]:
                generate_boxplots_skel_optim(dataset_path = args.dataset_path,output_folder=args.output_folder,  exclude=exclude, device=device, metric=metric, key=key)

    #generate_LATEX(metrics_list, args.output_folder, exclude, test_set, models_to_test, args.hit_path)

