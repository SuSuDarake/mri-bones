from Compute_metrics import main, generate_boxplots, generate_boxplots_skel_optim
import os
import torch

dataset_path = "/home/lchallie/Documents/Datasets/subdataset/"
output_folder = dataset_path
sequence_id = 'all'
force_recompute = True
optim_config = ["results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization","results_optim_two_stage", "results_optim_JointsDisplacement", "results_optim_JointsDisplacement_Poses_Betas","results_optim_JointsDisplacement_Poses_Betas_hierarchical"]
description = ''
threads = 1
debug = False
gender = 'None'
just_fit_skel = False
batch_size = 2
start_from = None
hit_path = '/home/lchallie/Documents/Datasets/HIT/'
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
models_to_test = ['osso', 'skel', 'skel_skin_lin_regressor', 'skel_2s_lin_regressor']

with open(os.path.join('data_processing','data','blacklist.txt'),'r') as file:
        exclude = file.read()
        exclude = exclude.split('\n')
with open(os.path.join('joint_reg','data','v2','splits_hit','male', 'test.txt'),'r') as file:
    test_set = file.read()
    test_set = test_set.split('\n')
with open(os.path.join('joint_reg','data','v2','splits_hit', 'female', 'test.txt'),'r') as file:
    test_set.extend(file.read().split('\n'))

metric_name = {'distance':['mean', 'max', 'std', 'median'], 'skel_optim_distance':['mean','max'], 'joint_distance':['Distance']}
metrics_list = {}
m = ["distance","skel_optim_distance"]
if type(m)==str:
    m = [m]
for i in m:
    metrics_list[i]= metric_name[i]

main(dataset_path, sequence_id, force_recompute, output_folder, optim_config, description, threads, 
     debug, gender, just_fit_skel, batch_size, start_from, 
     hit_path, device, metrics_list.keys(),test_set, models_to_test)

for key in metrics_list.keys():
        if key == 'distance':
            for metric in metrics_list[key]:
                
                generate_boxplots(dataset_path = dataset_path,output_folder = output_folder, 
                                  exclude=exclude, test_set=test_set, models_to_test=models_to_test, 
                                  device=device, metric=metric, key=key)
        elif key ==  'skel_optim_distance':
            for metric in metrics_list[key]:
                generate_boxplots_skel_optim(dataset_path = dataset_path,
                                             output_folder = output_folder,  
                                             exclude=exclude, device=device, metric=metric, key=key)