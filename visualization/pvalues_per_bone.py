import os
from glob import glob
from tqdm import tqdm
import pickle
import numpy as np
from scipy.stats import t
from scipy import stats
import matplotlib.pyplot as plt

# Step 5: Interpret the p-value
def interpret_p_value(p_value, alpha=0.05):
    if p_value < alpha:
        return "Reject the null hypothesis. Statistically significant difference."
    else:
        return "Fail to reject the null hypothesis. No statistically significant difference."


root = "/morpheo-nas/varora/mounted/geyser/output_machann/"
genders = ['male', 'female']
methods = ['osso', 'skel_skin_lin_regressor', 'skel']
male_paths = glob(os.path.join(root, 'male', '**', 'results'))
female_paths = glob(os.path.join(root, 'female', '**', 'results'))

male_test_splits = os.path.join(root, 'hit_splits', 'male', 'test.txt')
female_test_splits = os.path.join(root, 'hit_splits', 'female', 'test.txt')

male_test_splits = "/home/varora/PythonProjects/mri-bones/joint_reg/data/v2/splits_hit/male/test.txt"
female_test_splits = "/home/varora/PythonProjects/mri-bones/joint_reg/data/v2/splits_hit/female/test.txt"


with open(male_test_splits, 'r+') as f:
    male_test_sids = [line.rstrip() for line in f]
#male_test_sids = [line.split('male_')[1].split('.')[0] for line in male_test_sids]

with open(female_test_splits, 'r+') as f:
    female_test_sids = [line.rstrip() for line in f]
#female_test_sids = [line.split('male_')[1].split('.')[0] for line in female_test_sids]


male = {}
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
    print("##############################################################")
    print(f"p-values for each bone for skel_skin_lin_regressor and {m}:")
    for bone in ['Tibia-Fibula', 'Pelvis', 'Femur', 'Radius-Ulna', 'Humerus']:
        t_stat, p_value = stats.ttest_rel(sample1[bone], sample2[bone])
        #t_stat, p_value = stats.wilcoxon(sample1[bone], sample2[bone])
        #p_males[m] = p_value
        result = interpret_p_value(p_value)
        print(f"{bone}: {p_value}")
        print(result)
        print()
    print("##############################################################")
    print()
    print()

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
    print("##############################################################")
    print(f"p-values for each bone for skel_skin_lin_regressor and {m}:")
    for bone in ['Tibia-Fibula', 'Pelvis', 'Femur', 'Radius-Ulna', 'Humerus']:
        t_stat, p_value = stats.ttest_rel(sample1[bone], sample2[bone])
        #t_stat, p_value = stats.wilcoxon(sample1[bone], sample2[bone])
        #p_males[m] = p_value
        result = interpret_p_value(p_value)
        print(f"{bone}: {p_value}")
        print(result)
        print()
    print("##############################################################")
    print()
    print()

