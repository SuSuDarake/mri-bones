import os
from glob import glob
from tqdm import tqdm
import pickle
import numpy as np
from scipy.stats import t
from scipy import stats
import matplotlib.pyplot as plt


# Step 1: Calculate the T-score
def calculate_t_score(sample1, sample2):
    mean1 = np.mean(sample1)
    mean2 = np.mean(sample2)
    std1 = np.std(sample1, ddof=1)
    std2 = np.std(sample2, ddof=1)
    n1 = len(sample1)
    n2 = len(sample2)

    t_score = (mean1 - mean2) / np.sqrt((std1 ** 2 / n1) + (std2 ** 2 / n2))
    return t_score


# Step 2: Determine the degrees of freedom (df)
def calculate_degrees_of_freedom(sample1, sample2):
    n1 = len(sample1)
    n2 = len(sample2)
    df = n1 + n2 - 2  # For a two-sample t-test
    return df


# Step 3: Identify the appropriate t-distribution
# (The scipy.stats.t distribution is used, which automatically considers the degrees of freedom)

# Step 4: Find the p-value
def calculate_p_value(t_score, df):
    p_value = 2 * (1 - t.cdf(np.abs(t_score), df))
    return p_value


# Step 5: Interpret the p-value
def interpret_p_value(p_value, alpha=0.05):
    if p_value < alpha:
        return "Reject the null hypothesis. There is a statistically significant difference."
    else:
        return "Fail to reject the null hypothesis. There is no statistically significant difference."

if __name__=='__main__':
    root = "/morpheo-nas/varora/mounted/geyser/output_machann/"
    genders = ['male', 'female']
    methods = ['hit', 'osso', 'skel_skin_lin_regressor', 'skel']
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
    osso = []
    skel_skin_lin_regressor = []
    hit = []
    skel = []

    print("Loading Males data.")
    for idx, p in tqdm(enumerate(male_paths)):
        sid = os.path.basename(os.path.dirname(p))
        if sid not in male_test_sids:
            continue
        for m in methods:
            f = os.path.join(p, f'metrics_distance_{m}_WHOLE.pickle')
            if m == 'hit':
                f = os.path.join(p, f'metrics_distance_{m}.pickle')
            if m == 'skel_skin_lin_regressor':
                f = os.path.join(p, f'metrics_distance_new-skel_WHOLE.pickle')
            with open(f, 'rb') as pickle_file:
                results = pickle.load(pickle_file)
                if type(results) == dict:
                    results = np.concatenate([v for _, v in results.items()])
                mean = results.mean().item()
                eval(m).append(mean)

    male['osso'] = np.asarray(osso)
    male['skel_skin_lin_regressor'] = np.asarray(skel_skin_lin_regressor)
    male['hit'] = np.asarray(hit)
    male['skel'] = np.asarray(skel)

    female = {}
    osso = []
    skel_skin_lin_regressor = []
    hit = []
    skel = []

    print("Loading Females data.")
    for idx, p in tqdm(enumerate(female_paths)):
        sid = os.path.basename(os.path.dirname(p))
        if sid not in female_test_sids:
            continue
        for m in methods:
            f = os.path.join(p, f'metrics_distance_{m}_WHOLE.pickle')
            if m == 'hit':
                f = os.path.join(p, f'metrics_distance_{m}.pickle')
            if m == 'skel_skin_lin_regressor':
                f = os.path.join(p, f'metrics_distance_new-skel_WHOLE.pickle')
            with open(f, 'rb') as pickle_file:
                results = pickle.load(pickle_file)
                if type(results) == dict:
                    results = np.concatenate([v for _, v in results.items()])
                mean = results.mean().item()
                eval(m).append(mean)

    female['osso'] = np.asarray(osso)
    female['skel_skin_lin_regressor'] = np.asarray(skel_skin_lin_regressor)
    female['hit'] = np.asarray(hit)
    female['skel'] = np.asarray(skel)

    manual = False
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

        #t_stat, p_value = stats.ttest_rel(sample1, sample2)
        t_stat, p_value = stats.wilcoxon(sample1, sample2)

        # Calculate the differences between paired observations
        differences = sample1 - sample2

        if manual:
            t_score = calculate_t_score(sample1, sample2)
            df = calculate_degrees_of_freedom(sample1, sample2)
            p_value = calculate_p_value(t_score, df)

        p_males[m] = p_value

        result = interpret_p_value(p_value)
        print(f"p-value for skel_skin_lin_regressor and {m}:", p_value)
        print(result)
        print()

        # Visual inspection: histogram and density plot
        plt.hist(differences, bins=20)
        plt.title(f"Histogram of Differences Males {m}")
        plt.show()

        plt.plot(np.sort(differences), np.linspace(0, 1, len(differences), endpoint=False))
        plt.title(f"Density Plot of Differences Males {m}")
        plt.show()

        # Shapiro-Wilk test for normality
        #stat, p = stats.shapiro(differences)
        #print("Shapiro-Wilk test: statistic=%.3f, p=%.3f" % (stat, p))

    print("#############")
    print("For FEMALES:")
    print("#############")
    print()
    p_females = {}
    for m in methods:
        if m == 'skel_skin_lin_regressor':
            continue
        sample1 = female['skel_skin_lin_regressor']
        sample2 = female[m]

        #t_stat, p_value = stats.ttest_rel(sample1, sample2)
        t_stat, p_value = stats.wilcoxon(sample1, sample2)

        if manual:
            t_score = calculate_t_score(sample1, sample2)
            df = calculate_degrees_of_freedom(sample1, sample2)
            p_value = calculate_p_value(t_score, df)

        p_females[m] = p_value

        result = interpret_p_value(p_value)
        print(f"p-value for skel_skin_lin_regressor and {m}:", p_value)
        print(result)
        print()