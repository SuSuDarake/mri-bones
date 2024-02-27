import numpy as np

# GT bone table
colour_bones = {
    "Pelvis":  [171, 57, 16, 125],
    "Femur":  [225, 167, 48, 125],
    "Tibia-Fibula":  [40, 121, 192, 125],
    "Humerus":  [69, 206, 162, 125],
    "Radius-Ulna": [196, 206, 200, 125],
}

# skel bones
skel_joints_name= [
'pelvis', #0
'femur_r', #1
'tibia_r', #2
'talus_r', #3
'calcn_r', #4
'toes_r', #5
'femur_l', #6
'tibia_l', #7
'talus_l', #8
'calcn_l', #9
'toes_l', #10
'lumbar_body', #11
'thorax', #12
'head', #13
'scapula_r', #14
'humerus_r', #15
'ulna_r', #16
'radius_r', #17
'hand_r', #18
'scapula_l', #19
'humerus_l', #20
'ulna_l', #21
'radius_l', #22
'hand_l'] #23

# colors of skel wrt to parts
skel_color_arr_np = np.array([
    [171., 57., 16.],
    [225, 167, 48],
    [40, 121, 192],
    [128., 128., 128,],
    [128., 128., 128,],
    [128., 128., 128,],
    [225, 167, 48],
    [40, 121, 192],
    [128., 128., 128,],
    [128., 128., 128,],
    [128., 128., 128,],
    [128., 128., 128,],
    [128., 128., 128,],
    [128., 128., 128,],
    [128., 128., 128,],
    [69, 206, 162],
    [196, 206, 200],
    [196, 206, 200],
    [128., 128., 128,],
    [128., 128., 128,],
    [69, 206, 162],
    [196, 206, 200],
    [196, 206, 200],
    [128., 128., 128,],]
)

# GT to model bones corresppondances
bone_to_bone_correspondances = {
    "osso": {
        "Femur": ["15_LeftLeg1", "17_RightLeg1"],
        "Tibia-Fibula": ["16_LeftLeg2", "18_RightLeg2"],
        "Pelvis": ["0_Pelvis"],
        "Humerus": ["9_LeftArm1", "10_RightArm1"],
        "Radius-Ulna": ["11_LeftArm2", "12_RightArm2"],
        "Teeth": None,},
    "skel": {
        "Femur": ["femur_r", "femur_l"],
        "Tibia-Fibula": ["tibia_r", "tibia_l"],
        "Pelvis": ["pelvis", ],
        "Humerus": ["humerus_r", "humerus_l"],
        "Radius-Ulna": ["ulna_r", "radius_r", "ulna_l", "radius_l"],
        "Teeth": None
    }
}

bone_to_joint_id_correspondances = {
    "osso": {
        "Femur": [15, 17],
        "Tibia-Fibula": [16, 18],
        "Pelvis": [0],
        "Humerus": [9, 10],
        "Radius-Ulna": [11, 12],
        "Teeth": None,},
    "skel": {
        "Femur": [1, 6, 2, 7],
        "Tibia-Fibula": [2, 7, 3, 8, 4, 9, 5, 10],
        "Pelvis": [0, 1, 6],
        "Humerus": [15, 20, 21, 16],
        "Radius-Ulna": [17, 18, 22, 23],
        "Teeth": None
    }
}

prefix = {
    "osso": "img_0_freev_skel_posed_per_parts",
    "osso_smpl": "img_0_freev_skel_posed_per_parts",
    "skel": None
}

import os
def inferrred_bone_path(path, sid, model, bone):
    if(bone is not None):
        res = []
        for seg in bone_to_bone_correspondances[model][bone]:
            res.append(os.path.join(path, sid, model, prefix[model], seg+'.ply'))
        return res
    else:
        return os.path.join(path, sid, model, 'smpl_free_skel_posed.ply')

def gt_bone_path(data_path, sid, bone):
    return os.path.join(data_path, sid, "pc", bone+"_pc.ply")