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
        "Femur": [2, 7],
        "Tibia-Fibula": [2, 7, 3, 8, 4, 9],
        "Pelvis": [0, 1, 6],
        "Humerus": [19, 20, 14, 15,],
        "Radius-Ulna": [16, 21],
        "Teeth": None
    }
}

bone_to_rot_correspondances = {
    "osso": {
        "Femur": None,
        "Tibia-Fibula": None,
        "Pelvis": None,
        "Humerus": None,
        "Radius-Ulna": None,
        "Teeth": None,},
    "skel": {
        "Femur": [1, 6],
        "Tibia-Fibula": [2, 7, 3, 4, 8, 9],
        "Pelvis": [0, 1, 6],
        "Humerus": [19, 20, 14, 15,],
        "Radius-Ulna": [16, 21],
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


#==========================================================================     
import pickle
import torch
# Precomputed tables
GT_BONES = colour_bones.keys()
FACE_TO_PART_SKEL_MALE = np.load("data/skel_faces_to_part_male.npy")
VERT_TO_PART_SKEL_MALE = np.load("data/skel_verts_to_part_male.npy")
FACE_TO_PART_SKEL_FEMALE = np.load("data/skel_faces_to_part_female.npy")
VERT_TO_PART_SKEL_FEMALE = np.load("data/skel_verts_to_part_female.npy")


VERT_TO_PART_SKEL = {
    'male':VERT_TO_PART_SKEL_MALE,
    'female':VERT_TO_PART_SKEL_FEMALE,
}

FACE_TO_PART_SKEL = {
    'male':FACE_TO_PART_SKEL_MALE,
    'female':FACE_TO_PART_SKEL_FEMALE,
}
SKEL_opt_bpts = np.array([0,1,6,2,7,15,20,17,22,16,21])
binary_transparency = np.array([[0.58,0.58,0.58,0.20], [0.58,0.58,0.58,0.80]])
SKEL_COLOR = {
    'female': binary_transparency[np.array([v in SKEL_opt_bpts for v in VERT_TO_PART_SKEL_FEMALE]).astype(int)].flatten(),
    'male': binary_transparency[np.array([v in SKEL_opt_bpts for v in VERT_TO_PART_SKEL_MALE]).astype(int)].flatten(),
}
# Remove Sacrum
sacrum_vert_mask_female = pickle.load(open("data/pelvis_nosacrum_indices_mask_female.pkl", "rb"))
sacrum_vert_mask_male = pickle.load(open("data/pelvis_nosacrum_indices_mask_male.pkl", "rb"))
sacrum_vert_mask = {
    'female': torch.tensor(sacrum_vert_mask_female, dtype=torch.int64),
    'male':torch.tensor(sacrum_vert_mask_male, dtype=torch.int64),
}
# Change colour for sacrum (through sacrum vert ids)
SKEL_COLOR['female'].reshape(-1,4)[list(set((VERT_TO_PART_SKEL_FEMALE == 0).nonzero()[0]) - set(sacrum_vert_mask_female))] = binary_transparency[0]
SKEL_COLOR['male'].reshape(-1,4)[list(set((VERT_TO_PART_SKEL_MALE == 0).nonzero()[0]) - set(sacrum_vert_mask_male))] = binary_transparency[0]
SKEL_COLOR['female'] = SKEL_COLOR['female'].flatten()
SKEL_COLOR['male'] = SKEL_COLOR['male'].flatten()
#========================================================================== 