import numpy as np

# GT bone table
colour_bones = {
    "Pelvis":  [int(1.0*255.), int(0.792156862745098*255.), int(0.22745098039215686*255.), 125],
    "Femur":  [int(255.*1.0), int(255*0.34901960784313724), int(255*0.3686274509803922), 125],
    "Tibia-Fibula":  [int(0.41568627450980394*255.), int(0.2980392156862745*255.), int(0.5764705882352941*255.), 125],
    "Humerus":  [int(255.*0.09803921568627451), int(255.*0.5098039215686274), int(255.*0.7686274509803922), 125],
    "Radius-Ulna": [int(255.*0.5411764705882353), int(255.*0.788235294117647), int(255.*0.14901960784313725), 125],
}

box_plot_color = {
    "Red": {
        "Pixel": 'Femur',
        "value": [
            1.0,
            0.34901960784313724,
            0.3686274509803922
        ]
    },
    "Purple": {
        "Pixel": 'Tibia-Fibula',
        "value": [
            0.41568627450980394,
            0.2980392156862745,
            0.5764705882352941
        ]
    },
    "Yellow": {
        "Pixel": 'Pelvis',
        "value": [
            1.0,
            0.792156862745098,
            0.22745098039215686
        ]
    },
    "Blue": {
        "Pixel": 'Humerus',
        "value": [
            0.09803921568627451,
            0.5098039215686274,
            0.7686274509803922
        ]
    },
    "Green": {
        "Pixel": 'Radius-Ulna',
        "value": [
            0.5411764705882353,
            0.788235294117647,
            0.14901960784313725
        ]
    }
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
        "Femur": [1, 6, 3, 4, 5],
        "Tibia-Fibula": [6, 13, 7, 14],
        "Pelvis": [0, 1, 2, 10, 11, 12],
        "Humerus": [29, 30, 31, 39, 40, 41, 26, 27,28, 36, 37, 38],
        "Radius-Ulna": [32, 42, 34, 35, 44, 45],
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
sacrum_face_mask_female = pickle.load(open("data/pelvis_nosacrum_face_indices_female.pkl", "rb"))
sacrum_face_mask_male = pickle.load(open("data/pelvis_nosacrum_face_indices_male.pkl", "rb"))
sacrum_face_mask = {
    'female': torch.tensor(sacrum_face_mask_female, dtype=torch.int64),
    'male':torch.tensor(sacrum_face_mask_male, dtype=torch.int64),
}
# Change colour for sacrum (through sacrum vert ids)
SKEL_COLOR['female'].reshape(-1,4)[list(set((VERT_TO_PART_SKEL_FEMALE == 0).nonzero()[0]) - set(sacrum_vert_mask_female))] = binary_transparency[0]
SKEL_COLOR['male'].reshape(-1,4)[list(set((VERT_TO_PART_SKEL_MALE == 0).nonzero()[0]) - set(sacrum_vert_mask_male))] = binary_transparency[0]
SKEL_COLOR['female'] = SKEL_COLOR['female'].flatten()
SKEL_COLOR['male'] = SKEL_COLOR['male'].flatten()
#========================================================================== 

# Computebone face and verts masks
from functools import lru_cache

#@lru_cache(maxsize=None)
def precompute_skel_bone_masks(device, gender):
    skel_bone_masks = {}
    print("WARNING: Sacral bone faces are not removed (only faces) !!!")
    for bone in GT_BONES:
        # If bone is belvis remove Sacrm
        mask_v = torch.tensor(VERT_TO_PART_SKEL[gender], device=device, dtype=torch.uint8)
        mask_f = torch.tensor(FACE_TO_PART_SKEL[gender], device=device, dtype=torch.uint8)
        
        mask_v_ = torch.zeros_like(mask_v, device=device, dtype=torch.bool)
        mask_f_ = torch.zeros_like(mask_f, device=device, dtype=torch.bool)
        
        for skel_bone_name in bone_to_bone_correspondances['skel'][bone]:
            mask_v_ |= torch.where(mask_v == skel_joints_name.index(skel_bone_name), True, mask_v_)
            mask_f_ |= torch.where(mask_f == skel_joints_name.index(skel_bone_name), True, mask_f_)
        skel_bone_masks[bone] = {'mask_v': mask_v_.nonzero().squeeze(), 'mask_f': mask_f_.nonzero().squeeze()}
    # Remove sacrum
    skel_bone_masks['Pelvis']['mask_v'] = sacrum_vert_mask[gender].to(device)
    skel_bone_masks['Pelvis']['mask_f'] = sacrum_face_mask[gender].to(device)
    return skel_bone_masks

print()
print("//==============================")
print("Precomputing the SKEL bone masks")
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
PRECOMPUTED_SKEL_BONE_MASKS = {
    "male": precompute_skel_bone_masks(device, "male"),
    "female": precompute_skel_bone_masks(device, "female")    
}