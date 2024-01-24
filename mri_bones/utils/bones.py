colour_bones = {
    "Pelvis":  [171, 57, 16],
    "Femur":  [225, 167, 48],
    "Tibia-Fibula":  [40, 121, 192],
    "Humerus":  [69, 206, 162],
    "Radius-Ulna": [196, 206, 200],
    "Teeth":  [169, 106, 62],
}
  
bone_to_bone_correspondances = {
    "osso": {
        "Femur": ["15_LeftLeg1", "17_RighttLeg1"],
        "Tibia-Fibula": ["16_LeftLeg2", "18_RightLeg2"],
        "Pelvis": ["0_Pelvis"],
        "Humerus": ["9_LeftArm1", "10_RighttArm1"],
        "Radius-Ulna": ["11_LeftArm2", "12_RighttArm2"],
        "Teeth": None,},
    "skel": None
}

prefix = {
    "osso": "img_0_freev_skel_posed_per_parts",
    "skel": None
}

import os
def inferrred_bone_path(path, sid, model, bone):
    res = []
    for seg in bone_to_bone_correspondances[model][bone]:
        res.append(os.path.join(path, sid, model, prefix[model], seg+'.ply'))
    return res

def gt_bone_path(data_path, sid, bone):
    return os.path.join(data_path, sid, "pc", bone+"_pc.ply")