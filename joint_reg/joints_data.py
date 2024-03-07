# from utils.mesh import fuse_meshes, location_to_spheres
from joint_utils import fuse_meshes, load_pkl, save_pkl, spheres_from_joints
import numpy as np
import data as dd
import pickle as pkl
import os
from tqdm import tqdm
from psbody.mesh import Mesh, MeshViewer
from psbody.mesh import Mesh
# from smplv import STAR
from psbody.mesh.lines import Lines
from skel.skel_model import SKEL
import torch
from psbody.mesh.mesh import Mesh
from psbody.mesh.meshviewer import MeshViewers, MeshViewer


def load_joints_dataset(input_folder, n=None):
    
    train_skin = []
    train_joints = []
    
    val_skin = []
    val_joints = []
    
    test_skin = []
    test_joints = []
    
    # joint_reg/data/splits/test.txt
    # Read the .txt and put the subjects in a list
    
    with open(os.path.join(input_folder, '..', 'splits', 'test.txt')) as f:
        test_subjects = f.readlines()
    test_subjects = [x.strip() for x in test_subjects]

    with open(os.path.join(input_folder, '..', 'splits', 'train.txt')) as f:
        train_subjects = f.readlines()
    train_subjects = [x.strip() for x in train_subjects]
    
    with open(os.path.join(input_folder, '..', 'splits', 'val.txt')) as f:
        val_subjects = f.readlines()
    val_subjects = [x.strip() for x in val_subjects]
    
    skel_model = SKEL("male")
    print("WARNING: Missing the gender of the subject, using 'male' for now")
    
    mvs = MeshViewers(shape=(1, 2), keepalive=False)
    
    list_files = os.listdir(input_folder)
    
    if n is not None:
        list_files = list_files[:n]
        print(f"WARNING: Using only {n} files for training for debugging")
    
    # Load the .pkl files and put them in the corresponding list
    for i, filename in tqdm(enumerate(list_files)):
        if filename.endswith(".npz"):
            data = np.load(os.path.join(input_folder, filename), allow_pickle=True)
            data = {key: data[key] for key in data}
            assert 'v_shaped' in data, f"File {filename} does not contain v_shaped key"
            assert 'joints' in data, f"File {filename} does not contain joints key"
            subj_name = filename[:-4]
            skin = data['v_shaped'][0]
            dJ = data['dJ'][0] # 24x3 Tpose joint offsets
            betas = data['betas'][0]
            
            # import ipdb; ipdb.set_trace()
            # Recover the corrected tpose joints
        
            betas = torch.zeros(1,10)
            poses = torch.zeros(1,46)
            trans = torch.zeros(1,3)
            joints_Tpose = skel_model.forward(betas=betas, poses=poses, trans=trans).joints_tpose.detach().numpy()[0]
            joints = joints_Tpose + dJ
            # joints = joints_Tpose
            
            #display data

            verts = skin
            spheres = spheres_from_joints(joints_Tpose, colors=[[1,0,0]]*24)
            spheres_corr = spheres_from_joints(joints, colors=[[0,1,0]]*24)
            
            mvs[0][1].static_meshes = [Mesh(v=verts, f=[])]
            mvs[0][1].dynamic_meshes = spheres + spheres_corr
            mvs[0][1].get_keypress()

            # import ipdb; ipdb.set_trace()
            
            if subj_name in test_subjects:
                test_skin.append(skin)
                test_joints.append(joints)
            elif subj_name in train_subjects:
                train_skin.append(skin)
                train_joints.append(joints)
            elif subj_name in val_subjects:
                val_skin.append(skin)
                val_joints.append(joints)
            else :
                pass 
                print(f"Ignoring subject {subj_name} because it does not appear in any split, it is probably blacklisted.")
                # raise ValueError(f"Sujet {i}: {subj_name} does not appear in any split")
        else:
                print(f"Unknown data type for file {filename}")
    
    return train_skin, train_joints, val_skin, val_joints, test_skin, test_joints

