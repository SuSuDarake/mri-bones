# from utils.mesh import fuse_meshes, location_to_spheres
from matplotlib import pyplot as plt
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
from skel.kin_skel import skel_joints_name

def load_data(input_folder, split, gender):
    """
    Load the data from the folder and the split
    """
    
    skel_model = SKEL(gender)
    print(input_folder)
    # Load the split
    with open(os.path.join(input_folder, '../splits', gender, f'{split}.txt')) as f:
        subjects = f.readlines()
    subjects = [x.strip() for x in subjects]
    
    mvs = MeshViewers(shape=(2, 2), keepalive=False)
    
    list_files = os.listdir(input_folder)
    
    skin_list = []
    joints_list = []
    dJ_list = []
    
    
    for i, filename in tqdm(enumerate(list_files)):
        if filename.endswith(".npz") and filename[:-4] in subjects:
            data = np.load(os.path.join(input_folder, filename), allow_pickle=True)
            data = {key: data[key] for key in data}
            assert 'v_shaped' in data, f"File {filename} does not contain v_shaped key"
            assert 'joints' in data, f"File {filename} does not contain joints key"
            subj_name = filename[:-4]
            skin = data['v_shaped'][0]
            dJ = data['dJ'][0] # 24x3 Tpose joint offsets
            # import ipdb; ipdb.set_trace()
            
            joints_posed_corr = data['joints'][0]
            # betas = data['betas'][0]
            
            # import ipdb; ipdb.set_trace()
            # Recover the corrected tpose joints
        
            betas = torch.FloatTensor( data['betas'])
            # betas[0] = data['betas'][0]
            poses = torch.FloatTensor( data['poses'])
            trans = torch.FloatTensor( data['trans'])
            dJ_tensor = torch.FloatTensor(data['dJ'])
            
            skel_output = skel_model.forward(betas=betas, poses=poses, trans=trans, dJ=dJ_tensor)
            joints_Tpose = skel_output.joints_tpose.detach().numpy()[0]
            joints_posed = skel_output.joints.detach().numpy()[0]
            verts_posed = skel_output.skin_verts.detach().numpy()[0]
            skel_posed = skel_output.skel_verts.detach().numpy()[0]
            joints_tpose_corr = joints_Tpose +  dJ
            # joints = joints_Tpose
            
            # Tpose
            poses[:] = 0
            trans[:] = 0
            skel_output = skel_model.forward(betas=betas, poses=poses, trans=trans, dJ=dJ_tensor)
            # joints_Tpose = skel_output.joints_tpose.detach().numpy()[0]
            # joints_posed = skel_output.joints.detach().numpy()[0]
            verts_tpose = skel_output.skin_verts.detach().numpy()[0]
            skel_tpose = skel_output.skel_verts.detach().numpy()[0]
            
            #display data
            verts = skin
            spheres = spheres_from_joints(joints_Tpose, colors=[[1,0,0]]*24)
            spheres_corr = spheres_from_joints(joints_tpose_corr, colors=[[0,1,0]]*24)
            
            corr_skel = skel_model.forward(betas=betas, poses=poses, trans=trans, dJ=dJ_tensor).skel_verts.detach().numpy()
            
            # if gender == "male":
            dJ_err = np.linalg.norm(dJ, axis=1)
            dJ_errmax = np.max(dJ_err)
            dJ_err_index = np.argmax(dJ_err)
            if dJ_errmax > 0.1:
                print(f"Subject {subj_name} has a joint error of {dJ_errmax*100:.2}cm > 3cm for joint {dJ_err_index}")
                continue
                mvs[1][0].static_meshes = [Mesh(v=verts, f=[])]
                mvs[1][0].dynamic_meshes = spheres + spheres_corr
                
                mvs[1][1].static_meshes = [Mesh(v=verts, f=[]), Mesh(v=skel_tpose, f=skel_model.skel_f)]
                mvs[1][1].dynamic_meshes = spheres_corr
                
                spheres = spheres_from_joints(joints_posed, colors=[[1,0,0]]*24)
                spheres_corr = spheres_from_joints(joints_posed_corr, colors=[[0,1,0]]*24)
            
                mvs[0][0].static_meshes = [Mesh(v=verts_posed, f=[])]
                mvs[0][0].dynamic_meshes = spheres + spheres_corr
                
                mvs[0][1].static_meshes = [Mesh(v=verts_posed, f=[]), Mesh(v=skel_posed, f=skel_model.skel_f)]
                mvs[0][1].dynamic_meshes = spheres_corr
                
                
                mvs[0][1].get_keypress()

            skin_list.append(skin) 
            joints_list.append(joints_tpose_corr)
            dJ_list.append(dJ)
        #@varora
        elif filename.endswith(".npz") and filename[:-4] not in subjects:
            print(f"Missing subject in packaged_data present in {gender}/{split}.txt: {subjects}. Be sure to run previous steps in full.")
            exit(0)


    
    # import ipdb; ipdb.set_trace()
    
    assert len(skin_list) == len(joints_list), "The number of skins and joints is different"

    return skin_list, joints_list, dJ_list

def load_joints_dataset(input_folder, name, split, gender):
    
    all_joints = []
    all_skin = []
    all_dJ = []
    
    # Moving this loop outside
    for gender in [gender]:
                   
        skin, joints, dJ = load_data(os.path.join(input_folder, name), split, gender)
        all_skin += skin
        all_joints += joints
        all_dJ += dJ
        
     #Build a boxplot of the joints error dJ

    dJ_arr = np.array(all_dJ)
    dJ_error = np.linalg.norm(dJ_arr, axis=2)
    plt.boxplot(dJ_error*1000)
    plt.title(f"Boxplot of the joint corrective offset - {split} - {gender}")
    plt.grid(True)
    plt.xlabel("Joint index")
    plt.ylabel("Joint offset (mm)")
    plt.xticks(range(1,25), skel_joints_name, rotation=90)
    fig_folder = os.path.join(input_folder, '..', 'figures')
    os.makedirs(fig_folder, exist_ok=True)
    figname = os.path.join(fig_folder, f'{name}_dJ_boxplot_{split}.png')
    plt.savefig(figname)
    print(f"Boxplot saved in {figname}")
    # plt.show()
    plt.close()   
        
    return all_skin, all_joints

        



# def load_joints_dataset_v0(input_folder, n=None):
    
#     train_skin = []
#     train_joints = []
    
#     val_skin = []
#     val_joints = []
    
#     test_skin = []
#     test_joints = []
    
#     # joint_reg/data/splits/test.txt
#     # Read the .txt and put the subjects in a list
    
#     with open(os.path.join(input_folder, '..', 'splits', 'test.txt')) as f:
#         test_subjects = f.readlines()
#     test_subjects = [x.strip() for x in test_subjects]

#     with open(os.path.join(input_folder, '..', 'splits', 'train.txt')) as f:
#         train_subjects = f.readlines()
#     train_subjects = [x.strip() for x in train_subjects]
    
#     with open(os.path.join(input_folder, '..', 'splits', 'val.txt')) as f:
#         val_subjects = f.readlines()
#     val_subjects = [x.strip() for x in val_subjects]
    
#     skel_model = SKEL("male")
#     print("WARNING: Missing the gender of the subject, using 'male' for now")
    
#     mvs = MeshViewers(shape=(1, 2), keepalive=False)
    
#     list_files = os.listdir(input_folder)
    
#     if n is not None:
#         list_files = list_files[:n]
#         print(f"WARNING: Using only {n} files for training for debugging")
    
#     # Load the .pkl files and put them in the corresponding list
#     for i, filename in tqdm(enumerate(list_files)):
#         if filename.endswith(".npz"):
#             data = np.load(os.path.join(input_folder, filename), allow_pickle=True)
#             data = {key: data[key] for key in data}
#             assert 'v_shaped' in data, f"File {filename} does not contain v_shaped key"
#             assert 'joints' in data, f"File {filename} does not contain joints key"
#             subj_name = filename[:-4]
#             skin = data['v_shaped'][0]
#             dJ = data['dJ'][0] # 24x3 Tpose joint offsets
#             betas = data['betas'][0]
            
#             # import ipdb; ipdb.set_trace()
#             # Recover the corrected tpose joints
        
#             betas = torch.zeros(1,10)
#             poses = torch.zeros(1,46)
#             trans = torch.zeros(1,3)
#             joints_Tpose = skel_model.forward(betas=betas, poses=poses, trans=trans).joints_tpose.detach().numpy()[0]
#             joints = joints_Tpose + dJ
#             # joints = joints_Tpose
            
#             #display data

#             verts = skin
#             spheres = spheres_from_joints(joints_Tpose, colors=[[1,0,0]]*24)
#             spheres_corr = spheres_from_joints(joints, colors=[[0,1,0]]*24)
            
#             mvs[0][1].static_meshes = [Mesh(v=verts, f=[])]
#             mvs[0][1].dynamic_meshes = spheres + spheres_corr
#             mvs[0][1].get_keypress()

#             # import ipdb; ipdb.set_trace()
            
#             if subj_name in test_subjects:
#                 test_skin.append(skin)
#                 test_joints.append(joints)
#             elif subj_name in train_subjects:
#                 train_skin.append(skin)
#                 train_joints.append(joints)
#             elif subj_name in val_subjects:
#                 val_skin.append(skin)
#                 val_joints.append(joints)
#             else :
#                 pass 
#                 print(f"Ignoring subject {subj_name} because it does not appear in any split, it is probably blacklisted.")
#                 # raise ValueError(f"Sujet {i}: {subj_name} does not appear in any split")
#         else:
#                 print(f"Unknown data type for file {filename}")
    
#     return train_skin, train_joints, val_skin, val_joints, test_skin, test_joints

