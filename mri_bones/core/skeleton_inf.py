# Author 2024 Abdelmouttaleb Dakri
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
#     http://www.apache.org/licenses/LICENSE-2.0
# 
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import torch
from pathlib import Path
import numpy as np
from tqdm import trange
import pandas as pd
import torch.nn.functional as F
import pickle
from datetime import datetime
import matplotlib.pyplot as plt

from mri_bones.utils.bones import *
from mri_bones.utils.process_geom import merge_meshes, get_submesh, compare_bone_pcd_to_pcd_rudim, compare_bone_mesh_to_pcd, rudim_mesh, rudim_pointcloud, merge_meshes_from_paths, open_pcd_from_path, merge_pointclouds_from_paths, compare_bone_mesh_to_pcd_rigid_optim, merge_pointclouds_from_paths_forced
from mri_bones.utils.bones import colour_bones, bone_to_bone_correspondances, PRECOMPUTED_SKEL_BONE_MASKS
import mri_bones.osso_wrapper  as osso
import mri_bones.skel_wrapper as skel
from mri_bones.core.fitting_stages import param_pack
from mri_bones.geometry.objectives import chamfer_distance
from mri_bones.utils.misc import exception_handle
from mri_bones.core.meshviewer import MeshViewer
from deps.SKEL.skel.skel_model import SKEL
import open3d as o3d
import copy

import deps.SKEL.skel.config as skel_config  


""" 
Inference class 
"""


def load_geometries(source_path, target_path, source_type='pc', target_type='pc'):
    if source_type == 'pc':
        source = o3d.io.read_point_cloud(source_path)
    else:
        source = o3d.io.read_triangle_mesh(source_path)
    if target_type == 'pc':
        target = o3d.io.read_point_cloud(target_path)
    else:
        target = o3d.io.read_triangle_mesh(target_type)
    return source, target

def vis_source_target(source_path, target_path, t=None):
        
    source, target = load_geometries(source_path, target_path, source_type='mesh', target_type='pc')
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    if t is not None:
        source_temp.transform(t)
    o3d.visualization.draw_geometries([source_temp, target_temp])

class skeletonInference(object):
    def __init__(self, dataset_path, sequence_id, output_folder, description, threads, debug, gender, just_fit_skel, new_regressor_path=None, device='cpu') -> None:
        self._dataset_path =  dataset_path
        self._new_regressor_path = new_regressor_path
        self._sequence_id =  sequence_id
        self._output_folder =  output_folder
        self._description = description
        self._threads = threads
        self._debug = debug
        self._gender = gender
        self._just_fit_skel = just_fit_skel
        self._device = device
        self._gt_pc_paths = {}
        self.gt_pcd={}
        
        self.skel_distances={}
        self.osso_distances={}
        self.new_skel_distances={}
        self.hit_distances = {'Pelvis': []}
        self.osso_WHOLE_distances = {'Pelvis': []}
        self.skel_WHOLE_distances = {'Pelvis': []}
        self.new_skel_WHOLE_distances = {'Pelvis': []}
        self.SKEL_BONE_SEG = precompute_skel_bone_masks(device, self._gender)
        
        # Input data
        self._freevert_path = os.path.join(self._dataset_path, self._gender,self._sequence_id, "img_0_freev.ply" )
        self._smpl_path = os.path.join(self._dataset_path, self._gender, self._sequence_id, "mri_smpl.ply" )
        self._smpl_data_path = os.path.join(self._dataset_path, self._gender, self._sequence_id, "mri_smpl.pkl")
        
        # Set paths
        assert os.path.exists(os.path.join(dataset_path, gender, sequence_id)), f"ensure path is okay: {os.path.join(dataset_path, gender, sequence_id)}"
        self._osso_out_path = os.path.join(output_folder, gender, f"{sequence_id}", "osso")
        self._skel_out_path = os.path.join(output_folder, gender, f"{sequence_id}", "skel")
        self._new_skel_out_path = os.path.join(output_folder, gender, f"{sequence_id}", "skel_2s_lin_regressor")
        if not os.path.exists(self._new_skel_out_path):
            self._new_skel_out_path = self._skel_out_path
        
        self._results_out_path = os.path.join(output_folder, gender, f"{sequence_id}", "results")  
        self._results_out_path_simple = os.path.join(output_folder, gender, f"{sequence_id}", "results_simple")
        self._data_path = os.path.join(self._dataset_path, self._gender, self._sequence_id, 'pc')
        self._metrics_path = os.path.join(output_folder, "metrics")
        
        os.makedirs(self._metrics_path, exist_ok=True)
        self._metrics_path_distances = os.path.join(self._metrics_path, "distances")
        os.makedirs(self._metrics_path_distances, exist_ok=True)
        self._log_path = os.path.join(output_folder, 'log.txt')
            
        # Manage folders
        os.makedirs(self._output_folder, exist_ok=True)
        os.makedirs(os.path.join(self._output_folder, gender, f"{sequence_id}"), exist_ok=True)
        os.makedirs(self._osso_out_path, exist_ok=True)
        os.makedirs(self._skel_out_path, exist_ok=True)
        os.makedirs(self._results_out_path, exist_ok=True)
        
    # properties for batch interfacing
    def get_osso_out_path(self, gender, sequence_id)-> str:
        return os.path.join(self._output_folder, gender, f"{sequence_id}", "osso")
    def get_skel_out_path(self, gender, sequence_id)-> str:
        return os.path.join(self._output_folder, gender, f"{sequence_id}", "skel")
    def get_results_out_path(self, gender, sequence_id)-> str:
        return os.path.join(self._output_folder, gender, f"{sequence_id}", "results")
    def get_log_path(self,)-> str:
        return os.path.join(self._output_folder, 'log.txt')
    def get_metric_file_path(self, type, gender, sequence_id, ext)-> str:
        return os.path.join(self._results_out_path, f"metrics_{type}_{gender}_{sequence_id}.{ext}")
    def load_gt_pcs(self,) -> None:
        print("# Loading ground truth pointclouds")
        data_path = os.path.join(self._dataset_path, self._gender, self._sequence_id, 'pc')
        for bp in colour_bones.keys():
            pc_path = os.path.join(data_path, f"{bp}_CONTOUR_pc_corrected.ply") if os.path.exists(os.path.join(data_path, f"{bp}_CONTOUR_pc_corrected.ply")) else os.path.join(data_path, f"{bp}_CONTOUR_pc.ply")
            self._gt_pc_paths[bp] = pc_path
            assert os.path.exists(pc_path)
        return    
    
    # class methods
    #@exception_handle
    def run_skeleton_inference(self) -> None:
        # Read SMPL and normal pointcloud
        # TODO: change once you get the packaged data Machann and MPI have different names !!!
        
        data_path = self._data_path
        
        #freevert_path = os.path.join(self._dataset_path, self._gender,self._sequence_id, "smpl", "img_0_freev.obj" )
        freevert_path = self._freevert_path
        
        #smpl_path = os.path.join(self._dataset_path, self._gender,self._sequence_id, "smpl", "img_0.obj" )
        smpl_path = self._smpl_path
        
        #smpl_data_path = os.path.join(self._dataset_path, self._gender,self._sequence_id, "smpl", "result_params_0.npz")
        smpl_data_path = self._smpl_data_path

        assert os.path.exists(data_path)
        assert os.path.exists(freevert_path)
        assert os.path.exists(smpl_path)
        assert os.path.exists(smpl_data_path)

        # Segmented bones pc
        print()
        print("# Loading ground truth pointclouds")
        for bp in colour_bones.keys():
            pc_path = os.path.join(data_path, f"{bp}_pc.ply") if os.path.exists(os.path.join(data_path, f"{bp}_pc.ply")) else os.path.join(data_path, f"{bp}_CONTOUR_pc.ply")
            self._gt_pc_paths[bp] = pc_path
            assert os.path.exists(pc_path)
        
        print("# All contour bones path exist")   
        
        #launch osso and skel
        if('FREE_V' in  os.environ):
            ret_osso = osso.run_osso_proc(smpl_mesh_path=smpl_path, output_folder=self._osso_out_path, description=self._description, threads=self._threads, debug=self._debug, gender=self._gender, freevert_path=freevert_path)
            from psbody.mesh import Mesh
            ret_skel = skel.run_skel_proc(smpl_data_path=smpl_data_path, output_folder=self._skel_out_path, description=self._description, threads=self._threads, debug=self._debug, gender=self._gender, freevert_mesh=Mesh(filename=freevert_path).v)
        else:
            ret_osso = osso.run_osso_proc(smpl_mesh_path=smpl_path, output_folder=self._osso_out_path, description=self._description, threads=self._threads, debug=self._debug, gender=self._gender,)
            ret_skel = skel.run_skel_proc(smpl_data_path=smpl_data_path, output_folder=self._skel_out_path, description=self._description, threads=self._threads, debug=self._debug, gender=self._gender,)

        with open(self._log_path, "a") as log:
                log.write(f"sid: {self._sequence_id}, osso: {ret_osso}, skel: {ret_skel}, output_path: {os.path.join(self._output_folder, self._gender, self._sequence_id)}: TIME: {datetime.now().strftime('SkeletonReg_%H_%M_%d_%m_%Y.log')} \n")

        return ret_osso and ret_skel

    def run_new_skeleton_inference(self) -> None:
        # Read SMPL and normal pointcloud
        # TODO: change once you get the packaged data Machann and MPI have different names !!!
        
        data_path = self._data_path
        
        #freevert_path = os.path.join(self._dataset_path, self._gender,self._sequence_id, "smpl", "img_0_freev.obj" )
        freevert_path = self._freevert_path
        
        #smpl_path = os.path.join(self._dataset_path, self._gender,self._sequence_id, "smpl", "img_0.obj" )
        smpl_path = self._smpl_path
        
        #smpl_data_path = os.path.join(self._dataset_path, self._gender,self._sequence_id, "smpl", "result_params_0.npz")
        smpl_data_path = self._smpl_data_path

        assert os.path.exists(data_path)
        assert os.path.exists(freevert_path)
        assert os.path.exists(smpl_path)
        assert os.path.exists(smpl_data_path)

        # Segmented bones pc
        print()
        print("# Loading ground truth pointclouds")
        for bp in colour_bones.keys():
            pc_path = os.path.join(data_path, f"{bp}_CONTOUR_pc_corrected.ply") if os.path.exists(os.path.join(data_path, f"{bp}_CONTOUR_pc_corrected.ply")) else os.path.join(data_path, f"{bp}_CONTOUR_pc.ply")
            self._gt_pc_paths[bp] = pc_path
            assert os.path.exists(pc_path)
        
        print("# All contour bones path exist")   
        
        #launch osso and skel
        if('FREE_V' in  os.environ):
            from psbody.mesh import Mesh
            ret_skel = skel.run_skel_proc(smpl_data_path=smpl_data_path, output_folder=self._skel_out_path, description=self._description, threads=self._threads, debug=self._debug, gender=self._gender, freevert_mesh=Mesh(filename=freevert_path).v)
        else:
            ret_skel = skel.run_skel_proc(smpl_data_path=smpl_data_path, output_folder=self._skel_out_path, description=self._description, threads=self._threads, debug=self._debug, gender=self._gender, new_regressor_path=self._new_regressor_path)

        with open(self._log_path, "a") as log:
            log.write(f"sid: {self._sequence_id}, skel: {ret_skel}, output_path: {os.path.join(self._output_folder, self._gender, self._sequence_id)}: TIME: {datetime.now().strftime('SkeletonReg_%H_%M_%d_%m_%Y.log')} \n")

        return ret_skel
    
    def save_heatmap(self, all_distances, groundtruth):
        for model in all_distances.keys():
            if False:
                fig = plt.figure(figsize=(25,20))
                ax = fig.add_subplot(111, projection='3d')
                distances = (all_distances[model] - np.min(all_distances[model])) / (np.max(all_distances[model]) - np.min(all_distances[model]))
                colors = plt.cm.plasma(distances)[:, :3] 
                sc = ax.scatter(self.gt_pcd[:, 0], self.gt_pcd[:, 1], self.gt_pcd[:, 2],c=colors, s=5)
                
                # ax.set(xlim=(min(self.gt_pcd[:, 0]), max(self.gt_pcd[:, 0])), ylim=(min(self.gt_pcd[:, 1]), max(self.gt_pcd[:, 1])))
                ax.set_aspect('equal', 'box')
                plt.colorbar(sc,label='Distance')
                plt.title(f'Heatmap of the distances between Groundtruth pointcloud and {model} prediction')
                plt.savefig(os.path.join(self._output_folder,self._gender,self._sequence_id,f'Heatmap_{model}.png'))
                plt.clf()
            else:
                mv = MeshViewer()
                distances = (all_distances[model] - np.min(all_distances[model])) / (np.max(all_distances[model]) - np.min(all_distances[model]))
                colors = plt.cm.plasma(distances)
                MeshViewer.create_pointcloud(mv , points=groundtruth, color=colors)     
                print("Showing final result")
                mv.close_viewer()

    def retrieve_hit_subject(self, hit_path)->str:
        if self._gender == 'female':
            subf = 'v15_pretrained_femaleB_compfixed_nomri_mribones'
            if('MPI' in os.environ):
                subf = 'v15_pretrained_femaleB_compfixed_nomri_mpi'
        else:
            subf = 'v15_pretrainedB_compfixed_nomri_mribones'
            if('MPI' in os.environ):
                subf = 'v15_pretrainedB_compfixed_nomri_mpi'
            
        hit_path = os.path.join(hit_path, subf, 'HIT_bone_meshes', 'meshes', 'epoch=00000_step=00000')
        if('MPI' in os.environ):
            hit_path = os.path.join("/home/adakri/mri_data/Datasets/HIT_inference/mpi_dataset", 
                                    subf, 'test', 'meshes', 'epoch=00000_step=00000')
        hit_skeleton_path = None
        
        for subject in os.listdir(hit_path):
            if self._sequence_id in subject:
                hit_skeleton_path = os.path.join(hit_path, subject, 'BONE.ply')
                if('MPI' in os.environ):
                    hit_skeleton_path = os.path.join(hit_path, subject, 'BONE.obj')
                
        return hit_skeleton_path
    
    def define_model_paths(self, models_to_test)->None:
        # models_to_test: ['osso', 'skel', 'skel_mri']
        self._models_to_test = {}
        for j in models_to_test:
            if(j=='skel_mri'):# or (j=='skel+'):
                j_path = f"results_{self._optim_config[0]}/meshes"
            elif j=="skel+":
                j_path = f"skel_dj_{self._gender}_lin_regressor"
            else:
                j_path = j
                
            self._models_to_test[j] = {}
            self._models_to_test[j]['path'] = os.path.join(self._output_folder, self._gender, self._sequence_id, j_path)
            if not os.path.isdir(self._models_to_test[j]['path']):
                for dir_n in os.listdir(os.path.join(self._output_folder, self._gender, self._sequence_id)):
                    if j in dir_n:
                        self._models_to_test[j]['path'] = os.path.join(self._output_folder, self._gender, self._sequence_id, dir_n)
            self._models_to_test[j]['bone_distances'] = {}
            self._models_to_test[j]['skel_distances'] = {}
            
        


    def compute_metrics(self, type: str, F=False, optim_config = [], hit_path=None)-> None:
        # Compare bone per bone
        file_txt = open(os.path.join(self._results_out_path, f"metrics_{type}_{self._gender}_{self._sequence_id}.txt"), 'w')
        file_csv = open(os.path.join(self._results_out_path, f"metrics_{type}_{self._gender}_{self._sequence_id}.csv"), 'w')
        file_npz = os.path.join(self._results_out_path, f"metrics_{type}_{self._gender}_{self._sequence_id}.npz")
        if self._gt_pc_paths=={}:
            self.load_gt_pcs()
        # Either check or force
        if hit_path is not None:
            self._hit_skeleton_path = self.retrieve_hit_subject(hit_path)
        else:
            self._hit_skeleton_path = self.retrieve_hit_subject()
        
        if(not os.path.exists(file_npz) or F):
            if(type == 'distance'):
                data_struct = self.compute_metrics_distance()
            elif(type == 'bbx'):
                data_struct = self.compute_metrics_bbx()
            elif(type == 'rigid_optim'):
                data_struct = None
                print('Not yet implemented')
            elif(type=='skel_optim_distance'):
                self._optim_config = optim_config
                self._results_optim_path = [os.path.join(self._output_folder, self._gender, f"{self._sequence_id}",p,"skel_opt_0.npz") for p in optim_config]
                distance_skel_optim = self.compute_skel_optim_distance()
            elif(type=='joint_distance'):
                data_struct = self.compute_metrics_joint_distance()
            else:
                print(f"{type} metric is not recognized!")
                exit(1)
        else:
            print(f"Loading file from {file_npz}")
            data_struct_npz = np.load(file_npz, allow_pickle=True)
            data_struct = []
            for arr in data_struct_npz.files:
                data_struct.append(data_struct_npz[arr].item())
                
        if type == 'distance' and len(self.gt_pcd)!=0:
            models = ['osso', 'skel', 'new-skel', 'hit', 'osso_WHOLE', 'skel_WHOLE', 'new-skel_WHOLE']
            for i, elem in enumerate ([self.osso_distances,self.skel_distances, self.new_skel_distances, self.hit_distances, 
                                       self.osso_WHOLE_distances, self.skel_WHOLE_distances, self.new_skel_WHOLE_distances]):
                model = models[i]
                pickle_path=os.path.join(self._output_folder,self._gender,self._sequence_id,'results',f"metrics_{type}_{model}.pickle")
                if not os.path.exists(pickle_path) and model!='new-skel' or F:
                    with open(pickle_path,'wb') as handle:
                        pickle.dump(elem, handle, protocol=pickle.HIGHEST_PROTOCOL)
                elif model=='new-skel':
                    if self._new_skel_out_path!=self._skel_out_path and not os.path.exists(pickle_path):
                        with open(pickle_path,'wb') as handle:
                            pickle.dump(elem, handle, protocol=pickle.HIGHEST_PROTOCOL)
                elif model=='hit' and len(self.hit_distances)!=0:
                    with open(pickle_path,'wb') as handle:
                        pickle.dump(elem, handle, protocol=pickle.HIGHEST_PROTOCOL)
            groundtruth = []
            # all_distances = {'OSSO':self.osso_distances, 'SKEL' : self.skel_distances, 'NEW-SKEL':self.new_skel_distances}
            all_distances = {'OSSO':[], 'SKEL': [], 'new-skel': [], 'hit': []}
            for key in self.osso_distances.keys():
                all_distances['OSSO'].extend(self.osso_distances[key])
                all_distances['SKEL'].extend(self.skel_distances[key])
                all_distances['new-skel'].extend(self.new_skel_distances[key])
                #all_distances['hit'].extend(self.hit_distances[key])
                groundtruth.extend(self.gt_pcd[key])
        #    self.save_heatmap(all_distances, groundtruth)
        if type != 'skel_optim_distance':
            self.print_save_table(data_struct, file_txt, file_csv, file_npz, F)
        else:
            distance_skel_optim.to_csv(file_csv)
        
    
    def compute_metrics_simple(self, optim_config: str, F: bool=False, test=False):
        self._optim_config = optim_config
        self._results_skin_path = os.path.join(self._output_folder, self._gender, f"{self._sequence_id}", f"results_{self._optim_config[0]}", "meshes")
        if self._gt_pc_paths=={}:
            self.load_gt_pcs()
        
        # Define models to be tested
        if test:
            self.define_model_paths(['osso', 'skel',  'skel+', 'skel_mri'])
        else:
            self.define_model_paths(['osso', 'skel', 'skel_mri'])
        
        # Either check or force
        # An empty list is not a truthy object
        os.makedirs(self._results_out_path_simple, exist_ok=True)
        if(not os.listdir(self._results_out_path_simple) or F):
            data_struct = self.compute_metrics_distance_simple() 
            # compute skin to surface distance
            skin_mesh = merge_meshes_from_paths([os.path.join(self._results_skin_path, 'skin_fit.ply')])
            skel_mri_mesh = merge_meshes_from_paths([os.path.join(self._results_skin_path, 'skel_fit.ply')])
            skin_point_cloud = merge_pointclouds_from_paths([os.path.join(self._data_path, "BODY_CONTOUR_pc_corrected.ply")])
            smpl_mesh = merge_meshes_from_paths([os.path.join(self._data_path, "../mri_smpl.ply")])
            smpl_point_cloud = merge_pointclouds_from_paths([os.path.join(self._data_path, "../mri_smpl.ply")])
            #smpl_point_cloud = o3d.geometry.PointCloud()
            #smpl_point_cloud.points = o3d.utility.Vector3dVector(smpl_mesh.vertices)
            #Don't mind the name it's an opaque function, just an unfortunate name
            s2m_distance_skel_skin, _,_,_ = compare_bone_mesh_to_pcd(mesh=skin_mesh, pcd=skin_point_cloud, type='p2m', device=self._device) # skel2skin
            s2m_distance_smpl_skin, _,_,_ = compare_bone_mesh_to_pcd(mesh=smpl_mesh, pcd=skin_point_cloud, type='p2m', device=self._device) #smpl2skin
            s2m_distance_skel_smpl, _,_,_ = compare_bone_mesh_to_pcd(mesh=skin_mesh, pcd=smpl_point_cloud, type='p2m', device=self._device) #skel2smpl
            
            data_struct_skin = {
                'skel to skin': list(1000. * torch.sqrt(s2m_distance_skel_skin).cpu().numpy()),
                'smpl to skin': list(1000. * torch.sqrt(s2m_distance_smpl_skin).cpu().numpy()),
                'skel to smpl': list(1000. * torch.sqrt(s2m_distance_skel_smpl).cpu().numpy())
            }

            # pad
            max_length = max(len(lst) for lst in data_struct_skin.values())
            for key in data_struct_skin:
                data_struct_skin[key] += [None] * (max_length - len(data_struct_skin[key]))

            pickle_path = os.path.join(self._results_out_path_simple, f"metrics_cache.pickle")
            skin_pickle_path = os.path.join(self._results_out_path_simple, f"skin_metrics_cache.pickle")

            with open(pickle_path,'wb') as handle:
                pickle.dump(data_struct, handle, protocol=pickle.HIGHEST_PROTOCOL) 
            with open(skin_pickle_path,'wb') as handle:
                pickle.dump(data_struct_skin, handle, protocol=pickle.HIGHEST_PROTOCOL) 
        else:
            print("Result already cached!")
            with open(os.path.join(self._results_out_path_simple, f"metrics_cache.pickle"),'rb') as handle:
                data_struct = pickle.load(handle)
            with open(os.path.join(self._results_out_path_simple, f"skin_metrics_cache.pickle"),'rb') as handle:
                data_struct_skin = pickle.load(handle)
        # Do plots
        import seaborn as sns
        sns.set_theme(style="darkgrid")
        df = pd.DataFrame(data_struct)
        plt.ioff()
        #fig, axs = plt.subplots(nrows=1, ncols=2)
        if test:
            palette = ["r", "g", "b", "yellow"] #['#a1c9f4', '#8de5a1', '#ff9f9b', '#d0bbff']
            test_nametag = "test"
        else:
            palette = ["r", "g", "b"] #['#a1c9f4', '#8de5a1', '#ff9f9b'] #
            test_nametag = "train"
        ax = sns.boxplot(x="bone", y="s2m",
            hue="model", palette=palette,
            data=df.explode('s2m'),
            showfliers=True)
        ax.set(ylim=(0, 40))
        #axs[0].set(ylim=(0, 40))

        # render the mesh using Open3D's visualization utilities
        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(skel_mri_mesh.vertices)
        mesh.triangles = o3d.utility.Vector3iVector(skel_mri_mesh.faces)
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.5019607843137255, 0.48627450980392156, 0.47843137254901963])
        o3d.visualization.draw_geometries([mesh])

        #vis = o3d.visualization.Visualizer()
        #vis.create_window(visible=False)
        #vis.add_geometry(mesh)
        #vis.run()
        # Capture the rendering as an image
        #vis.capture_screen_image('./tmp.png')
        #vis.destroy_window()
        #image = plt.imread('./tmp.png')
        # Convert the float buffer image to numpy array
        #image_np = np.asarray(image)
        #axs[1].imshow(image)

        # Add a title
        #plt.title(f"Distances from baselines to GT for multiple skeleton methods for {self._sequence_id}")
        #plt.ylabel("Distance to ground truth in (mm)")
        # @varora
        plt.title(f"Point2Face distances between GT bone pc and skeleton models for {self._sequence_id}")
        plt.ylabel("Point2Face Distances in (mm)")
        plt.xlabel('Bones')
        #plt.xticks(rotation=90)
        plt.savefig(os.path.join(self._results_out_path_simple, f"comparison_to_gt_{test_nametag}.pdf"), format="pdf", bbox_inches="tight")
        print(f"File saved as {os.path.join(self._results_out_path_simple, f'comparison_to_gt_{test_nametag}.pdf')}")
        # Gather all the PDFs in the same folder
        plt.savefig(os.path.join(self._metrics_path_distances, f"comparison_to_gt_{self._sequence_id}_{test_nametag}.pdf"), format="pdf", bbox_inches="tight")
        print(f"File saved in {self._metrics_path_distances}")
        plt.close()
        #================================================
        import seaborn as sns
        sns.set_theme(style="darkgrid")
        df = pd.DataFrame(data_struct_skin)
        plt.ioff()
        ax = sns.boxplot(width = 0.2,
            data=df,
            showfliers=False)
        ax.set(ylim=(0, 40))
        # Add a title
        plt.title(f"Distances from skin surfaces to GT skin for {self._sequence_id}")
        plt.ylabel("Distance to ground truth in (mm)")
        plt.xlabel('Baselines')
        #plt.xticks(rotation=90)
        plt.savefig(os.path.join(self._results_out_path_simple, f"skin_comparison_to_gt.pdf"), format="pdf", bbox_inches="tight")
        print(f"File saved as {os.path.join(self._results_out_path_simple, 'comparison_to_gt.pdf')}")
        # Gather all the PDFs in the same folder
        plt.savefig(os.path.join(self._metrics_path_distances, f"skin_comparison_to_gt_{self._sequence_id}.pdf"), format="pdf", bbox_inches="tight")
        print(f"File saved in {self._metrics_path_distances}")
        plt.close()

                        
        return data_struct, os.path.join(self._results_out_path_simple, f'comparison_to_gt_{test_nametag}.pdf'), os.path.join(self._results_out_path_simple, 'skin_comparison_to_gt.pdf')

    
    def dispatch_data_struct(self,):
        return

    def gather_data_struct(self,):
        return
            
    def compute_metrics_batch(self, type: str, batch)-> None:
        # Compare bone per bone
        file_npz = [os.path.exists(self.get_metric_file_path(type='rigid_optim', gender=elem.gender, sequence_id=elem.sequence_id, ext='npz')) for elem in batch]
        
        # Either check or force
        if(not all(file_npz)):
            if(type == 'rigid_optim'):
                data_struct = self.compute_metrics_rigid_optim(batch_job=batch)
            else:
                print(f"{type} metric is not recognized!")
                exit(1)
        else:
            # For all
            print(f"Loading file from {file_npz}")
            data_struct_npz = np.load(file_npz, allow_pickle=True)
            data_struct = []
            for arr in data_struct_npz.files:
                data_struct.append(data_struct_npz[arr].item())

        self.print_save_table(data_struct, file_txt, file_csv, file_npz)

    @staticmethod
    def print_save_table(data_struct, file_txt, file_csv, file_npz, F: bool=False):
        # Print tabulate of data frame
        from tabulate import tabulate
        df = pd.DataFrame(data_struct)
        sub_df = df.metrics_mm.apply(pd.Series)
        sub_df = pd.concat({'metrics_mm': sub_df}, axis=1, names=[])
        df = pd.concat({'': df}, axis=1, names=[])
        df = pd.concat((df, sub_df), axis=1)
        df = df.drop(('', 'metrics_mm'), axis=1)
        table = tabulate(
                df,
                headers=df.columns,
                floatfmt=".5f",
                showindex=True,
                tablefmt="psql",
            )
        print(table)
        # Save files
        file_txt.write(table)
        df.to_csv(file_csv, sep='\t')
        file_txt.close()
        file_csv.close()
        if(not os.path.exists(file_npz) or F):
            # Save as npz
            np.savez(file_npz, *data_struct)

   

    def compute_metrics_distance(self,)-> None:
        data_struct = []
        # Launsh comparison in point to mesh distances
        for bone in colour_bones:
            if bone not in self.skel_distances.keys():
                self.skel_distances[bone]=[]
            if bone not in self.osso_distances.keys():
                self.osso_distances[bone]=[]
            if bone not in self.new_skel_distances.keys():
                self.new_skel_distances[bone]=[]
            print(f"Computing distances for bone {bone}")
            # Get osso and skel equivalents as mesh
            skel_bone_path = [os.path.join(self._skel_out_path, f"{name}.ply") for name in bone_to_bone_correspondances['skel'][bone] ]
            osso_bone_path = [os.path.join(self._osso_out_path, "mri_smpl_skel_posed_per_parts", f"{name}.ply") for name in bone_to_bone_correspondances['osso'][bone] ]
            new_skel_bone_path = [os.path.join(self._new_skel_out_path, f"{name}.ply") for name in bone_to_bone_correspondances['skel'][bone] ]
            paths = {"osso":osso_bone_path, "skel":skel_bone_path, "new-skel": new_skel_bone_path}
            
            combined_pcd_gt = merge_pointclouds_from_paths([self._gt_pc_paths[bone]])
            self.gt_pcd[bone]=combined_pcd_gt.points
            for path in paths.keys():
                # Combine the meshes that need be combining
                combined_mesh = merge_meshes_from_paths(paths[path])
                # Launch comparisons (in distance)
                s2m_distance, m2s_distance, s2m_inds, m2s_inds = compare_bone_mesh_to_pcd(mesh=combined_mesh, pcd=combined_pcd_gt, type='m2p', device=self._device)
                s2m_distance = torch.sqrt(s2m_distance)
                if path=='osso':
                    self.osso_distances[bone].extend(1000*s2m_distance)
                elif path=='skel':
                    self.skel_distances[bone].extend(1000*s2m_distance)
                elif path=='new-skel':
                    self.new_skel_distances[bone].extend(1000*s2m_distance)
                s2m_mean, s2m_max, s2m_std, s2m_median = s2m_distance.mean().item(), s2m_distance.max().item(), s2m_distance.std().item(), s2m_distance.median().item()
                data_struct.append({
                    'bone': bone,
                    'model': path,
                    'metrics_mm': {"s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "s2m_std": s2m_std*1000., "s2m_median": s2m_median*1000.}
                    })
        if self._hit_skeleton_path is not None:
            hit_skeleton = merge_meshes_from_paths([self._hit_skeleton_path])
            hit_skeleton.vertices = hit_skeleton.vertices
            hit_skeleton.faces = hit_skeleton.faces
            #hit_skeleton = hit_skeleton.to_py3d()
            
            #combined_pcd_gt = merge_pointclouds_from_paths(list(self._gt_pc_paths.values()))
            combined_pcd_gt = None
            for key in self.gt_pcd.keys():
                if combined_pcd_gt is None:
                    combined_pcd_gt = self.gt_pcd[key]
                else:
                    combined_pcd_gt = torch.cat((combined_pcd_gt, self.gt_pcd[key]), 0)
                self.gt_pcd[key] = self.gt_pcd[key].tolist()
            combined_pcd_gt=rudim_pointcloud(points=combined_pcd_gt)
            s2m_distance, _, _ , _ = compare_bone_mesh_to_pcd(mesh = hit_skeleton, pcd = combined_pcd_gt, type='m2p', device = self._device)
            s2m_distance = torch.sqrt(s2m_distance)
            
            s2m_mean, s2m_max, s2m_std, s2m_median = s2m_distance.mean().item(), s2m_distance.max().item(), s2m_distance.std().item(), s2m_distance.median().item()
            
            self.hit_distances['Pelvis'].extend(1000*s2m_distance)
            data_struct.append({
                    'bone': 'Pelvis',
                    'model': 'hit',
                    'metrics_mm': {"s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "s2m_std": s2m_std*1000., "s2m_median": s2m_median*1000.}
                    })
            
            # Do the same for osso, skel and ours
            print(f"Computing distances for whole versions")
                
            # Get osso and skel equivalents as mesh
            skel_bone_path = [os.path.join(self._skel_out_path, f"{name}.ply") for bone in colour_bones for name in bone_to_bone_correspondances['skel'][bone]]
            osso_bone_path = [os.path.join(self._osso_out_path, "mri_smpl_skel_posed_per_parts", f"{name}.ply") for bone in colour_bones for name in bone_to_bone_correspondances['osso'][bone]]
            new_skel_bone_path = [os.path.join(self._new_skel_out_path, f"{name}.ply") for bone in colour_bones for name in bone_to_bone_correspondances['skel'][bone]]
            paths = {"osso":osso_bone_path, "skel":skel_bone_path, "new-skel": new_skel_bone_path}
            
            for model in paths.keys():
                model_skeleton_whole = merge_meshes_from_paths(paths[model])
                
                s2m_distance, _, _ , _ = compare_bone_mesh_to_pcd(
                    mesh = model_skeleton_whole, pcd = combined_pcd_gt, type='m2p', device = self._device)
                s2m_distance = torch.sqrt(s2m_distance)
                
                s2m_mean, s2m_max, s2m_std, s2m_median = s2m_distance.mean().item(), s2m_distance.max().item(), s2m_distance.std().item(), s2m_distance.median().item()
                
                data_struct.append({
                        'bone': 'Pelvis',
                        'model': f'{model}_whole',
                        'metrics_mm': {"s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "s2m_std": s2m_std*1000., "s2m_median": s2m_median*1000.}
                        })
                if model=='osso':
                    self.osso_WHOLE_distances['Pelvis'].extend(1000*s2m_distance)
                elif model=='skel':
                    self.skel_WHOLE_distances['Pelvis'].extend(1000*s2m_distance)
                elif model=='new-skel':
                    self.new_skel_WHOLE_distances['Pelvis'].extend(1000*s2m_distance)

            print()
            
        return  data_struct

    
    
    def compute_metrics_distance_simple(self,)-> None:
        data_struct = []
        # Launch comparison in point to mesh distances
        for bone in colour_bones:
            combined_pcd_gt = merge_pointclouds_from_paths([self._gt_pc_paths[bone]])
            # get combined bone pointcloud
            self.gt_pcd[bone]=combined_pcd_gt.points
            print(f"Computing distances for bone {bone}")
            for model in self._models_to_test.keys():
                if bone not in self._models_to_test[model]['bone_distances'].keys():
                    self._models_to_test[model]['bone_distances'][bone]=[]
                
                if model == 'osso':
                    bone_path = [os.path.join(self._models_to_test[model]['path'], "mri_smpl_skel_posed_per_parts", f"{name}.ply") for name in bone_to_bone_correspondances['osso'][bone]]
                elif model == 'hit':
                    continue
                elif model == 'skel_mri':
                    bone_path = [os.path.join(self._models_to_test[model]['path'], f"{name}.ply") for name in bone_to_bone_correspondances['skel'][bone]]
                else: # skel
                    bone_path = [os.path.join(self._models_to_test[model]['path'], f"{name}.ply") for name in bone_to_bone_correspondances['skel'][bone]]
                
                # Model mesh
                combined_mesh = merge_meshes_from_paths(bone_path)
                
                # Keep things fair, with sacral for all
                if bone == 'Pelvis' and model != 'osso' and False:
                    new_verts, new_faces, _, _ = get_submesh(verts = combined_mesh.vertices, 
                                                             faces = combined_mesh.faces, 
                                                             verts_retained = self.SKEL_BONE_SEG['Pelvis']['mask_v'].to('cpu'))
                    combined_mesh = rudim_mesh(vertices = new_verts, faces = torch.Tensor(new_faces))
                    # combined_mesh = rudim_mesh(vertices = combined_mesh.vertices[self.SKEL_BONE_SEG['Pelvis']['mask_v'].to('cpu')], faces = combined_mesh.faces[self.SKEL_BONE_SEG['Pelvis']['mask_f'].to('cpu')])
                    print()
                    
                # Launch comparisons (in distance)     
                if 'mesh' not in self._models_to_test[model]:
                    self._models_to_test[model]['mesh'] = combined_mesh
                else:
                    new_trimesh = merge_meshes([self._models_to_test[model]['mesh'].to_trimesh(), combined_mesh.to_trimesh()])
                    self._models_to_test[model]['mesh'] = rudim_mesh(vertices = torch.Tensor(new_trimesh.vertices), faces = torch.Tensor(new_trimesh.faces))
                s2m_distance, m2s_distance, s2m_inds, m2s_inds = compare_bone_mesh_to_pcd(mesh=combined_mesh, pcd=combined_pcd_gt, type='p2m', device=self._device)
                
                self._models_to_test[model]['bone_distances'][bone].extend((1000*torch.sqrt(s2m_distance)).tolist())
                
                s2m_mean, s2m_max, s2m_std, s2m_median = torch.sqrt(s2m_distance).mean().item(), torch.sqrt(s2m_distance).max().item(), torch.sqrt(s2m_distance).std().item(), torch.sqrt(s2m_distance).median().item()
                data_struct.append({
                    'bone': bone,
                    'model': model,
                    "s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "s2m_std": s2m_std*1000., "s2m_median": s2m_median*1000., 's2m': torch.sqrt(s2m_distance).cpu().numpy() *1000.
                    })
                if s2m_max > 100:
                    print()
                
        all_models = list(self._models_to_test.keys())
        return data_struct
    
    def compute_skel_optim_distance(self,)->None:
        """Returns a DataFrame"""
        import warnings
        
        self._skel_layer = SKEL(
            model_path = skel_config.skel_folder, #os.path.join(os.getcwd(),"deps/SKEL/models/skel_models_v1.1"),
            gender=self._gender, ).to(self._device)
        distance_skel_optim = pd.DataFrame(columns = self._optim_config, index = ['mean','max'])

        for i,path_optim in enumerate(self._results_optim_path):
            skel_opt_result = dict(np.load(path_optim, allow_pickle=True))
            skel_opt = param_pack(**skel_opt_result).to_torch(device=self._device)
            with torch.no_grad():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    output_betas = self._skel_layer.forward(poses=skel_opt.poses, 
                                                    betas=skel_opt.betas, 
                                                    trans=skel_opt.trans, 
                                                    dJ=skel_opt.dJ,
                                                    poses_type='skel', 
                                                    skelmesh=True)
            if self._debug:          
                self.save_skel_mesh_from_optim(path_optim, output_betas)
            s2m_dist_list = []
            for bone in colour_bones:
                combined_pcd_gt = merge_pointclouds_from_paths([self._gt_pc_paths[bone]])
                # skel_mesh = rudim_mesh(vertices = output_betas.skel_verts.to('cpu'), faces = self._skel_layer.skel_f.to('cpu'))
                # bone_mesh = rudim_mesh(vertices = output_betas.skel_verts.to('cpu')[0][self.SKEL_BONE_SEG[bone]['mask_v'].to('cpu')], 
                # faces = self._skel_layer.skel_f.to('cpu')[ self.SKEL_BONE_SEG[bone]['mask_f'].to('cpu')])
                new_verts, new_faces, _, _ = get_submesh(verts = output_betas.skel_verts.to('cpu')[0], 
                                                         faces = self._skel_layer.skel_f.to('cpu'), 
                                                         verts_retained = self.SKEL_BONE_SEG[bone]['mask_v'].to('cpu'))
                bone_mesh = rudim_mesh(vertices = new_verts, faces = torch.Tensor(new_faces))
                s2m_dist, _, _ ,_ = compare_bone_mesh_to_pcd(bone_mesh, combined_pcd_gt, type="p2m", device=self._device)
                s2m_dist_list.extend(torch.sqrt(s2m_dist))
                # self.gt_pcd[bone]=torch.FloatTensor([combined_pcd_gt.points.tolist()])
                # v2p_dist_sqr, p2v_dist_sqr, v2p_norm, p2v_norm, v2p_dist, p2v_dist = chamfer_distance(
                #                                                     x=output_betas.skel_verts[:, self.SKEL_BONE_SEG[bone]['mask_v']],
                #                                                     y=self.gt_pcd[bone].to(self._device))
                # s2m_dist_list.extend(p2v_dist.tolist()[0])
            distance_skel_optim.loc['mean', self._optim_config[i]], distance_skel_optim.loc['max', self._optim_config[i]] = 1000*np.mean(s2m_dist_list), 1000*np.max(s2m_dist_list)

        return distance_skel_optim
    
    def save_skel_mesh_from_optim(self, path_optim, output_betas):
        # skel_pcd = rudim_pointcloud(points = output_betas.skel_verts[0].to('cpu'))
        # o3d.io.write_point_cloud(path_optim.replace('skel_opt_0.npz','skel_fit.ply'), skel_pcd.to_o3d())

        skel_mesh = rudim_mesh(vertices = output_betas.skel_verts[0].to('cpu'), faces = self._skel_layer.skel_f.to('cpu'))
        skel_mesh.to_trimesh().export(path_optim.replace('skel_opt_0.npz','skel_fit.ply'))
        
        try:
            os.remove(path_optim.replace('skel_opt_0.npz','skel_inf.ply'))
        except:
            pass
        
        skin_mesh = rudim_mesh(vertices = output_betas.skin_verts[0].to('cpu'), faces = self._skel_layer.skin_f.to('cpu'))
        skin_mesh.to_trimesh().export(path_optim.replace('skel_opt_0.npz','skin_fit.ply'))
        
        # skin_pcd = rudim_pointcloud(points = output_betas.skin_verts[0].to('cpu'))
        # o3d.io.write_point_cloud(path_optim.replace('skel_opt_0.npz','skin_fit.ply'), skin_pcd.to_o3d())
        try:
            os.remove(path_optim.replace('skel_opt_0.npz','skin_inf.ply'))
        except:
            pass
        return

    def compute_metrics_joint_distance(self,)->None:
        # Improve Joint distance metrics to make it on par with the other two metrics
        import warnings
        data_struct = []
        self._skel_layer = SKEL(
            model_path = skel_config.skel_folder, #os.path.join(os.getcwd(),"deps/SKEL/models/skel_models_v1.1"),
            gender=self._gender, ).to(self._device)
        
        gt_path = os.path.join(self._output_folder, self._gender, self._sequence_id, 'results_optim_JointsDisplacement_Poses_Betas', 'skel_opt_0.npz')
        skel_opt_result = dict(np.load(gt_path, allow_pickle=True))
        skel_opt_gt = param_pack(**skel_opt_result).to_torch(device=self._device)
        with torch.no_grad():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                output_gt = self._skel_layer.forward(poses=skel_opt_gt.poses, 
                                                betas=skel_opt_gt.betas, 
                                                trans=skel_opt_gt.trans, 
                                                dJ=skel_opt_gt.dJ,
                                                poses_type='skel', 
                                                skelmesh=True)
        
        for model in self._models_to_test.keys():
            if model == 'osso':
                continue
            skel_sequence = np.load(os.path.join(self._output_folder, self._gender, self._sequence_id,model,'skel_seq.pkl'), allow_pickle = True)
            # if model not in os.listdir(os.path.join(self._output_folder, self._gender, self._sequence_id)):
            #     skel_sequence = np.load(os.path.join(self._output_folder, self._gender, self._sequence_id,'skel','skel_seq.pkl'), allow_pickle = True)
            # else:
            #     skel_sequence = np.load(os.path.join(self._output_folder, self._gender, self._sequence_id,model,'skel_seq.pkl'), allow_pickle = True)
            """ADD NEW SKEL WITH NEW REGRESSOR"""

            skel_opt=param_pack(
                    poses= torch.tensor(skel_sequence['poses'][0,:], device=self._device, requires_grad=False, ).reshape(1,-1),
                    betas= torch.tensor(skel_sequence['betas'][0,:], device=self._device, requires_grad=False, ).reshape(1,-1),
                    trans= torch.tensor(skel_sequence['trans'][0,:], device=self._device, requires_grad=False, ).reshape(1,-1),
                    dJ= torch.tensor(np.zeros((1, 24, 3)), device=self._device, requires_grad=False, dtype = torch.float32).reshape(1, 24, 3),
                    
                )
            skel_opt_0 = skel_opt.detach_ownership_cuda()
            with torch.no_grad():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    output_0 = self._skel_layer.forward(poses=skel_opt_0.poses, 
                                                    betas=skel_opt_0.betas, 
                                                    trans=skel_opt_0.trans, 
                                                    dJ=skel_opt_0.dJ,
                                                    poses_type='skel', 
                                                    skelmesh=True)
            dist = np.linalg.norm(output_0.joints.cpu()-output_gt.joints.cpu())
            data_struct.append({
                        'bone': 'joints',
                        'model': model,
                        'metrics_mm': {"Distance": dist*1000.}
                        })
        return data_struct

    def compute_metrics_bbx(self,)-> None:
        # Launsh comparison in BBx attribs
        return   
    
    def compute_metrics_DICE(self,)-> None:
        # Launsh comparison in BBx attribs
        return 
             
    def compute_metrics_rigid_optim(self, batch_job=None)-> None:
        # Launsh comparison in optimization (Rot, t)
        data_struct = []
        for bone in colour_bones:
            combined_mesh_osso = []
            combined_mesh_skel = []
            print(f"Computing rotation and translations for bone {bone} for all ids {[job.sequence_id for job in batch_job]}")
            for job in batch_job:
                # Get osso and skel equivalents as mesh
                skel_bone_path = [os.path.join(self.get_skel_out_path(job.gender, job.sequence_id), f"{name}.ply") for name in bone_to_bone_correspondances['skel'][bone] ]
                osso_bone_path = [os.path.join(self.get_osso_out_path(job.gender, job.sequence_id), "mri_smpl_skel_posed_per_parts", f"{name}.ply") for name in bone_to_bone_correspondances['osso'][bone] ]
                
                # Combine the meshes that need be combining
                combined_mesh_osso.append( merge_meshes_from_paths(osso_bone_path))
                combined_mesh_skel.append( merge_meshes_from_paths(skel_bone_path))
            
            # One pointlcoud per bone
            combined_pcd_gt = merge_pointclouds_from_paths([self._gt_pc_paths[bone]])
            
            # Launsh comparisons (in distance)
            rot_dists, t_dists = compare_bone_mesh_to_pcd_rigid_optim(mesh_list=combined_mesh_osso, pcd_list=combined_pcd_gt, device=self._device)
            
            data_struct.append({
                'bone': bone,
                'model': "osso",
                'metrics_mm': {"s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "m2s_mean": m2s_mean*1000., "m2s_max": m2s_max*1000.}
                })
            rot_dists, t_dists = compare_bone_mesh_to_pcd_rigid_optim(mesh=combined_mesh_skel, pcd=combined_pcd_gt, type='m2p', device=self._device)
            data_struct.append({
                'bone': bone,
                'model': "skel",
                'metrics_mm': {"s2m_mean": s2m_mean*1000., "s2m_max": s2m_max*1000., "m2s_mean": m2s_mean*1000., "m2s_max": m2s_max*1000.}
                })
        return  data_struct
        return



class skeletonInference_v2(skeletonInference):
    def __init__(self, dataset_path, job, output_folder, description, threads, debug, just_fit_skel, new_regressor_path=None, device='cpu') -> None:
        # Don't inherit this
        #super(skeletonInference, self).__init__()
        
        # All the changes that need to be done for the new dataset layout
        self._dataset_path =  dataset_path
        self._new_regressor_path = new_regressor_path
        self._sequence_id =  job.sequence_id
        self._output_folder =  output_folder
        self._description = description
        self._threads = threads
        self._debug = debug
        self._set = job.set
        self._gender = job.gender
        self._just_fit_skel = just_fit_skel
        self._device = device
        self._gt_pc_paths = {}
        self.gt_pcd={}
        
        self.skel_distances={}
        self.osso_distances={}
        self.new_skel_distances={}
        self.hit_distances = {'Pelvis': []}
        self.osso_WHOLE_distances = {'Pelvis': []}
        self.skel_WHOLE_distances = {'Pelvis': []}
        self.new_skel_WHOLE_distances = {'Pelvis': []}
        self.SKEL_BONE_SEG = precompute_skel_bone_masks(device, self._gender)
        
        # Set paths
        self._pid_folder = os.path.join(dataset_path, self._set, self._gender, self._sequence_id)
        assert os.path.exists(self._pid_folder), f"ensure path is okay: {self._pid_folder}"
        self._osso_out_path = os.path.join(output_folder, self._gender, f"{self._sequence_id}", "osso")
        self._skel_out_path = os.path.join(output_folder, self._gender, f"{self._sequence_id}", "skel")
        self._new_skel_out_path = os.path.join(output_folder, self._gender, f"{self._sequence_id}", "skel_skin_lin_regressor")
        if not os.path.exists(self._new_skel_out_path):
            self._new_skel_out_path = self._skel_out_path
        
        self._results_out_path = os.path.join(output_folder, self._gender, f"{self._sequence_id}", "results")  
        self._results_out_path_simple = os.path.join(output_folder, self._gender, f"{self._sequence_id}", "results_simple")
        self._data_path = os.path.join(self._pid_folder, 'per_part_pc')
        self._metrics_path = os.path.join(output_folder, "metrics")
        
        os.makedirs(self._metrics_path, exist_ok=True)
        self._metrics_path_distances = os.path.join(self._metrics_path, "distances")
        os.makedirs(self._metrics_path_distances, exist_ok=True)
        self._log_path = os.path.join(output_folder, 'log.txt')
        
        # Input data
        self._freevert_path = os.path.join(self._pid_folder, "mri_freev.ply" )
        self._smpl_path = os.path.join(self._pid_folder, "mri_smpl.ply" )
        self._smpl_data_path = os.path.join(self._pid_folder, "mri_smpl.pkl")
            
        # Manage folders
        os.makedirs(self._output_folder, exist_ok=True)
        os.makedirs(os.path.join(self._output_folder, self._gender, f"{self._sequence_id}"), exist_ok=True)
        os.makedirs(self._osso_out_path, exist_ok=True)
        os.makedirs(self._skel_out_path, exist_ok=True)
        os.makedirs(self._results_out_path, exist_ok=True)
        
    def retrieve_hit_subject(self,)->str:
        return os.path.join(self._dataset_path, self._gender,self._sequence_id, "hit.ply" )
        