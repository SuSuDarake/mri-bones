import os
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import open3d as o3d
import numpy as np
import trimesh
import tqdm
import io
import torch
import sys
sys.path.append('./')
from mri_bones.utils.process_geom import open_pcd_from_path, rudim_pointcloud, open_mesh_from_path, compare_bone_mesh_to_pcd
import io
from PIL import Image
from time import sleep

def rotate_save_img(mesh = None, pc = None):
    
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    if mesh is not None and pc is None:
        mesh_o3d = mesh.to_o3d()
        
        vis.add_geometry(mesh_o3d)
        R = np.asarray([[0, -1, 0],
                    [1, 0, 0],
                    [1, 0, 1]])  # Rotation matrix for -90-degree rotation about z-axis
        mesh_o3d.rotate(R, center=(0, 0, 0))  # Apply rotation
        vis.update_geometry(mesh_o3d)
    elif mesh is None and pc is not None:
        pcd_o3d = pc.to_o3d()
        
        vis.add_geometry(pcd_o3d)
        R = np.asarray([[1, 0, 0],
                    [0, 0, 1],
                    [0, 1, 0]])  # Rotation matrix for -90-degree rotation about z-axis
        pcd_o3d.rotate(R, center=pcd_o3d.get_center())  # Apply rotation
        vis.update_geometry(pcd_o3d)
    
    vis.poll_events()
    vis.update_renderer()
    sleep(1)
    image = vis.capture_screen_float_buffer()
    image = Image.fromarray( (255 * np.asarray(image)).astype(np.uint8))
    vis.destroy_window()
    
    

    return image


root_path = '/home/lchallie/Documents/Datasets/subdataset/'
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
for gender in ['male', 'female']:
    for patient in tqdm.tqdm(os.listdir(os.path.join(root_path, gender))):
        path_patient = os.path.join(root_path, gender, patient)

        pdf_filename = f"Visualization_{patient}.pdf"
        pdf_filepath = os.path.join(path_patient, pdf_filename)
        skin_pcd = open_pcd_from_path(os.path.join(path_patient, 'pc', 'BODY_CONTOUR_pc_corrected.ply'))
        skel_pcd = trimesh.load(os.path.join(path_patient, 'pc', 'BONES_CONTOUR_pc_corrected.ply'))
        skel_pcd = rudim_pointcloud(points = skel_pcd.vertices.view(np.ndarray),
                                    points_colours = skel_pcd.colors.view(np.ndarray))
        color_skel = skel_pcd.points_colours.astype(float)
        color_skel[:,:3] = color_skel[:, :3]/255.
        smpl_mesh = open_mesh_from_path(os.path.join(path_patient,'mri_smpl.ply'))
        freevert_mesh = open_mesh_from_path(os.path.join(path_patient,'img_0_freev.ply'))
        
        image = rotate_save_img(pc = skin_pcd)

        with PdfPages(pdf_filepath) as pdf:
            fig = plt.figure(figsize=(25,20))
            
            ax = fig.add_subplot(1,2,1, projection='3d')
            ax.scatter(skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,0], 
                       skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,1], 
                       skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,2], s=5)
            ax.set_aspect('equal', 'box')
            ax = fig.add_subplot(1,2,2, projection='3d')
            ax.scatter(skel_pcd.to_trimesh().vertices.view(np.ndarray)[:,0], 
                       skel_pcd.to_trimesh().vertices.view(np.ndarray)[:,1], 
                       skel_pcd.to_trimesh().vertices.view(np.ndarray)[:,2], s=5, 
                       c = color_skel)
            ax.set_aspect('equal', 'box')
            
            pdf.savefig(fig)
            plt.close(fig)
            
            for mesh in [smpl_mesh,freevert_mesh]:
                fig = plt.figure(figsize = (25, 20))
                ax = fig.add_subplot(1,2,1, projection='3d')
                
                ax.plot_trisurf(mesh.to_trimesh().vertices[:, 0], mesh.to_trimesh().vertices[:,1], triangles=mesh.to_trimesh().faces, Z=mesh.to_trimesh().vertices[:,2])
                ax.scatter(skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,0], 
                        skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,1], 
                        skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,2], s=5)
                ax.set_aspect('equal', 'box')
                ax.view_init(0, 90, 0)
                _,distance, _, _ = compare_bone_mesh_to_pcd(mesh, skin_pcd, type='p2p', device=device)
                distance = 1000*torch.sqrt(distance)
                distance = distance.tolist()
                ax = fig.add_subplot(1, 2, 2)
                ax.boxplot(distance)
                ax.title.set_text('Mesh to point distance in mm')
                pdf.savefig(fig)
                plt.close(fig)
            
            # for optim in ['results_optim_JointsDisplacement', 'results_optim_JointsDisplacement_Poses_Betas', 'results_optim_JointsDisplacement_Poses_Betas_hierarchical',
            #               'results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization', 'results_optim_two_stage']:
                

# fig = plt.figure(figsize=(25,20))
#                 ax = fig.add_subplot(111, projection='3d')
#                 distances = (all_distances[model] - np.min(all_distances[model])) / (np.max(all_distances[model]) - np.min(all_distances[model]))
#                 colors = plt.cm.plasma(distances)[:, :3] 
#                 sc = ax.scatter(self.gt_pcd[:, 0], self.gt_pcd[:, 1], self.gt_pcd[:, 2],c=colors, s=5)
                
#                 # ax.set(xlim=(min(self.gt_pcd[:, 0]), max(self.gt_pcd[:, 0])), ylim=(min(self.gt_pcd[:, 1]), max(self.gt_pcd[:, 1])))
#                 ax.set_aspect('equal', 'box')
#                 plt.colorbar(sc,label='Distance')
#                 plt.title(f'Heatmap of the distances between Groundtruth pointcloud and {model} prediction')
#                 plt.savefig(os.path.join(self._output_folder,self._gender,self._sequence_id,f'Heatmap_{model}.png'))
#                 plt.clf()