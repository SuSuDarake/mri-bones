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
from mri_bones.utils.process_geom import open_pcd_from_path, rudim_pointcloud, open_mesh_from_path, compare_bone_mesh_to_pcd, merge_pointclouds_from_paths_forced
import io
from mri_bones.geometry.objectives import chamfer_distance
from mri_bones.utils.bones import *
from PIL import Image
from time import sleep
import argparse

def get_rotation_matrix(angle):
    theta = np.radians(angle)
    # Matrice de rotation
    R = np.asarray([[np.cos(theta), 0, np.sin(theta)],
                    [0, 1, 0],
                [-np.sin(theta), 0, np.cos(theta)]])
    return R
    

def rotate_save_img(mesh = None, pc = None, color_pc = None):
    def rotation(obj_o3d):
        vis.add_geometry(obj_o3d)
        
        R = np.asarray([[1, 0, 0],
            [0, 0, 1],
            [0, 1, 0]])  # Rotation matrix for -90-degree rotation about z-axis
        if center is not None:
            obj_o3d.rotate(R,center = center)
        else:
            obj_o3d.rotate(R,center = obj_o3d.get_center())
        
        vis.update_geometry(obj_o3d)
        
        R = get_rotation_matrix(60)
        
        if center is not None:
            obj_o3d.rotate(R, center = center)
        else:
            obj_o3d.rotate(R, center = obj_o3d.get_center())
        vis.update_geometry(obj_o3d)
        return obj_o3d

    vis = o3d.visualization.Visualizer()
    vis.create_window(visible = False)
    if mesh is not None and pc is not None:
        obj_o3d = pc.to_o3d()
        center = obj_o3d.get_center()
    else:
        center = None
    
    if mesh is not None:
        obj_o3d = mesh.to_o3d()
        obj_o3d.paint_uniform_color([0, 0, 1])
        rotation(obj_o3d)
    if pc is not None:
        obj_o3d = pc.to_o3d()
        if color_pc is not None:
            obj_o3d.colors = o3d.utility.Vector3dVector(color_pc)
        else:
            obj_o3d.paint_uniform_color([0, 1, 0])
        rotation(obj_o3d)
    
    vis.poll_events()
    vis.update_renderer()
    image = vis.capture_screen_float_buffer(do_render = True)
    image = Image.fromarray( (255 * np.asarray(image)).astype(np.uint8))
    vis.destroy_window()
    
    image = image.crop((500, 0, 1500, 1080))

    return image

if __name__ == '__main__':
    dtype=torch.float32
    parser = argparse.ArgumentParser()
    # TODO : DOCUMENTATION on everything
    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--sequence_id", "-sid", type=str, required=False)
    parser.add_argument('-F', '--force_recompute', action='store_true',required=False)
    parser.add_argument("--output_folder", "-o", type=str, required=False)
    args = parser.parse_args()
    
    root_path = args.dataset_path
    if args.output_folder is None:
        output_path = root_path
    else:
        output_path = args.output_folder
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    for gender in ['male', 'female']:
        for patient in tqdm.tqdm(os.listdir(os.path.join(root_path, gender))):
            if args.sequence_id is not None and patient != args.sequence_id:
                continue
            path_patient = os.path.join(root_path, gender, patient)
            path_patient_output = os.path.join(output_path, gender, patient)
            if not os.path.isdir(os.path.join(path_patient,'pc')):
                continue
            
            pdf_filename = f"Visualization_{patient}.pdf"
            if pdf_filename in os.listdir(path_patient) and not args.force_recompute:
                print("PDF file already  exists, use force_recompute to overwrite it")
                continue

            pdf_filepath = os.path.join(path_patient, pdf_filename)
            skin_pcd = open_pcd_from_path(os.path.join(path_patient, 'pc', 'BODY_CONTOUR_pc_corrected.ply'))
            skel_pcd = trimesh.load(os.path.join(path_patient, 'pc', 'BONES_CONTOUR_pc_corrected.ply'))
            skel_pcd = rudim_pointcloud(points = skel_pcd.vertices.view(np.ndarray),
                                        points_colours = skel_pcd.colors.view(np.ndarray))
            color_skel = skel_pcd.points_colours.astype(float)
            color_skel[:,:3] = color_skel[:, :3]/255.
            color_skel = color_skel[:,:3]
            smpl_mesh = open_mesh_from_path(os.path.join(path_patient,'mri_smpl.ply'))
            freevert_mesh = open_mesh_from_path(os.path.join(path_patient,'img_0_freev.ply'))
            skin_meshes = {'freevert' : freevert_mesh, 'smpl': smpl_mesh}
            gt_pc_paths = {}
            for bone in colour_bones:
                gt_pc_paths[bone] = os.path.join(path_patient,'pc', f'{bone}_CONTOUR_pc_corrected.ply')
            combined_pcd_gt = merge_pointclouds_from_paths_forced(list(gt_pc_paths.values()))
            with PdfPages(pdf_filepath) as pdf:
                fig = plt.figure(figsize=(25,20))
                plt.axis('off')
                ax = fig.add_subplot(1,2,1)
                image = rotate_save_img(pc = skin_pcd)
                ax.imshow(image)
                # ax = fig.add_subplot(1,2,1, projection='3d')
                # ax.scatter(skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,0], 
                #            skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,1], 
                #            skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,2], s=5)
                # ax.set_aspect('equal', 'box')
                ax = fig.add_subplot(1,2,2)
                image = rotate_save_img(pc = skel_pcd, color_pc = color_skel)
                ax.imshow(image)
                # ax = fig.add_subplot(1,2,2, projection='3d')
                # ax.scatter(skel_pcd.to_trimesh().vertices.view(np.ndarray)[:,0], 
                #            skel_pcd.to_trimesh().vertices.view(np.ndarray)[:,1], 
                #            skel_pcd.to_trimesh().vertices.view(np.ndarray)[:,2], s=5, 
                #            c = color_skel)
                # ax.set_aspect('equal', 'box')
                
                pdf.savefig(fig)
                plt.close(fig)
                
                for mesh_name in skin_meshes.keys():
                    mesh = skin_meshes[mesh_name]
                    fig = plt.figure(figsize = (25, 20))
                    ax = fig.add_subplot(1,2,1)
                    
                    plt.axis('off')
                    image = rotate_save_img(mesh = mesh, pc = skin_pcd)
                    ax.imshow(image)
                    ax.title.set_text(f'Blue : {mesh_name} Mesh, Green : Pointcloud')
                    # ax = fig.add_subplot(1,2,1, projection='3d')
                    
                    # ax.plot_trisurf(mesh.to_trimesh().vertices[:, 0], mesh.to_trimesh().vertices[:,1], triangles=mesh.to_trimesh().faces, Z=mesh.to_trimesh().vertices[:,2])
                    # ax.scatter(skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,0], 
                    #         skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,1], 
                    #         skin_pcd.to_trimesh().vertices.view(np.ndarray)[:,2], s=5)
                    # ax.set_aspect('equal', 'box')
                    # ax.view_init(0, 90, 0)
                    distance,_, _, _ = compare_bone_mesh_to_pcd(mesh, skin_pcd, type='p2p', device=device)
                    distance = 1000*torch.sqrt(distance)
                    distance = distance.tolist()
                    ax = fig.add_subplot(1, 2, 2)
                    ax.boxplot(distance, showfliers = False)
                    ax.title.set_text('point to mesh distance in mm')
                    pdf.savefig(fig)
                    plt.close(fig)
                
                for optim in ['results_optim_JointsDisplacement', 'results_optim_JointsDisplacement_Poses_Betas', 'results_optim_JointsDisplacement_Poses_Betas_hierarchical',
                            'results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization', 'results_optim_two_stage']:
                    for part in ['skin', 'skel']:
                        optim_mesh = open_pcd_from_path(os.path.join(path_patient_output, optim, f'{part}_fit.ply'))
                        fig = plt.figure(figsize = (25, 20))
                        plt.title(optim)
                        plt.axis('off')
                        ax = fig.add_subplot(1,2,1)
                        if part == 'skin':
                            image = rotate_save_img(mesh = optim_mesh, pc = skin_pcd)
                            ax.title.set_text('Blue : Mesh, Green : Pointcloud')
                            _, distance, _, _, _, _ = chamfer_distance(
                                                    x=optim_mesh.points.to(dtype=dtype,device=device).unsqueeze(dim=0),
                                                    y=skin_pcd.points.to(dtype=dtype,device=device).unsqueeze(dim=0))
                            #_,distance, _, _ = compare_bone_mesh_to_pcd(optim_mesh, skin_pcd, type='p2p', device=device)
                        else:
                            image = rotate_save_img(mesh = optim_mesh, pc = skel_pcd, color_pc = color_skel)
                            _, distance, _, _, _, _ = chamfer_distance(
                                                    x=optim_mesh.points.to(dtype=dtype,device=device).unsqueeze(dim=0),
                                                    y=combined_pcd_gt.points.to(dtype=dtype,device=device).unsqueeze(dim=0))
                            #_,distance, _, _ = compare_bone_mesh_to_pcd(optim_mesh, combined_pcd_gt, type='p2p', device=device)

                        ax.imshow(image)
                        distance = 1000*torch.sqrt(distance)
                        distance = distance.tolist()
                        ax = fig.add_subplot(1, 2, 2)
                        ax.boxplot(distance)
                        ax.title.set_text(f'{part} to Mesh distance in mm')
                        pdf.savefig(fig)
                        plt.close(fig)
