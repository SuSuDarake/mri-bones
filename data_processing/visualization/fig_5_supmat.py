import os
import argparse
from tqdm import tqdm
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
from core.convert import ConvertMachann
from matplotlib import pyplot as plt
from PIL import Image, ImageOps
import cv2
import numpy as np
import json
from glob import glob
import time
import pydicom
import open3d as o3d


def get_pc_bones_colored(subject_fp, vis_only=False, uniform=False):
    import numpy as np

    bones = ['Femur', 'Humerus', 'Pelvis','Radius-Ulna','Tibia-Fibula']

    pc_path = os.path.join(subject_fp, 'pc')

    Femur_dir = os.path.join(pc_path, 'Femur_CONTOUR_pc.ply')
    if not os.path.isfile(Femur_dir):
        Femur_dir = os.path.join(pc_path, 'Femur_CONTOUR_pc_corrected.ply')

    Humerus_dir = os.path.join(pc_path, 'Humerus_CONTOUR_pc.ply')
    if not os.path.isfile(Humerus_dir):
        Humerus_dir = os.path.join(pc_path, 'Humerus_CONTOUR_pc_corrected.ply')


    Pelvis_dir = os.path.join(pc_path, 'Pelvis_CONTOUR_pc.ply')
    if not os.path.isfile(Pelvis_dir):
        Pelvis_dir = os.path.join(pc_path, 'Pelvis_CONTOUR_pc_corrected.ply')


    Radius_Ulna_dir = os.path.join(pc_path, 'Radius-Ulna_CONTOUR_pc.ply')
    if not os.path.isfile(Radius_Ulna_dir):
        Radius_Ulna_dir = os.path.join(pc_path, 'Radius-Ulna_CONTOUR_pc_corrected.ply')


    Tibia_Fibula_dir = os.path.join(pc_path, 'Tibia-Fibula_CONTOUR_pc.ply')
    if not os.path.isfile(Tibia_Fibula_dir):
        Tibia_Fibula_dir = os.path.join(pc_path, 'Tibia-Fibula_CONTOUR_pc_corrected.ply')


    # Load the point cloud files
    pc1 = o3d.io.read_point_cloud(Femur_dir)
    pc1.paint_uniform_color(label_mapping['Femur']['value'])
    colors = np.tile(np.array(label_mapping['Femur']['value']), (len(pc1.points), 1))
    pc1.colors = o3d.utility.Vector3dVector(colors)

    pc2 = o3d.io.read_point_cloud(Humerus_dir)
    pc2.paint_uniform_color(label_mapping['Humerus']['value'])
    colors = np.tile(np.array(label_mapping['Humerus']['value']), (len(pc2.points), 1))
    pc2.colors = o3d.utility.Vector3dVector(colors)

    pc3 = o3d.io.read_point_cloud(Pelvis_dir)
    pc3.paint_uniform_color(label_mapping['Pelvis']['value'])
    colors = np.tile(np.array(label_mapping['Pelvis']['value']), (len(pc3.points), 1))
    pc3.colors = o3d.utility.Vector3dVector(colors)

    pc4 = o3d.io.read_point_cloud(Tibia_Fibula_dir)
    pc4.paint_uniform_color(label_mapping['Tibia-Fibula']['value'])
    colors = np.tile(np.array(label_mapping['Tibia-Fibula']['value']), (len(pc4.points), 1))
    pc4.colors = o3d.utility.Vector3dVector(colors)

    pc5 = o3d.io.read_point_cloud(Radius_Ulna_dir)
    pc5.paint_uniform_color(label_mapping['Radius-Ulna']['value'])
    colors = np.tile(np.array(label_mapping['Radius-Ulna']['value']), (len(pc5.points), 1))
    pc5.colors = o3d.utility.Vector3dVector(colors)

    n=6

    merged_pc = o3d.geometry.PointCloud()
    merged_points = []
    merged_colors = []

    # Create a new point cloud that combines all the bones
    combined_pc = []#o3d.geometry.PointCloud()

    for i in range(1,n):
        combined_pc.append((eval(f"pc{i}")))
        merged_points.append(eval(f"np.array(pc{i}.points)"))
        merged_colors.append(eval(f"np.array(pc{i}.colors)"))

    merged_points = np.concatenate(merged_points)
    merged_colors = np.concatenate(merged_colors)
    # Create a new point cloud with merged data
    merged_pc.points = o3d.utility.Vector3dVector(merged_points)
    merged_pc.colors = o3d.utility.Vector3dVector(merged_colors)

    return merged_pc

def get_subject_pc_skin_mesh(subject_path):
    # pc
    colored_pc_skel = get_pc_bones_colored(subject_path)

    # skin
    skin_path = os.path.join(subject_path, "pc", "BODY_CONTOUR_pc.ply")
    skin_pc = o3d.io.read_point_cloud(skin_path)
    skin_pc = skin_pc.paint_uniform_color([0.24313725490196078, 0.3764705882352941, 0.24705882352941178])

    # mesh
    mesh_path = os.path.join(subject_path, "mri_smpl.ply")
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    return skin_pc, colored_pc_skel, mesh

def save_subject_pc_skin_mesh(subject_paths):
    dir = "/home/varora/PythonProjects/mri-bones/miccai_figs/fig_3_supmat"
    for i, p in enumerate(subject_paths):
        sid = os.path.basename(p)
        save_path = os.path.join(dir, sid)
        os.makedirs(save_path, exist_ok=True)
        skin_pc, colored_pc_skel, mesh = get_subject_pc_skin_mesh(p)

        skin_path = os.path.join(save_path, "skin_pc.png")
        skel_path = os.path.join(save_path, "skel_pc.png")
        mesh_path = os.path.join(save_path, "mesh.png")
        mesh_skel_path = os.path.join(dir, f"mesh_skel_{sid}.png")

        vis = o3d.visualization.Visualizer()
        vis.create_window()
        ctr = vis.get_view_control()
        filename = "/home/varora/PythonProjects/mri-bones/data_processing/camera_params_fig3_supmat.json"
        param = o3d.io.read_pinhole_camera_parameters(filename)
        # For mesh
        mesh.paint_uniform_color([0.5019607843137255, 0.48627450980392156, 0.47843137254901963])
        mesh.compute_vertex_normals()
        vis.add_geometry(mesh)

        #skin_pc.paint_uniform_color([0.24313725490196078, 0.3764705882352941, 0.24705882352941178])

        # For skel pointcloud
        vis.add_geometry(colored_pc_skel.translate((0, -0.5, 0)))

        # Set the camera view to the frontal plane
        #view_control = vis.get_view_control()
        #view_control.set_front([1, 0, -1])
        #view_control.set_lookat([1, 0, 0])
        #view_control.set_up([0, -1, 0])
        #view_control.set_zoom(0.7)

        ctr.convert_from_pinhole_camera_parameters(param)

        #vis.poll_events()
        #vis.update_renderer()
        vis.run()

        # Capture the image and save it as a PNG file
        #img = vis.capture_screen_float_buffer()
        vis.capture_screen_image(mesh_skel_path)

        # Get the current camera view angle
        #camera_params = vis.get_view_control().convert_to_pinhole_camera_parameters()
        # Save the camera parameters to a JSON file
        #o3d.io.write_pinhole_camera_parameters("camera_params_fig3_supmat.json", camera_params)

        vis.destroy_window()

        #exit()

        # Save the image
        #o3d.io.write_image(mesh_path, img)


def vis_subject_pc_skin_mesh(subject_path):
    merged_pcs = []
    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.get_render_option().point_size = 2
    xyz = (0,-np.pi /2,0)
    R = o3d.geometry.get_rotation_matrix_from_xyz(xyz)
    c = 0
    for i, p in enumerate(subject_paths):
        c+=1.2
        colored_pc = get_pc_bones_colored(p)
        #colored_pc.rotate(R, center=(0, 0, 0))
        uniform_pc = colored_pc.__copy__()
        uniform_pc = uniform_pc.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])

        vis.add_geometry(uniform_pc.translate((0, c, 0)))
        vis.add_geometry(colored_pc.translate((0, c-0.5, 0)))


    vis.poll_events()
    vis.update_renderer()
    vis.run()

    # Get the current camera view angle
    camera_params = vis.get_view_control().convert_to_pinhole_camera_parameters()
    # Save the camera parameters to a JSON file
    o3d.io.write_pinhole_camera_parameters("camera_params.json", camera_params)

    vis.destroy_window()

def draw_registration_result(source, target, transformation):
    import copy
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    source_temp.transform(transformation)
    o3d.visualization.draw_geometries([source_temp, target_temp])

def preprocess_point_cloud(pcd, voxel_size):
    print(":: Downsample with a voxel size %.3f." % voxel_size)
    pcd_down = pcd.voxel_down_sample(voxel_size)

    radius_normal = voxel_size * 2
    print(":: Estimate normal with search radius %.3f." % radius_normal)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))

    radius_feature = voxel_size * 5
    print(":: Compute FPFH feature with search radius %.3f." % radius_feature)
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    return pcd_down, pcd_fpfh


def execute_global_registration(source_down, target_down, source_fpfh,
                                target_fpfh, voxel_size):
    distance_threshold = voxel_size * 1.5
    print(":: RANSAC registration on downsampled point clouds.")
    print("   Since the downsampling voxel size is %.3f," % voxel_size)
    print("   we use a liberal distance threshold %.3f." % distance_threshold)
    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh, True,
        distance_threshold,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        3, [
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                distance_threshold)
        ], o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999))
    return result



def save_snap_hit(dir, subject_path, sid, gender, view='frontal', type='osso'):
    assert type in ['hit']

    save_path = os.path.join(dir, f"{sid}_{type}_{view}.png")

    #hit_male_dir = "/media/veracrypt1/Datasets/HIT_inference/mri_bones_dataset/v15_pretrainedB_compfixed_nomri_mribones/test/meshes/epoch=00000_step=00000/"
    hit_female_dir = "/media/veracrypt1/Datasets/HIT_inference/mpi_dataset/v15_pretrained_femaleB_compfixed_nomri_mpi/test/meshes/epoch=00000_step=00000/"
    hit_male_dir = "/media/veracrypt1/Datasets/HIT_inference/mpi_dataset/v15_pretrainedB_compfixed_nomri_mpi/test/meshes/epoch=00000_step=00000/"
    if gender == 'male':
        mesh_path = os.path.join(hit_male_dir, f'machann0_male_{sid}', 'BONE.obj')
    elif gender == 'female':
        mesh_path = os.path.join(hit_female_dir, f'machann0_female_{sid}', 'BONE.obj')

    pc = get_pc_bones_colored(subject_path)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])
    mesh.compute_vertex_normals()

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.get_render_option().point_size = 2.3

    vis.add_geometry(pc)
    vis.add_geometry(mesh)

    vis.poll_events()
    vis.update_renderer()
    vis.run()
    vis.destroy_window()

    # For skel pointcloud
    pc_sampled = pc#.farthest_point_down_sample(10000)

    mesh_pc = o3d.geometry.PointCloud()
    # Assign the points to the PointCloud object
    mesh_pc = mesh.sample_points_poisson_disk(number_of_points=np.shape(pc.points)[0])
    #mesh_pc.points = o3d.utility.Vector3dVector(np.array(mesh.sample_points_uniformly(number_of_points=10000)))

    # global registration
    voxel_size = 0.05  # means 5cm for this dataset
    source_down, source_fpfh = preprocess_point_cloud(mesh_pc, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(pc_sampled, voxel_size)

    result_ransac = execute_global_registration(source_down, target_down,
                                                source_fpfh, target_fpfh,
                                                voxel_size)
    print(result_ransac)
    draw_registration_result(source_down, target_down, result_ransac.transformation)

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.get_render_option().point_size = 2.3
    #source_temp.transform(transformation)
    vis.add_geometry(pc)
    vis.add_geometry(mesh.transform(result_ransac.transformation))

    vis.poll_events()
    vis.update_renderer()
    vis.run()
    vis.destroy_window()



def save_snap(dir, subject_path, sid, gender, view='frontal', type='osso'):
    pc = get_pc_bones_colored(subject_path)

    assert type in ['osso', 'skel', 'hit', 'smpl', "skel2s"]

    save_path = os.path.join(dir, f"{sid}_{type}_{view}.png")

    if view == 'frontal':
        xyz = (-np.pi/2,0,0)
        R1 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

        xyz = (0,np.pi/2,0)
        R2 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

    elif view=='lateral':
        xyz = (-np.pi/2,0,0)
        R1 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

        xyz = (0,np.pi,0)
        R2 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

    if type == 'osso':
        root_dir = "/media/varora/LaCie/Datasets/output_mpi"
        mesh_root_dir = os.path.join(root_dir, gender, sid)
        mesh_path = os.path.join(mesh_root_dir, "osso", "mri_smpl_skel_posed.ply")
    elif type == 'skel':
        root_dir = "/media/varora/LaCie/Datasets/output_mpi"
        mesh_root_dir = os.path.join(root_dir, gender, sid)
        mesh_path = os.path.join(mesh_root_dir, "skel", "skel_inf.ply")
    elif type == 'smpl':
        mesh_path = os.path.join(subject_path, 'mri_smpl.ply')
    elif type == 'skel2s':
        root_dir = "/media/varora/LaCie/Datasets/output_mpi"
        mesh_root_dir = os.path.join(root_dir, gender, sid)
        mesh_path = os.path.join(mesh_root_dir, "skel_2s_lin_regressor", "skel_inf.ply")

    elif type == 'hit':
        #hit_female_dir = "/media/veracrypt1/Datasets/HIT_inference/mri_bones_dataset/v15_pretrained_femaleB_compfixed_nomri_mribones/test/meshes/epoch=00000_step=00000/"
        #hit_male_dir = "/media/veracrypt1/Datasets/HIT_inference/mri_bones_dataset/v15_pretrainedB_compfixed_nomri_mribones/test/meshes/epoch=00000_step=00000/"
        hit_female_dir = "/media/veracrypt1/Datasets/HIT_inference/mpi_dataset/v15_pretrained_femaleB_compfixed_nomri_mpi/test/meshes/epoch=00000_step=00000/"
        hit_male_dir = "/media/veracrypt1/Datasets/HIT_inference/mpi_dataset/v15_pretrainedB_compfixed_nomri_mpi/test/meshes/epoch=00000_step=00000/"
        if gender == 'male':
            mesh_path = os.path.join(hit_male_dir, f'machann0_male_{sid}', 'BONE.obj')
        elif gender == 'female':
            mesh_path = os.path.join(hit_female_dir, f'machann0_female_{sid}', 'BONE.obj')

        if view == 'frontal':
            xyz = (-np.pi/2,0,0)
            R1 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

            xyz = (0,np.pi/2,0)
            R2 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

        elif view == 'lateral':
            xyz = (-np.pi/2,0,0)
            R1 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

            xyz = (0,np.pi/2,0)
            R2 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

            xyz = (0,np.pi/2,0)
            R3 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    mesh.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])
    mesh.compute_vertex_normals()

    vis = o3d.visualization.Visualizer()
    vis.create_window()
    vis.get_render_option().point_size = 2.3

    # For skel pointcloud
    if not type in ['hit', 'smpl']:
        vis.add_geometry(mesh.rotate(R1, center=(0, 0, 0)))
        vis.add_geometry(pc.rotate(R1, center=(0, 0, 0)))
        vis.add_geometry(mesh.rotate(R2, center=(0, 0, 0)))
        vis.add_geometry(pc.rotate(R2, center=(0, 0, 0)))
    elif type == 'smpl':
        vis.add_geometry(mesh.rotate(R1, center=(0, 0, 0)))
        vis.add_geometry(mesh.rotate(R2, center=(0, 0, 0)))
    elif type == 'hit':
        # Define initial transformation for both mesh and point cloud
        mesh_init_transform = np.eye(4)  # Identity matrix for mesh
        point_cloud_init_transform = np.eye(4)  # Identity matrix for point cloud

        # Apply initial rotation and translation to both mesh and point cloud
        mesh.transform(mesh_init_transform)
        pc.transform(point_cloud_init_transform)

        # NASI_3394_JW
        trans = (0.245, -1.05, -0.035)

        if sid == '03344':
            trans = (0.245, -1.05, -0.01)
        if sid == '03265':
            trans = (0.225, -1.05, 0.02) # z: front back, y: up down x: side
        if sid == '03415':
            trans = (0.225, -1.025, 0.02)
        if sid == '03414':
            trans = (0.18, -0.9, 0.02)

        if view == 'lateral':
            #mesh.rotate(R1, center=(0, 0, 0))
            pc.rotate(R1, center=(0, 0, 0))
            #mesh.rotate(R2, center=(0, 0, 0))
            pc.rotate(R2, center=(0, 0, 0))

            pc.translate(trans)

            mesh.rotate(R3, center=(0, 0, 0))
            pc.rotate(R3, center=(0, 0, 0))
        else:
            #mesh.rotate(R1, center=(0, 0, 0))
            pc.rotate(R1, center=(0, 0, 0))
            #mesh.rotate(R2, center=(0, 0, 0))
            pc.rotate(R2, center=(0, 0, 0))

            pc.translate(trans)

        vis.add_geometry(pc)
        vis.add_geometry(mesh)
    elif type == 'hit2':
        #vis.add_geometry(mesh)
        #vis.add_geometry(pc)
        #vis.add_geometry(mesh)
        #vis.add_geometry(pc.rotate(R2, center=(0, 0, 0)))
        mesh.rotate(R1, center=(0, 0, 0))
        pc.rotate(R1, center=(0, 0, 0))
        mesh.rotate(R2, center=(0, 0, 0))
        pc.rotate(R2, center=(0, 0, 0))

        pc_sampled = pc.farthest_point_down_sample(10000)

        # Define initial transformation for both mesh and point cloud
        #mesh_init_transform = np.eye(4)  # Identity matrix for mesh
        #point_cloud_init_transform = np.eye(4)  # Identity matrix for point cloud

        # Apply initial rotation and translation to both mesh and point cloud
        #mesh.transform(mesh_init_transform)
        #pc.transform(point_cloud_init_transform)

        mesh_pc = o3d.geometry.PointCloud()

        # Assign the points to the PointCloud object
        mesh_pc = mesh.sample_points_poisson_disk(number_of_points=10000)
        #mesh_pc.points = o3d.utility.Vector3dVector(np.array(mesh.sample_points_uniformly(number_of_points=10000)))

        # Compute the ICP registration
        reg_p2p = o3d.pipelines.registration.registration_icp(
                    source=pc_sampled,
                    target=mesh_pc,
                    max_correspondence_distance=0.05,  # Adjust max correspondence distance as needed
                    estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane()
                )

        # Apply the transformation to mesh1
        pc_sampled.transform(reg_p2p.transformation)

        vis.add_geometry(pc_sampled)
        vis.add_geometry(mesh_pc)

    vis.poll_events()
    vis.update_renderer()
    vis.run()

    # Capture the image and save it as a PNG file
    vis.capture_screen_image(save_path)

    vis.destroy_window()


def save_skel_osso_pc(subject_path, sid, gender):
    dir = "/home/varora/PythonProjects/mri-bones/miccai_figs/fig_6_supmat_mpi"
    os.makedirs(dir, exist_ok=True)
    print(sid)
    #if sid == '03414':
    save_snap_hit(dir, subject_path, sid, gender, view='frontal', type='hit')
    #save_snap(dir, subject_path, sid, gender, view='frontal', type='hit')
    #save_snap(dir, subject_path, sid, gender, view='lateral', type='hit')

    exit()

    save_snap(dir, subject_path, sid, gender, view='frontal', type='osso')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='osso')

    save_snap(dir, subject_path, sid, gender, view='frontal', type='skel')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='skel')

    save_snap(dir, subject_path, sid, gender, view='frontal', type='skel2s')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='skel2s')

    save_snap(dir, subject_path, sid, gender, view='frontal', type='smpl')
    save_snap(dir, subject_path, sid, gender, view='lateral', type='smpl')

    #save_snap(dir, subject_path, sid, gender, view='lateral', type='hit')

    #exit()

    # For skel pointcloud
    #vis.add_geometry(skel_mesh.translate((0, 0.5, 0)))
    #vis.add_geometry(colored_pc_copy.translate((0, 0.5, 0)))

    #vis.run()

    # Capture the image and save it as a PNG file
    #vis.capture_screen_image(osso_skel_path)

    #vis.destroy_window()

    #skel_mesh = o3d.io.read_triangle_mesh(skel_path)
    #skel_mesh.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])
    #skel_mesh.compute_vertex_normals()

    #vis = o3d.visualization.Visualizer()
    #vis.create_window()
    #vis.add_geometry(osso_mesh)
    #vis.add_geometry(colored_pc)

    # skin_pc.paint_uniform_color([0.24313725490196078, 0.3764705882352941, 0.24705882352941178])




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)

    with open(config['palette_miccai'],'r') as file:
        label_mapping = json.load(file)

    with open('blacklist_mpi.txt', 'r') as f:
        blacklist = [line.rstrip() for line in f]

    args = parser.parse_args()

    directory_handler = DirectoryHandler()

    # get all subject paths
    all_subject_fps = directory_handler.get_all_segmented_subject_filepaths(config['data_root_mpi'])
    #loop over all subjects
    with open('visualization/test.txt', 'r') as f:
        test_subjects = f.read().splitlines()

    female_sids = [i.split('male_')[1].split('.')[0] for i in test_subjects if '_female_' in i]
    male_sids = [i.split('male_')[1].split('.')[0] for i in test_subjects if '_male_' in i]

    female_sids5 = female_sids[:5]
    male_sids5 = male_sids[:5]

    test_sids = female_sids5 + male_sids5

    print(test_sids)

    count = 0

    pbar = tqdm(all_subject_fps, total=len(all_subject_fps))
    for segmented_subject_path in pbar:
        sid = directory_handler.get_sid_from_subject_path(segmented_subject_path)
        gender = os.path.basename(os.path.dirname(segmented_subject_path))
        #if sid not in test_sids:
        #    continue
        save_skel_osso_pc(segmented_subject_path, sid, gender)


    #print(all_subject_fps)
    #save_subject_pc_skin_mesh(all_subject_fps)