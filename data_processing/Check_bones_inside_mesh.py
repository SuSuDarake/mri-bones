import os
import trimesh
import open3d as o3d
import numpy as np
import tqdm
import argparse



def visualize(mesh_path, pointcloud_path, title = ''):
    pointcloud = o3d.io.read_point_cloud(pointcloud_path)
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    pointcloud.paint_uniform_color([1, 0, 0])
    o3d.visualization.draw_geometries([pointcloud, mesh], window_name = title)

def display_inlier_outlier(cloud, ind, mesh_path):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    inlier_cloud = cloud.select_by_index(ind)
    outlier_cloud = cloud.select_by_index(ind, invert=True)

    print("Showing outliers (red) and inliers (green): ")
    outlier_cloud.paint_uniform_color([1, 0, 0])
    inlier_cloud.paint_uniform_color([0, 1, 0])
    o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud, ])

def get_pointcloud(path_patient, bone='BONES'):
    path_pc = os.path.join(path_patient, 'pc', f'{bone}_CONTOUR_pc_corrected.ply')
    pointcloud = o3d.io.read_point_cloud(path_pc)
    return pointcloud            

def get_mesh(path_patient, mesh_name = 'mri_smpl.ply'):
    path_mesh = os.path.join(path_patient, mesh_name)
    mesh = o3d.io.read_triangle_mesh(path_mesh)
    mesh_geom = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    return mesh, mesh_geom

if __name__ == '__main__':
<<<<<<< Updated upstream
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset_path", "-p", type=str, required=True)
    parser.add_argument("--debug", action="store_true", required=False)
    args = parser.parse_args()
    path = args.dataset_path
=======
    path = '/media/veracrypt1/Datasets/mri_bones_dataset/mribones_dataset_clean/processed/segmented/'
>>>>>>> Stashed changes
    bones = ['Femur', 'Humerus', 'Radius-Ulna', 'Tibia-Fibula', 'Pelvis']
    with open(os.path.join(path,'outside_bone_patients.txt'), 'w') as file:
        pass
    for gender in ['male','female']:
        for patient in tqdm.tqdm(sorted(os.listdir(os.path.join(path,gender)))):
            
            path_patient = os.path.join(path,gender,patient)
            if not os.path.isdir(path_patient):
                continue
            mesh, mesh_geom = get_mesh(path_patient, 'mri_smpl.ply')
            scene = o3d.t.geometry.RaycastingScene()
            _ = scene.add_triangles(mesh_geom)
            if os.path.isdir(path_patient):
                for bone in bones:
                    
                    pointcloud = get_pointcloud(path_patient, bone)
                    
                    bad_pts_idx = []
                    bad_distances = []
                    for i, point in enumerate(np.array(pointcloud.points)):
                        query_point = o3d.core.Tensor([list(point)], dtype=o3d.core.Dtype.Float32)
                        signed_distance = scene.compute_signed_distance(query_point)
                        if signed_distance > 0:
                            bad_pts_idx.append(i)
                            bad_distances.append(signed_distance.numpy()[0])
                            
                    good_idx = [i for i in range(len(np.array(pointcloud.points))) if i not in bad_pts_idx]
                    if len(bad_pts_idx)>0 and np.max(bad_distances)>0.03:
                        with open(os.path.join(path,'outside_bone_patients.txt'), 'a') as file:
                            file.write(f'{gender}/{patient} {bone}\n')
<<<<<<< Updated upstream
                        if args.debug:
                            display_inlier_outlier(pointcloud, good_idx, mesh_path = os.path.join(path_patient, 'mri_smpl.ply'))
        
=======
                        # display_inlier_outlier(pointcloud, good_idx, path_mesh)
        
>>>>>>> Stashed changes
