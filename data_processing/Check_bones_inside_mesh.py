import os
import trimesh
import open3d as o3d
import numpy as np
import tqdm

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
    mesh = trimesh.load(path_mesh)
    return mesh

if __name__ == '__main__':
    path = '/home/lchallie/Documents/Datasets/mounted_mri_bones/processed/segmented/'
    bones = ['Femur', 'Humerus', 'Radius-Ulna', 'Tibia-Fibula']
    with open(os.path.join(path,'outside_bone_patients.txt'), 'w') as file:
        pass
    for gender in ['male','female']:
        for patient in tqdm.tqdm(sorted(os.listdir(os.path.join(path,gender)))):
            
            path_patient = os.path.join(path,gender,patient)
            if os.path.isdir(path_patient):
                for bone in bones:
                    
                    pointcloud = get_pointcloud(path_patient, bone)
                    mesh = get_mesh(path_patient)
                    query = trimesh.proximity.ProximityQuery(mesh)
                    bad_pts_idx = []
                    bad_distances = []
                    for i, point in enumerate(np.array(pointcloud.points)):
                        dist, vertex_idx = query.vertex(point)
                        closest_vertex = mesh.vertices[vertex_idx]
                        vector_to_point = point - closest_vertex
                        normalized_vector = vector_to_point / np.linalg.norm(vector_to_point)
                        dot_product = np.dot(normalized_vector, mesh.vertex_normals[vertex_idx])
                        
                        if dot_product > 0:
                            bad_pts_idx.append(i)
                            bad_distances.append(dist)
                    good_idx = [i for i in range(len(np.array(pointcloud.points))) if i not in bad_pts_idx]
                    if len(bad_pts_idx)>0:
                        with open(os.path.join(path,'outside_bone_patients.txt'), 'a') as file:
                            file.write(f'{gender}/{patient} {bone}\n')
                        # display_inlier_outlier(pointcloud, good_idx, path_mesh)
        