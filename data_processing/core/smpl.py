import os
from os import path
from core.utils.io import check_create_folders, log_print, set_logging
from core.utils.data import DirectoryHandler
import time
from psbody.mesh import Mesh
from glob import glob
import numpy as np
import open3d as o3d
import trimesh


class SmplMachann:
    def __init__(self, config):
        self.data_root = config['data_root']
        self.log_dir = path.join(self.data_root, 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        # add timestamp to log file
        self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        set_logging(self.log_file)
        print("Scanning ", self.data_root, "for subjects.")

    @staticmethod
    def from_registrations(segmented_subject_path, registered_subject_root, force_recompute=False):
        sid = path.basename(segmented_subject_path)
        gender = DirectoryHandler.get_gender_from_subject_path(segmented_subject_path)
        # check if exists
        mri_ply_path = path.join(segmented_subject_path, 'mri_smpl.ply')
        mri_pkl_path = path.join(segmented_subject_path, 'mri_smpl.pkl')
        img_0_freev_path = path.join(segmented_subject_path, 'img_0_freev.ply')
        mri_ply_path_exists = check_create_folders(mri_ply_path, option='check')
        mri_pkl_path_exists = check_create_folders(mri_pkl_path, option='check')
        img_0_freev_path_exists = check_create_folders(img_0_freev_path, option='check')
        if (mri_ply_path_exists and mri_pkl_path_exists and img_0_freev_path_exists) and not force_recompute:
            log_print(f"SMPL data for subject {sid} exists in /segmented. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"SMPL data for subject {sid} exists. Force recomputing.")
            registered_subjects = DirectoryHandler.get_all_registered_subject_filepaths(registered_subject_root)
            try:
                registered_subject_path = [s for s in registered_subjects if sid in s][0]  # get the subject path
                if not check_create_folders(registered_subject_path, option='exists'):
                    print(f"{registered_subject_root} is empty. Skipping.")
                    return False
            except IndexError:
                print(f"Subject {sid} not found in {registered_subject_root}. Skipping.")
                return False
            registered_subject_path = registered_subject_path.replace(f'/{sid}', f'/{sid}/_BODY_CONTOUR_pc_pc/')
            # save mri smpl ply
            mri_smpl_path = path.join(registered_subject_path, 'img_0.obj')
            mri_smpl = Mesh(filename=mri_smpl_path)
            mri_smpl.write_ply(mri_ply_path)

            # save free vertices ply
            free_verts_filepath = path.join(registered_subject_path, 'img_0_freev.obj')
            free_verts = Mesh(filename=free_verts_filepath)
            free_verts.write_ply(img_0_freev_path)

            # save mri smpl pkl
            mri_smpl_pkl_path = glob(path.join(registered_subject_path, '*.pkl'))[0]
            os.system(f'cp {mri_smpl_pkl_path} {mri_pkl_path}')

    @staticmethod
    def align_mesh_to_pc(segmented_subject_path):
        pc_path = path.join(segmented_subject_path, 'pc', 'BODY_CONTOUR_pc.ply')
        mesh_path = path.join(segmented_subject_path, 'img_0_freev.ply')
        pc_exists = check_create_folders(pc_path, option='check')
        mesh_exists = check_create_folders(mesh_path, option='check')
        if not (pc_exists and mesh_exists):
            log_print(f"Mesh or point cloud missing for subject {sid}.")
            return False
        else:
            # Load the point cloud
            point_cloud = o3d.io.read_point_cloud(pc_path)
            # load mesh using o3d
            mesh_o3d = o3d.io.read_triangle_mesh(mesh_path)
            # Load the mesh
            mesh = trimesh.load(mesh_path)
            # get center of mass of the point cloud
            point_cloud_center = np.mean(np.array(point_cloud.points), axis=0)
            # get the center of mass of the mesh
            mesh_center = mesh.center_mass
            # Calculate the mean offset between corresponding points
            corresponding_points_offset = point_cloud_center - mesh_center
            # Create a 4x4 transformation matrix with the translation offset
            transformation = np.identity(4)
            transformation[:3, 3] = corresponding_points_offset
            # Apply the transformation to the point cloud
            mesh_o3d.transform(transformation)
            # Save the aligned point cloud to a file
            o3d.io.write_triangle_mesh(mesh_path, mesh_o3d)






