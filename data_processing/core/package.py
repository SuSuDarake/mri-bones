import os
from os import path
from core.utils.io import check_create_folders, log_print, set_logging
from core.utils.data import DirectoryHandler
import time
import pickle as pkl
from core.helper._point_clouds import (get_subject_seg_all_array, get_subject_dicom_resolution_center,
                                      get_subject_dcm_all_array, get_subject_seg_array,
                                      get_subject_dicom_resolution_center_offset_corrected)
from core.helper.segmentation import slice_segmentations2numpy_array, segmentation_labels
from psbody.mesh import Mesh
import trimesh
import numpy as np
import json
import copy
import gzip

class PackageMachann:
    def __init__(self, config):
        self.data_root = config['data_root']
        self.log_dir = path.join(self.data_root, 'logs')
        os.makedirs(self.log_dir, exist_ok=True)
        # add timestamp to log file
        self.log_file = path.join(self.log_dir, f'log_{time.strftime("%Y-%m-%d_%H-%M-%S")}.log')
        set_logging(self.log_file)
        print("Scanning ", self.data_root, "for subjects.")

    @staticmethod
    def package(segmented_subject_path, output_packaged_folder, force_recompute=False, with_offsets=False, normalize_mri_values=True):
        sid = path.basename(segmented_subject_path)
        gender = DirectoryHandler.get_gender_from_subject_path(segmented_subject_path)
        # check if exists
        #output_packaged_path = f'{output_packaged_folder}/machann0/{gender}/machann0_{gender}_{sid}.pkl'
        output_packaged_path = f'{output_packaged_folder}/machann0/{gender}/machann0_{gender}_{sid}.gz'
        subject_exists = check_create_folders(output_packaged_path, option='check')

        if subject_exists and not force_recompute:
            log_print(f"Packaged data for subject {sid} exists in /packaged. Use --force_recompute")
        else:
            if force_recompute:
                log_print(f"Packaged data for subject {sid} exists. Force recomputing.")

            PackageMachann.write_data(
                segmented_subject_path=segmented_subject_path,
                gender=gender,
                subject_name=sid,
                packaged_data_folder=output_packaged_folder,
                with_offsets=with_offsets,
                normalize_mri_values=normalize_mri_values,
            )

    @staticmethod
    def write_data(segmented_subject_path, gender, subject_name, packaged_data_folder, with_offsets=False, normalize_mri_values=True):
        start = time.time()
        dataset = 'machann0'
        subject_index = 0  # is this really needed? an idx from a range on the no. of subjects in the original HIT code

        #paths: these are output of align_smpl step and should be checked there
        smpl_mesh_path = path.join(segmented_subject_path, 'mri_smpl.ply')
        smpl_data_path = path.join(segmented_subject_path, 'mri_smpl.pkl')
        skeleton_path = path.join(segmented_subject_path, 'mri_smpl_skel_posed.ply')
        pc_path = path.join(segmented_subject_path, 'pc', 'BODY_CONTOUR_pc.ply')

        free_verts_path = path.join(segmented_subject_path, 'img_0_freev.ply')
        #data_path = f'{packaged_data_folder}/{dataset}/{gender}/{dataset}_{gender}_{subject_name}.pkl'
        data_path = f'{packaged_data_folder}/{dataset}/{gender}/{dataset}_{gender}_{subject_name}.gz'

        mri_ply_path_exists = check_create_folders(smpl_mesh_path, option='check')
        mri_pkl_path_exists = check_create_folders(smpl_data_path, option='check')
        img_0_freev_path_exists = check_create_folders(free_verts_path, option='check')
        pc_path_exists = check_create_folders(pc_path, option='check')
        if not (mri_ply_path_exists and mri_pkl_path_exists and img_0_freev_path_exists and pc_path_exists):
            log_print(f"SMPL data for subject {gender}/{subject_name} does not exist in /segmented. Skipping.")
            return False

        # segmentations
        arr_dict = get_subject_seg_all_array(segmented_subject_path)
        mri_seg = slice_segmentations2numpy_array(arr_dict)
        mri_labels = segmentation_labels()
        mri_seg_dict = arr_dict

        if with_offsets:
            #TODO: instead of recomputing, save in txt files first time during pc generation
            resolution, center = get_subject_dicom_resolution_center_offset_corrected(segmented_subject_path)
        else:
            resolution, center = get_subject_dicom_resolution_center(segmented_subject_path)

        # dcm
        dcm_array = get_subject_dcm_all_array(segmented_subject_path, normalize=normalize_mri_values)

        # smpl dict
        mri_smpl = pkl.load(open(smpl_data_path, 'rb'))
        free_verts_mesh = Mesh(filename=free_verts_path)
        free_verts_dict = {'verts_free': free_verts_mesh.v}
        mri_smpl_mesh = Mesh(filename=smpl_mesh_path)
        mri_smpl_dict = {'verts': mri_smpl_mesh.v, 'faces': mri_smpl_mesh.f}
        gender = os.path.basename(os.path.dirname(os.path.dirname(smpl_mesh_path)))
        assert gender in ['male', 'female'], "check gender"
        gender_dict = {'gender': gender}
        # merge the two dictionaries
        merged = {**mri_smpl, **free_verts_dict, **mri_smpl_dict, **gender_dict}
        relevant_keys = ['gender', 'verts_free', 'verts', 'faces', 'pose', 'betas', 'trans']
        # save relevant keys only in smpl_dict
        smpl_dict = {k: merged[k] for k in relevant_keys}
        # pose
        new_pose = np.zeros(72)
        new_pose[0:3] = mri_smpl['global_rot']  # in R^3 (You should have it from abdel's data)
        new_pose[3:66] = mri_smpl['pose']
        # new_pose[66:69]: = 0 right hand finger fold (Since this is SMPL-H , we don't have those, set it to zero)
        # new_pose[69:72]: = 0 right hand finger fold (Since this is SMPL-H , we don't have those, set it to zero)
        smpl_dict['pose'] = new_pose

        # labeled pc
        # TODO: issue here is pc part label computed wrt to vertex dist from mesh for points even inside
        # only points outside should be used to label and the everything inside should have the same label
        # okay now because we are not including this
        #array, _ = get_subject_seg_array(segmented_subject_path, seg_name='ALL')
        #subject_labeled = PackageMachann.get_mri_part_label(segmented_subject_path, array)

        #pc = trimesh.load(pc_path)
        #mesh = trimesh.load(free_verts_path)
        #body_part_dict = PackageMachann.get_vertex_idx_to_body_part_idx_mapping("./data/smpl_vert_segmentation.json")
        #if body_part_dict is False:
        #    print("Body part dict not found")
        #    return False
        #else:
        #part_label = PackageMachann.get_mri_pc_label(pc, mesh, body_part_dict)


        data_dict = {
            # Data sample infos
            'dataset': dataset,
            'gender': gender,
            'subject_index': subject_index,

            # Paths
            'smpl_mesh_path': smpl_mesh_path,
            'smpl_data_path': smpl_data_path,
            'skeleton_path': skeleton_path,

            # MRI info
            'mri_seg': mri_seg,  # anotate one array with the labels 0,1,2,3 [NO,LT,AT,VAT].
            'mri_labels': mri_labels,
            'mri_seg_dict': mri_seg_dict,
            # dict_keys(['LT', 'AT', 'VAT', 'BODY', 'NO']) , Add body mask, can be usefull for sampling
            'resolution': resolution,  # per slice resolution in meters
            'center': center,  # per slice center, in pixels

            # DCM info
            'mri_values': dcm_array,  # 3D array of the DCM images

            'smpl_dict': smpl_dict,  # dictionary containing all the SMPL parameters of the subject
            'pack_data_path': data_path,  # path where this data sample should be packaged
        }
        # import ipdb; ipdb.set_trace()

        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        #pkl.dump(data_dict, open(data_path, 'wb'))
        with gzip.open(data_path, "wb") as f:
            pkl.dump(data_dict, f)
        end = time.time()
        print(f'Data created at {data_path} in {end - start} seconds')


    @staticmethod
    def get_vertex_idx_to_body_part_idx_mapping(smpl_vert_segmentation_path: str = ""):
        try:
            assert os.path.exists(smpl_vert_segmentation_path)
        except AssertionError:
            print(f"File {smpl_vert_segmentation_path} not found")
            return False
        with open(smpl_vert_segmentation_path, 'r') as json_file:
            body_part_mapping = json.load(json_file)

        labels = ['rightHand', 'rightThigh', 'leftUpperArm', 'leftCalf', 'leftToes', 'leftFoot', 'spine1', 'spine2',
                  'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 'rightUpperArm', 'leftFingers', 'rightCalf',
                  'rightFingers', 'leftForeArm', 'rightForeArm', 'neck', 'rightToes', 'spine', 'leftThigh', 'leftHand',
                  'hips']

        part_idx = range(len(labels))

        label_to_idx = {}
        for label, idx in zip(labels, part_idx):
            label_to_idx[label] = idx

        body_part_dict = {}
        for body_part, idxs in body_part_mapping.items():
            for idx in idxs:
                body_part_dict[idx] = label_to_idx[body_part]

        return body_part_dict

    @staticmethod
    def get_vertex_idx_to_body_part_mapping(smpl_vert_segmentation_path: str = ""):
        try:
            assert os.path.exists(smpl_vert_segmentation_path)
        except AssertionError:
            print(f"File {smpl_vert_segmentation_path} not found")
            return False
        with open(smpl_vert_segmentation_path, 'r') as json_file:
            body_part_mapping = json.load(json_file)

        labels = ['rightHand', 'rightThigh', 'leftUpperArm', 'leftCalf', 'leftToes', 'leftFoot', 'spine1', 'spine2',
                  'leftShoulder', 'rightShoulder', 'rightFoot', 'head', 'rightUpperArm', 'leftFingers', 'rightCalf',
                  'rightFingers', 'leftForeArm', 'rightForeArm', 'neck', 'rightToes', 'spine', 'leftThigh', 'leftHand',
                  'hips']

        part_idx = range(len(labels))

        label_to_idx = {}
        for label, idx in zip(labels, part_idx):
            label_to_idx[label] = idx

        body_part_dict = {}
        for body_part, idxs in body_part_mapping.items():
            for idx in idxs:
                body_part_dict[idx] = body_part
        return body_part_dict

    @staticmethod
    def get_pc_part_label(pc, mesh, body_part_dict):
        query = trimesh.proximity.ProximityQuery(mesh)
        part_label = {}
        for point in pc:
            dist, vertex_idx = query.vertex(point)
            try:
                assert dist < 0.06
            except AssertionError:
                print(f"Distance between point {point} and vertex {vertex_idx} is {dist*100} cm")
            try:
                part_label[tuple(np.array(point))] = body_part_dict.get(vertex_idx, None)
            except AssertionError:
                print(f"Vertex {vertex_idx} not found in body_part_dict")
                continue
        return part_label

    @staticmethod
    def get_mri_part_label(subject_path, mri_array):
        resolution, center = get_subject_dicom_resolution_center(subject_path)
        # TODO: this code is mostly from arr2pc_labeled(). SHould be refactored in one place and called from both places
        free_verts_path = path.join(subject_path, 'img_0_freev.ply')
        body_part_dict = PackageMachann.get_vertex_idx_to_body_part_idx_mapping("./data/smpl_vert_segmentation.json")
        mesh = trimesh.load(free_verts_path)
        assert body_part_dict is not False, print("Body part dict not found")
        query = trimesh.proximity.ProximityQuery(mesh)
        pc_list = []
        # needs one resolution and one center per mri slice
        assert mri_array.shape[-1] == resolution.shape[0]
        assert mri_array.shape[-1] == center.shape[0]

        center_xy = copy.copy(center)
        center_xy[:, 2] = 0

        slice_pixel_labeled_all = []
        for si in range(mri_array.shape[2]):
            # in each slice, get all non-zero coordinates. example shape: (231, 2): plt.scatter(pc_slice_coord_xy[:,0], pc_slice_coord_xy[:,1]);plt.show()
            pc_slice_coord_xy = np.dstack(np.where(mri_array[:, :, si] > 0))[0]
            slice_non_zero_pixel_mask = mri_array[:, :, si]>0
            # add range indx as the z/depth coordinate for each slice
            pc_slice_coor_z = si * np.ones((pc_slice_coord_xy.shape[0], 1))
            # concatenate to get 3d pc of slice with z dim to xy
            pc = np.concatenate((pc_slice_coord_xy, pc_slice_coor_z), axis=1)

            pc = pc - center[np.newaxis, si]

            # Scale using the voxel sizes
            pc = np.dot(pc, np.diag(resolution[si]))

            pc_list.append(pc)

            part_label = []
            if not len(pc) == 0:
                for point in pc:
                    dist, vertex_idx = query.vertex(point)
                    if dist < 0.06:
                        part_label.append(body_part_dict.get(vertex_idx, None))
                if len(part_label) == 0:
                    label = 'None'
                else:
                    values, counts = np.unique(part_label, return_counts=True)
                    label = values[np.argmax(counts)]
            if not len(pc) == 0:
                slice_pixel_labeled = slice_non_zero_pixel_mask * label
            else:
                slice_pixel_labeled = slice_non_zero_pixel_mask * 0
            slice_pixel_labeled_all.append(slice_pixel_labeled[:, :, np.newaxis])
        subject_labeled = np.concatenate(slice_pixel_labeled_all, axis=2)
        return subject_labeled

if __name__ == '__main__':
    import cv2
    import matplotlib.pyplot as plt
    subject_path = "/media/varora/LaCie1/Datasets/machann/processed/segmented/male/NASI_950_LS"

    array, _ = get_subject_seg_array(subject_path, seg_name='BODY_CONTOUR')
    PackageMachann.get_mri_part_label(subject_path, array)

