"""Save the different segmentations as pc"""
import os
from os.path import join
import copy

from psbody.mesh.mesh import Mesh
import pyvista as pv

from core.helper.manual_offsets import offset_infos
import json
import trimesh

import pydicom.uid

import matplotlib.pyplot as plt
from PIL import Image

from core.convert import ConvertMachann
import numpy as np
import glob
import os
import natsort
import pydicom as dicom
import open3d as o3d
from core.utils.data import normalize_image_uint8
from os import path
from core.utils.io import check_create_folders, log_print
from sklearn.ensemble import IsolationForest
import cv2

# The listed subjects use as the per slice center the subjects position given by the dicom files
# (while the others use as center the center of the array slice)
females_using_dicom_center = ['IF1461', 'JKneu_', 'MS1454', 'PS1029'] #'UA131142'
males_using_dicom_center = ['BE1481', 'GKF_DBneu_', 'GKF_TAneu', 'GKF_TJneu', 'HB1460', 'ME', 'TA1329'] #,'GM1150'

def load_grayscale_images(folder_path):
    images = []
    image_paths = []
    paths = glob.glob(os.path.join(folder_path, '*.png'))
    beg_end_slices = paths[:10] + paths[-10:]
    for filename in beg_end_slices:
            image_path = os.path.join(folder_path, filename)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            image = cv2.resize(image, (224, 224))  # Resize to match model input size
            #image = image.astype('float32') / 255.0  # Normalize pixel values
            images.append(image)
            image_paths.append(image_path)
    return np.array(images), image_paths

def find_noise_images(images):
    clf = IsolationForest(contamination=0.025, random_state=42)  # Adjust contamination as needed
    clf.fit(images.reshape(-1, 224 * 224))  # Reshape images for Isolation Forest
    anomaly_scores = clf.decision_function(images.reshape(-1, 224 * 224))
    return anomaly_scores

def find_filepaths_noisy_mri(subject_path):
    ALL_path = os.path.join(subject_path, 'ALL')
    mri, mri_filepaths = load_grayscale_images(ALL_path)
    anomaly_scores = find_noise_images(mri)
    # Identify potential noise images
    threshold = -0.05 #np.percentile(anomaly_scores, 5)  # Adjust threshold as needed
    noise_indices = np.where(anomaly_scores < threshold)[0]
    noise_filepaths = [mri_filepaths[index] for index in noise_indices]
    return noise_filepaths, [index for index in noise_indices]


def plot_folder(subject_path, save_path=None, bone=False):
    # load mri_labels.json
    import json
    with open(join(subject_path, 'mri_labels.json')) as json_file:
        mri_labels = json.load(json_file)
    if bone:
        data = {im_path.replace('ALL', 'bone'): label for im_path, label in mri_labels.items()}

    num_rows, num_cols = 10, 10
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 15))
    fig.subplots_adjust(hspace=0.5)

    data = dict(list(data.items())[:100])

    for i, (image_path, label) in enumerate(data.items()):
        row, col = i // num_cols, i % num_cols
        ax = axes[row, col]

        # Load the image using Pillow (PIL)
        img = Image.open(image_path)

        # Display the image and label on the subplot
        ax.imshow(np.array(img))
        ax.set_title(label)
        ax.axis('off')

    # Hide any empty subplots if the number of elements is less than the grid size
    for i in range(len(data), num_rows * num_cols):
        row, col = i // num_cols, i % num_cols
        axes[row, col].axis('off')

    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path)

def plot_labeled_mris(data, save_path=None, bone=False):
    num_rows, num_cols = 10, 10
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(15, 15))
    fig.subplots_adjust(hspace=0.5)

    if bone:
        data = {im_path.replace('BONE', 'bone'): label for im_path, label in data.items()}

    data = dict(list(data.items())[:100])

    for i, (image_path, label) in enumerate(data.items()):
        row, col = i // num_cols, i % num_cols
        ax = axes[row, col]

        # Load the image using Pillow (PIL)
        img = Image.open(image_path)

        # Display the image and label on the subplot
        ax.imshow(np.array(img))
        ax.set_title(label)
        ax.axis('off')

    # Hide any empty subplots if the number of elements is less than the grid size
    for i in range(len(data), num_rows * num_cols):
        row, col = i // num_cols, i % num_cols
        axes[row, col].axis('off')

    if save_path is None:
        plt.show()
    else:
        plt.savefig(save_path)
        plt.close()


def plot_pc(plotter, pc_array, color=None):
    cloud = pv.PolyData(pc_array)
    if color is None:
        cloud['point_color'] = cloud.points[:, 2]  # just use z coordinate
    else :
        cloud['point_color'] = color # just use z coordinate
    plotter.add_mesh(cloud, scalars='point_color', cmap='jet')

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

    body_parts_aggregated = {
        'rightHand': 'hand',
        'leftHand': 'hand',
        'leftFingers': 'hand',
        'rightFingers': 'hand',

        'leftUpperArm': 'arm',
        'rightUpperArm': 'arm',
        'leftForeArm': 'arm',
        'rightForeArm': 'arm',

        'rightThigh': 'thigh',
        'leftThigh': 'thigh',

        'leftCalf': 'calf',
        'rightCalf': 'calf',

        'leftToes': 'foot',
        'rightToes': 'foot',
        'leftFoot': 'foot',
        'rightFoot': 'foot',

        'spine': 'spine',
        'spine1': 'spine',
        'spine2': 'spine',

        'leftShoulder': 'shoulder',
        'rightShoulder': 'shoulder',

        'head': 'head',
        'neck': 'neck',

        'hips': 'hips'
    }

    part_idx = range(len(labels))

    label_to_idx = {}
    for label, idx in zip(labels, part_idx):
        label_to_idx[label] = idx

    body_part_dict = {}
    for body_part, idxs in body_part_mapping.items():
        for idx in idxs:
            body_part_dict[idx] = body_parts_aggregated[body_part]

    return body_part_dict

def arr2pc_labeled(arr, resolution, center, img_files, subject_path):
    # get labeled point_cloud
    #pc_path = join(subject_path, 'pc', 'BODY_CONTOUR_pc.ply')
    free_verts_path = join(subject_path, 'img_0_freev.ply')
    body_part_dict = get_vertex_idx_to_body_part_idx_mapping("./data/smpl_vert_segmentation.json")
    #pc = trimesh.load(pc_path)
    mesh = trimesh.load(free_verts_path)

    assert body_part_dict is not False, print("Body part dict not found")

    query = trimesh.proximity.ProximityQuery(mesh)

    pc_list = []
    labeled_images = {}

    # needs one resolution and one center per mri slice
    assert arr.shape[-1] == resolution.shape[0]
    assert arr.shape[-1] == center.shape[0]

    center_xy = copy.copy(center)
    center_xy[:, 2] = 0
    for si in range(arr.shape[2]):
        # in each slice, get all non-zero coordinates. example shape: (231, 2): plt.scatter(pc_slice_coord_xy[:,0], pc_slice_coord_xy[:,1]);plt.show()
        pc_slice_coord_xy = np.dstack(np.where(arr[:, :, si] > 0))[0]
        # add range indx as the z/depth coordinate for each slice
        pc_slice_coor_z = si * np.ones((pc_slice_coord_xy.shape[0], 1))
        # concatenate to get 3d pc
        pc = np.concatenate((pc_slice_coord_xy, pc_slice_coor_z), axis=1)

        pc = pc - center[np.newaxis, si]

        # Scale using the voxel sizes
        pc = np.dot(pc, np.diag(resolution[si]))
        pc_list.append(pc)

        part_label = []
        if not len(pc)==0:
            for point in pc:
                dist, vertex_idx = query.vertex(point)
                if dist < 0.06:
                    part_label.append(body_part_dict.get(vertex_idx, None))
                else:
                    print(f"WARNING: point far from mesh: {dist}")
            if len(part_label)==0:
                labeled_images[join(subject_path, 'ALL', img_files[si])] = 'None'
            else:
                values, counts = np.unique(part_label, return_counts=True)
                label = values[np.argmax(counts)]
                labeled_images[join(subject_path, 'ALL', img_files[si])] = label

    pc = np.concatenate(pc_list, axis=0)

    if len(pc) == 0:
        print('WARNING: point cloud created from 3D array is empty')
    return pc, labeled_images

def arr2pc(arr, resolution, center):
    pc_list = []
    values_list = []
    # needs one resolution and one center per mri slice
    assert arr.shape[-1] == resolution.shape[0], f"{print(arr.shape[-1])} does not match {print(resolution.shape[0])}"
    assert arr.shape[-1] == center.shape[0], f"{arr.shape[-1]} does not match {center.shape[0]}"

    # import ipdb; ipdb.set_trace()
    center_xy = copy.copy(center)
    center_xy[:, 2] = 0
    for si in range(arr.shape[2]):
        # import ipdb; ipdb.set_trace()
        # in each slice, get all non-zero coordinates. example shape: (231, 2): plt.scatter(pc_slice_coord_xy[:,0], pc_slice_coord_xy[:,1]);plt.show()
        pc_slice_coord_xy = np.dstack(np.where(arr[:, :, si] > 0))[0]
        # add range indx as the z/depth coordinate for each slice
        pc_slice_coor_z = si * np.ones((pc_slice_coord_xy.shape[0], 1))
        # concatenate to get 3d pc
        pc = np.concatenate((pc_slice_coord_xy, pc_slice_coor_z), axis=1)

        #fig = plt.figure()
        #ax = plt.axes(projection='3d')
        #ax.scatter3D(pc[:, 0], pc[:, 1], pc[:, 2]);plt.show()
        # print(center)
        pc = pc - center[np.newaxis, si]

        # Scale using the voxel sizes
        pc = np.dot(pc, np.diag(resolution[si]))
        # pc = pc - np.dot(center[np.newaxis, si], np.diag(resolution[si]))

        values = arr[:, :, si][np.where(arr[:, :, si] > 0)]

        pc_list.append(pc)
        values_list.append(values)

    pc = np.concatenate(pc_list, axis=0)
    values = np.concatenate(values_list, axis=0)

    if len(pc) == 0:
        print('WARNING: point cloud created from 3D array is empty')
        # import ipdb; ipdb.set_trace()
    return pc, values


def get_dicom_resolution_center(directory, filepattern="P_*", centering_method='center_on_array'):
    """ Reads a DICOM Series files in the given directory.
    Only filesnames matching filepattern will be considered"""

    assert centering_method in ['center_on_array',
                                'center_on_slice_origin'], f'Unknown centering method {centering_method}'

    # import ipdb; ipdb.set_trace()
    if not os.path.exists(directory) or not os.path.isdir(directory):
        raise ValueError("Given directory does not exist or is a file : " + str(directory))
    # print('\tRead Dicom', directory)
    lstFilesDCM = natsort.natsorted(glob.glob(os.path.join(directory, filepattern)))
    # print('\tLength dicom series', len(lstFilesDCM))
    # Get ref file

    resolution = np.zeros((len(lstFilesDCM), 3))
    center = np.zeros((len(lstFilesDCM), 3))
    spacing = np.zeros((len(lstFilesDCM)))

    #idx_to_remove = []
    for i, file in enumerate(lstFilesDCM):
        # to ignore empty slices in beginning
        #file_bc = file.replace('/dcm/','/BODY_CONTOUR/').replace('.dcm','.png')
        #bc = np.array(Image.open(file_bc))
        #if bc.sum() == 0 and i < 10:
        #    idx_to_remove.append(i)
        #    continue
        # TODO: inspect if there is a source fix to InvalidDicom Errors
        ds = dicom.read_file(file, force=True)
        # source: https://stackoverflow.com/questions/44492420/pydicom-dataset-object-has-no-attribute-transfersyntaxuid
        ds.file_meta.TransferSyntaxUID = pydicom.uid.ImplicitVRLittleEndian
        resolution[i, :] = (float(ds.PixelSpacing[0]), float(ds.PixelSpacing[1]), float(ds.SpacingBetweenSlices))
        resolution[i, :] = resolution[i, :] / 1000  # convert from mm to meters
        if centering_method == 'center_on_array':
            # This minus sign should be + but it does not really matter since we will train centered on smpl
            # I should remove the - if we realign SMPL to have the body arounf the origin instead of one meter away or so
            center[i, :2] = np.array(ds.pixel_array.shape) / 2
        else:
            center[i] = - np.array((float(ds.ImagePositionPatient[0]), float(ds.ImagePositionPatient[1]),
                                    float(ds.ImagePositionPatient[2])))
        center[i, 2] = 0  # z mri coordinate is the slice index
        spacing[i] = float(ds.SpacingBetweenSlices) / 1000

    #resolution = np.array([f for i, f in enumerate(resolution) if i not in idx_to_remove])
    #center = np.array([f for i, f in enumerate(center) if i not in idx_to_remove])
    #spacing = np.array([f for i, f in enumerate(spacing) if i not in idx_to_remove])

    return resolution, center, spacing

def slice2pc(slice, resolution, center):
    arr = slice[:, :, None]
    pc = arr2pc(arr, resolution[None,:], center[None,:])  # z-axis is range(num_slices). concatenate
    return pc

def _get_subject_dicom_resolution_center(subject_path, seg_name='dcm', idx=None):
    # seg_name = dicom_folder_name(dataset_name) # dcm
    dcm_folder = get_subject_seg_folder(subject_path, seg_name)

    subject_name = os.path.basename(subject_path)

    # Some subjects use as the per slice center the subjects position given by the dicom files
    # (while the others use as center the center of the array slice)
    subjects_using_dicom_center = females_using_dicom_center + males_using_dicom_center

    if subject_name in subjects_using_dicom_center:
        # import ipdb; ipdb.set_trace()
        res, center, _ = get_dicom_resolution_center(dcm_folder, filepattern="*.dcm",
                                                  centering_method='center_on_slice_origin')
    else:
        res, center, _ = get_dicom_resolution_center(dcm_folder, filepattern="*.dcm", centering_method='center_on_array')

    # Correct centers

    if subject_name in offset_infos:
        mri_contour_arr, _ = get_subject_seg_array(subject_path, seg_name='BODY_CONTOUR')
        offset_items = offset_infos[subject_name]
        for oi in offset_items:
            i0, i1 = oi["indices"]
            s1, s2 = oi["span"]
            if idx is not None:
                i0, i1 = idx-1, idx
                s1, s2 = idx, None

            # import ipdb; ipdb.set_trace()
            slice1 = slice2pc(mri_contour_arr[:, :, i0], res[i0], center[i0])[0][:, :2]
            slice2 = slice2pc(mri_contour_arr[:, :, i1], res[i1], center[i1])[0][:, :2]

            # Align x with table in min(x)
            x_offset = min(slice2[:, 0]) - min(slice1[:, 0])

            # align y with slice center
            # import ipdb; ipdb.set_trace()
            y1 = (min(slice1[:, 1]) + max(slice1[:, 1])) / 2
            y2 = (min(slice2[:, 1]) + max(slice2[:, 1])) / 2
            y_offset = y2 - y1

            # nb_slices_to_offset = mri_contour_arr[:,:, s1:s2].shape[-1]
            # per_slice_offset_meters =  x_offset * np.ones(nb_slices_to_offset)
            per_slice_x_offset_pixels = x_offset * 1 / res[s1:s2][:, 0]
            per_slice_y_offset_pixels = y_offset * 1 / res[s1:s2][:, 1]

            print(f"number of slices to offset : {len(per_slice_x_offset_pixels)}")
            print(f"x_offset: {x_offset}")
            print(f"y_offset: {y_offset}")

            center[s1:s2, 0] += per_slice_x_offset_pixels
            center[s1:s2, 1] += per_slice_y_offset_pixels

    return res, center


def get_subject_dicom_resolution_center(subject_path, seg_name='dcm'):
    dcm_folder = get_subject_seg_folder(subject_path, seg_name)
    res, center, _ = get_dicom_resolution_center(dcm_folder, filepattern="*.dcm", centering_method='center_on_array')
    return res, center

def get_subject_dicom_resolution_center_offset_corrected(subject_path, idx_to_rem=None, seg_name='dcm'):
    arr, _ = get_subject_seg_array(subject_path, seg_name='BODY_CONTOUR')
    n_dcms = arr.shape[-1]#len(glob.glob(path.join(dcm_path, '*.dcm')))
    # valid idxs
    invalid_idxs = np.where(np.sum(arr, axis=(0, 1)) == 0)[0]
    dcm_path = get_subject_seg_folder(subject_path, seg_name)
    res, center, spacing = get_dicom_resolution_center(dcm_path, filepattern="*.dcm", centering_method='center_on_array')

    res = np.array([f for i, f in enumerate(res) if i not in idx_to_rem])
    center = np.array([f for i, f in enumerate(center) if i not in idx_to_rem])
    spacing = np.array([f for i, f in enumerate(spacing) if i not in idx_to_rem])
    n_dcms = n_dcms - len(idx_to_rem)

    # correction
    pc_path = path.join(subject_path, 'pc', 'BODY_CONTOUR_pc.ply')
    out_pc_file = path.join(subject_path, 'pc', 'BODY_CONTOUR_pc_corrected.ply')
    sid = path.basename(subject_path)
    # dcm folder
    dcm_exists = check_create_folders(dcm_path, option='check')
    if not dcm_exists:
        log_print(f"DCM folder for subject {sid} does not exist. Skipping.")
        return
    pcd_offset_all, _, _, _ = compute_offsets(sid, pc_path, out_pc_file, n_dcms, invalid_idxs)
    center_with_offset = compute_center_with_offset(pcd_offset_all, res, center)
    return res, center_with_offset

def compute_center_with_offset(pcd_offset_all, res_all, center_all):
    assert len(pcd_offset_all) == len(center_all), "Number of offsets and centers do not match"
    center_all = np.flip(center_all, axis=0)
    center_offset = []
    for i, v in enumerate(pcd_offset_all):
        pc_offset = v
        resolution = np.diag(res_all[i])
        zero_mask = resolution == 0
        resolution[zero_mask] = np.nan
        offset_in_pixels = pc_offset / np.diag(resolution)
        x_offset, y_offset = offset_in_pixels[0], offset_in_pixels[1]
        center_with_x_offset = center_all[i][0] + x_offset
        center_with_y_offset = center_all[i][1] + y_offset
        center_offset.append([center_with_x_offset, center_with_y_offset, 0.])
    center_offset = np.array(center_offset)
    center_offset = np.flip(center_offset, axis=0)
    print(f"X offset range: ({center_offset[:,0].min()},{center_offset[:,0].max()})")
    print(f"Y offset range: ({center_offset[:, 1].min()},{center_offset[:, 1].max()})")
    return center_offset

def compute_offsets(
        sid,
        pc_path,
        out_pc_file,
        n_dcms,
        invalid_idxs
):
    list_of_pcds = []
    list_of_bad_pcds = []

    distance_plot = []

    pointcloud = pc_path
    fixed_pointcloud = out_pc_file.split('.')[0] + '_abdel.ply'

    # args
    Full_body = False
    visualize = False

    # Open pointcloud in open3d
    pcd = o3d.io.read_point_cloud(pointcloud)
    aabb = pcd.get_axis_aligned_bounding_box()

    # Ignore outlier points
    mesh_path = os.path.join(os.path.dirname(os.path.dirname(pointcloud)), 'img_0_freev.ply')
    from core.package import PackageMachann
    body_part_dict = PackageMachann.get_vertex_idx_to_body_part_mapping("./data_processing/data/smpl_vert_segmentation.json")
    mesh = trimesh.load(mesh_path)
    if body_part_dict == False:
        body_part_dict = PackageMachann.get_vertex_idx_to_body_part_mapping("./data/smpl_vert_segmentation.json")
    assert body_part_dict is not False, print("Body part dict not found")
    query = trimesh.proximity.ProximityQuery(mesh)
    bad_pts_idx = []
    for i, point in enumerate(np.array(pcd.points)):
        dist, vertex_idx = query.vertex(point)
        part = body_part_dict.get(vertex_idx, None)
        #if part not in ['hips', 'spine', 'spine1', 'spine2']:
        #continue
        if dist < 0.03:
            continue
        else:
            bad_pts_idx.append(i)
            #print(f"Distance between point {point} and vertex {vertex_idx} is {dist * 100} cm")

    good_idx = [i for i in range(len(np.array(pcd.points))) if i not in bad_pts_idx]

    if visualize:
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        o3d.visualization.draw_geometries([mesh, pcd])
        display_inlier_outlier(pcd, good_idx)

    # remove bad points from pcd
    pcd = pcd.select_by_index(good_idx)

    # Change colour
    pcd.paint_uniform_color((0, 0, 1))
    # Create slices
    length = aabb.max_bound[2] - aabb.min_bound[2]
    offset = 0.02 #0.01 #length / n_dcms  # 0.01
    old_bbx = None
    number_of_slices = int(length / offset)
    list_of_bad_slices = []

    number_of_valid_slices = 0 #int(length / offset)

    # initialize pointcloud instance and global added offset
    new_pcd = o3d.geometry.PointCloud()
    pcd_offset = np.array([0., 0., 0.])
    pcd_offset_all = []
    print(f"SID: {sid}, Z-offset: {offset}, N_slices: {number_of_slices+2}")

    iter = int(length / offset)+2
    slices_all = []
    for slices in range(iter):
        number_of_valid_slices += 1
        # Create cropping bbx (every offset length)
        #bbox = o3d.geometry.AxisAlignedBoundingBox(
        #    min_bound=aabb.min_bound + np.array([0., 0., length - (slices + 1) * offset]),
        #    max_bound=aabb.max_bound - np.array([0., 0., slices * offset]))
        bbox = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=aabb.min_bound + np.array([0., 0., length - (2*slices + 1)/2 * offset]),
            max_bound=aabb.max_bound - np.array([0., 0., slices * offset - (offset/2)]))

        bbox.color = (1, 0, 0)
        # Crop point cloud
        cropped_pcd = pcd.crop(bbox)

        cropped_bbx = cropped_pcd.get_axis_aligned_bounding_box()
        cropped_bbx.color = (1, 0, 0)

        drawable_cropped_bbx = o3d.geometry.AxisAlignedBoundingBox(
            min_bound=cropped_bbx.min_bound - np.array([0., 0., offset/2]),
            max_bound=cropped_bbx.max_bound + np.array([0., 0., offset/2]))
        drawable_cropped_bbx.color = (0, 1, 0)

        if ('DEBUG' in os.environ and os.environ['DEBUG'] is not None):
            o3d.visualization.draw_geometries([cropped_pcd, cropped_bbx])
            o3d.visualization.draw_geometries([cropped_pcd, drawable_cropped_bbx], )

        # Get centers and distances if the bbx has a precedent
        if (old_bbx is not None):
            two_d_old = np.asarray(old_bbx.get_box_points())[[0, 1, 2, -1], :2]
            two_d_new = np.asarray(drawable_cropped_bbx.get_box_points())[[0, 1, 2, -1], :2]
            if ((two_d_new == 0).all()): #or (two_d_old == 0).all()):
                if ('DEBUG' in os.environ and os.environ['DEBUG'] is not None):
                    print(f"Skipped {slices}")
                number_of_valid_slices -= 1
                #print("CONTINUED at: ", slices)
                continue

            # DEBUG rectangles
            if ('DEBUG' in os.environ and os.environ['DEBUG'] is not None):
                fig, ax = plt.subplots()
                for arr in two_d_new:
                    ax.add_patch(plt.Circle(arr, 0.001, color='r'))
                for arr in two_d_old:
                    ax.add_patch(plt.Circle(arr, 0.001, color='b'))
                ax.autoscale_view()
                plt.gca().set_aspect('equal', adjustable='box')
                plt.show()

            # 2D displacement between two bbx (prjected on Z)
            two_d_distance = np.array(
                [
                    np.abs(two_d_old[2, 0] - two_d_new[2, 0]),
                    np.abs(two_d_old[3, 0] - two_d_new[3, 0]),
                    np.abs(two_d_old[2, 1] - two_d_new[2, 1]),
                    np.abs(two_d_old[0, 1] - two_d_new[0, 1])
                ]
            )
            # Helper Viz
            distance_plot = np.append(distance_plot, two_d_distance, axis=0)

            # get distance percentages wrt to old bbx with threshold
            # The heurestic is to use a constant percentage but with a scaling that is adapted to the expected displacement
            scale = np.array(
                [
                    old_bbx.get_extent()[0] * 0.2,  # Tighter on the front
                    old_bbx.get_extent()[0] * 3.5,  # Not so tight on back, right and left resp.
                    old_bbx.get_extent()[1],
                    old_bbx.get_extent()[1],
                ]
            )
            # if bbox not empty but has points and below certain length of body
            if ((two_d_distance / scale * 100 > 10.).any()):
                if (slices > int(2.5 * int(length / offset)) / 4 or slices < int(
                        int(length / offset) / 2.3) and not Full_body):
                    drawable_cropped_bbx.color = (1, 1, 0)
                    list_of_pcds[-1].color = (1, 1, 0)
                else:
                    drawable_cropped_bbx.color = (1, 0, 0)
                    list_of_pcds[-1].color = (1, 0, 0)

                    if (sid not in list_of_bad_slices):
                        list_of_bad_pcds.append(sid)
                        # Add offset
                        pcd_offset += [np.min(np.array(drawable_cropped_bbx.get_box_points())[:,0]) - np.min(np.array(old_bbx.get_box_points())[:,0]),
                                       (drawable_cropped_bbx.get_center() - old_bbx.get_center())[1],
                                       0.]

                        slices_all.append(slices)  # zero indices

                # DEBUG
                if ('DEBUG' in os.environ and os.environ['DEBUG'] is not None):
                    o3d.visualization.draw_geometries([pcd, drawable_cropped_bbx, list_of_pcds[-1]], )
        old_bbx = drawable_cropped_bbx
        list_of_pcds.append(drawable_cropped_bbx)
        # Create new point cloud
        pcd_offset_all.append(pcd_offset.copy())
        new_pcd.points.extend(np.asarray(cropped_pcd.points) - pcd_offset)
    # plot displacement per slice
    if ('DEBUG' in os.environ and os.environ['DEBUG'] is not None):
        plt.close('all')
        plt.bar(range(number_of_valid_slices), distance_plot.reshape(-1, 4)[:, 0], label='front')
        plt.bar(range(number_of_valid_slices), distance_plot.reshape(-1, 4)[:, 1], label='back')
        plt.bar(range(number_of_valid_slices), distance_plot.reshape(-1, 4)[:, 2], label='right')
        plt.bar(range(number_of_valid_slices), distance_plot.reshape(-1, 4)[:, 3], label='left')
        plt.legend()
        plt.show(block=False)

    list_of_pcds.append(pcd)
    if (visualize):
        o3d.visualization.draw_geometries(list_of_pcds)

    if (visualize):
        o3d.visualization.draw_geometries([new_pcd])

    # save point cloud
    #o3d.io.write_point_cloud(fixed_pointcloud, new_pcd)
    # TODO: HACK
    # with correct removal of empty and noisy images, code will skip this bit
    if len(pcd_offset_all) > n_dcms:
        diff = len(pcd_offset_all) - n_dcms
        print(f"WARNING: {diff} more offsets than expected")
        # trim last offset diff times
        for i in range(diff):
            pcd_offset_all.pop()
    elif len(pcd_offset_all) < n_dcms:
        diff = n_dcms - len(pcd_offset_all)
        print(f"WARNING: {diff} less offsets than expected")
        # add last offset diff times
        #for i in invalid_idxs:
        if i < 50:
            pcd_offset_all.append(pcd_offset_all[-1])
        else:
            pcd_offset_all.insert(0, pcd_offset_all[1])

        if len(pcd_offset_all) < n_dcms:
            # probably there is a noisy slice ignored in original pc.
            diff = n_dcms - len(pcd_offset_all)
            print(f"WARNING: {diff} less offsets probably noisy ims ignored by pc. Inserting dummy offset at hand position. Could be feet.")
            for i in range(diff):
                pcd_offset_all.insert(0, pcd_offset_all[1])
    else:
        print("No of Offsets are correct")
    print(f"ALL slices: {slices_all}")
    return pcd_offset_all, slices_all, offset, number_of_slices

def display_inlier_outlier(cloud, ind):
    inlier_cloud = cloud.select_by_index(ind)
    outlier_cloud = cloud.select_by_index(ind, invert=True)

    print("Showing outliers (red) and inliers (gray): ")
    outlier_cloud.paint_uniform_color([1, 0, 0])
    inlier_cloud.paint_uniform_color([0.8, 0.8, 0.8])
    o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud])


def slice_folder2numpy_array(im_list, img_files=None):
    # import ipdb; ipdb.set_trace()
    valid_index = [im_list[i].shape[1]==im_list[0].shape[1] for i in range(len(im_list))]
    nb_valid = len(np.where(valid_index)[0])
    if nb_valid < len(im_list):
        print(f'WARNING: only {nb_valid}/{len(im_list)} slices were used to build the 3D array because the other '
              f'slices shape was not matching. See function slice_folder2numpy_array.')
    filtered_im_list = [im_list[i] for i in np.where(valid_index)[0]]
    if img_files is not None:
        img_files = [img_files[i] for i in np.where(valid_index)[0]]
    im_3D = np.concatenate(filtered_im_list, axis=2)
    assert np.all(im_3D<=1), f'The segmentation array should contain values <= 1. Instead contains values {np.unique(im_3D)}'
    if not np.all(np.logical_or(im_3D==0, im_3D==1)):
        print('The values will be tresholded')
        # import ipdb; ipdb.set_trace()
        if np.max(im_3D)==1:
            im_3D[im_3D>0.5] = 1
            im_3D[im_3D<=0.5] = 0
        else:
            im_3D = (im_3D*255).astype('uint8')
    return im_3D, img_files



def get_subject_seg_folder(subject_path, seg_name):
    ''' Get the segmentation folder of a specific subject'''
    if seg_name !='BONE':
        path = join(subject_path, seg_name)
    else:
        path = join(subject_path, 'bone')
    return path


def get_subject_seg_images(subject_path, seg_name, return_idx_rem):
    ''' Get the list of the segmented images of a specific subject as numpy arrray'''
    vol_folder = get_subject_seg_folder(subject_path, seg_name)
    assert os.path.exists(vol_folder), f'Folder {vol_folder} does not exist.'
    #img_files = [file for file in os.listdir(vol_folder) if file.endswith(".png")]

    #if 'machann_old' in vol_folder:
    #vol_folder = vol_folder.replace('BODY_CONTOUR', 'ALL')
    #print("WARNING: Handling filename mismatches in old machann.")

    img_files = [file for file in os.listdir(vol_folder) if file.endswith(".png")]
    img_files.sort()

    assert len(img_files) > 0, f'Not image found in folder {vol_folder}'
    im_list = []
    idx_to_rem = []
    for idx, im_f in enumerate(img_files):
        # print(f'Loading image from {os.path.join(vol_folder, im_f)}')
        # ifnore images if empty
        im = plt.imread(os.path.join(vol_folder, im_f))
        im = im[..., np.newaxis]
        im_list.append(im)

    if return_idx_rem:
        # remove idx list for BODY_CONTOUR when empty
        vol_folder_fe = get_subject_seg_folder(subject_path, 'BODY_CONTOUR')
        img_files_fe = [file for file in os.listdir(vol_folder) if file.endswith(".png")]
        img_files_fe.sort()
        for idx, im_f in enumerate(img_files_fe):
            # print(f'Loading image from {os.path.join(vol_folder, im_f)}')
            # ifnore images if empty
            im = plt.imread(os.path.join(vol_folder_fe, im_f))
            if np.sum(np.array(im)) == 0 and (idx < 10 or idx>90):
                idx_to_rem.append(idx)
                continue

        # remove idx list for BODY_CONTOUR when noise
        noise_filepaths, noise_idxs = find_filepaths_noisy_mri(subject_path)
        print(f"Noisy images: {noise_filepaths}")
        print(f"Empty images: {idx_to_rem}")
        idx_to_rem = idx_to_rem + noise_idxs
        if len(idx_to_rem) != 0:
            img_files = [f for i, f in enumerate(img_files) if i not in idx_to_rem]
            im_list = [f for i, f in enumerate(im_list) if i not in idx_to_rem]
    return im_list, img_files, idx_to_rem


def get_subject_seg_array(subject_path, seg_name, return_idx_rem=False):
    im_list, img_files, idx_to_rem = get_subject_seg_images(subject_path, seg_name, return_idx_rem)  # list of all BODY_CONTOURS as np array
    array, img_files = slice_folder2numpy_array(im_list, img_files)  # concat all BODY_CONTOURS to get 3D array
    if return_idx_rem:
        return array, img_files, idx_to_rem
    else:
        return array, img_files


def get_subject_seg_all_array(subject_path):
    ''' Get the dictionary of the segmented images of a specific subject and attribute values for the different values'''
    arr_dict = {}
    list_seg = [ 'Femur', 'Humerus', 'Pelvis','Radius-Ulna','Teeth','Tibia-Fibula', 'BODY']
    for seg in list_seg:
        arr_dict[seg], _ = get_subject_seg_array(subject_path, seg)
    try:
        # Generate a "NO" mask : ~AT & ~VAT & ~LT
        arr_dict['NO'] = (sum([arr_dict[seg] for seg in ['Femur', 'Humerus', 'Pelvis','Radius-Ulna','Teeth','Tibia-Fibula']]) == 0)
    except:
        import ipdb
        ipdb.set_trace()
    return arr_dict

def get_subject_dcm_all_array(subject_path, normalize=True):
    ''' Get the array of the segmented images of a specific subject and attribute values for the different values'''
    vol_folder = join(subject_path, 'dcm')
    assert os.path.exists(vol_folder), f'Folder {vol_folder} does not exist.'
    img_files = [file for file in os.listdir(vol_folder) if file.endswith(".dcm")]
    img_files.sort()
    assert len(img_files) > 0, f'Not image found in folder {vol_folder}'
    im_list = []
    for im_f in img_files:
        ds = ConvertMachann.fetch_png(os.path.join(vol_folder, im_f), normalize=normalize)
        im_list.append(ds[..., np.newaxis])
    im_list = np.concatenate(im_list, axis=2) # feet to hands
    return im_list

def slices_to_pc(subject_path, seg, offset_resolution, offset_center, label=False, with_offsets=False):
    subject_name = os.path.basename(subject_path)
    if with_offsets and seg=='BODY_CONTOUR':
        mri_contour_arr, img_files, idx_to_rem = get_subject_seg_array(subject_path, seg_name=seg, return_idx_rem=True)
        resolution, center = get_subject_dicom_resolution_center_offset_corrected(subject_path, idx_to_rem)
        offset_resolution, offset_center = resolution, center
    elif with_offsets and seg in ['Femur', 'Humerus', 'Pelvis', 'Radius-Ulna', 'Teeth', 'Tibia-Fibula', 'Femur_CONTOUR',
                                  'Humerus_CONTOUR', 'Pelvis_CONTOUR', 'Radius-Ulna_CONTOUR', 'Teeth_CONTOUR',
                                  'Tibia-Fibula_CONTOUR']:
        mri_contour_arr, img_files, idx_to_rem = get_subject_seg_array(subject_path, seg_name=seg, return_idx_rem=True)
        resolution, center = offset_resolution, offset_center
    else:
        mri_contour_arr, img_files = get_subject_seg_array(subject_path, seg_name=seg, return_idx_rem=False)
        resolution, center = get_subject_dicom_resolution_center(subject_path)
    if label:
        pc, labeled_images = arr2pc_labeled(mri_contour_arr, resolution, center, img_files, subject_path)
        assert pc.shape[0] > 0, f"Empty pc for {subject_name}"
        return pc, labeled_images, None, None
    else:
        # res and center is always from BODY_CONTOUR
        # mri_contour_arr is computed for AT, VAT, LT, BODY_CONTOUR etc.
        assert mri_contour_arr.shape[-1] == resolution.shape[
            0], f"{mri_contour_arr.shape[-1]} does not match {resolution.shape[0]} for seg {seg}"
        assert mri_contour_arr.shape[-1] == center.shape[0], f"{mri_contour_arr.shape[-1]} does not match {center.shape[0]}"
        pc, values = arr2pc(mri_contour_arr, resolution, center)
        # assert pc.shape[0] > 0, f"Empty pc for {subject_name}"
        return pc, values, offset_resolution, offset_center


def filter_contour_pc(pts):
    z_arr = np.unique(pts[:, 2])
    z_list = list(z_arr)
    z_list = z_list[:5] + z_list[-5:]
    valid_pts = np.ones(pts.shape[0])
    for z in z_list:
        pts_slice_id = np.where(pts[:, 2] == z)[0]

        if (np.max(pts[pts_slice_id, 0]) - np.min(pts[pts_slice_id, 0])) > (
                0.95 * (np.max(pts[:, 0]) - np.min(pts[:, 0]))) and \
                (np.max(pts[pts_slice_id, 1]) - np.min(pts[pts_slice_id, 1])) > (
                0.95 * (np.max(pts[:, 0]) - np.min(pts[:, 1]))):
            print(f"Discarding slice {z}")
            valid_pts[pts_slice_id] = 0
    # Mesh(pts, f=[], vc=valid_pts).show()
    # import ipdb; ipdb.set_trace()
    return np.where(valid_pts)


def generate_pcs(subject_path, palette, display=False, label=False, with_offsets=False):

    pv.global_theme.axes.show = True
    if display:
        plotter = pv.Plotter()
    else:
        plotter = pv.Plotter(off_screen=True)
    plotter.show_bounds()
    pts_all_bones = []
    colors_all_bones = []
    pts_all = []
    colors_all = []
    pc_folder = os.path.join(subject_path, 'pc')

    if not os.path.exists(pc_folder):
        os.makedirs(pc_folder)

    offset_resolution, offset_center=None,None

    # for i,seg in enumerate(['BODY_CONTOUR', 'AT', 'LT']):
    for i, seg in enumerate(['BODY_CONTOUR', 'AT','LT','VAT','Lung','Femur', 'Humerus', 'Pelvis','Radius-Ulna','Teeth','Tibia-Fibula','Femur_CONTOUR','Humerus_CONTOUR','Pelvis_CONTOUR','Radius-Ulna_CONTOUR','Teeth_CONTOUR','Tibia-Fibula_CONTOUR']):
        if with_offsets and seg in ['BODY_CONTOUR','Femur', 'Humerus', 'Pelvis','Radius-Ulna','Teeth','Tibia-Fibula','Femur_CONTOUR','Humerus_CONTOUR','Pelvis_CONTOUR','Radius-Ulna_CONTOUR','Teeth_CONTOUR','Tibia-Fibula_CONTOUR']:
            pc_path = os.path.join(pc_folder, f'{seg}_pc_corrected.ply')
        else:
            pc_path = os.path.join(pc_folder, f'{seg}_pc.ply')

        pts, values, offset_resolution, offset_center= slices_to_pc(subject_path, seg, offset_resolution, offset_center, with_offsets=with_offsets)

        if seg == 'BODY_CONTOUR' and with_offsets==False:
            valid_idx = filter_contour_pc(pts)
            if not len(valid_idx[0]) == values.shape[0]:
                print(f"WARNING: {len(valid_idx[0])} points were filtered from the point cloud")
            # Clean the first and last slices artifacts
            pts, values = pts[valid_idx], values[valid_idx]
        if pts.shape[0] > 0:
            if seg not in ['BODY_CONTOUR','Femur_CONTOUR','Humerus_CONTOUR','Pelvis_CONTOUR','Radius-Ulna_CONTOUR','Teeth_CONTOUR','Tibia-Fibula_CONTOUR']:
                color=palette[seg]['value']
            elif seg in ['Femur_CONTOUR','Humerus_CONTOUR','Pelvis_CONTOUR','Radius-Ulna_CONTOUR','Teeth_CONTOUR','Tibia-Fibula_CONTOUR']:
                color=palette[seg.replace('_CONTOUR','')]['value']

            else:
                color=[125,125,125]
            color.append(1.0)
            if len(color)>4:
                color.pop(-1)
            color=np.array(color)

            n_points=pts.shape[0]
            color_n = np.tile(color,(n_points,1))
            if seg in ['Femur_CONTOUR','Humerus_CONTOUR','Pelvis_CONTOUR','Radius-Ulna_CONTOUR','Teeth_CONTOUR','Tibia-Fibula_CONTOUR']:
                pts_all_bones.append(pts)
                colors_all_bones.append(color_n)
            elif seg=='BODY_CONTOUR':
                pc_path_all=pc_path
                pts_all.append(pts)
                colors_all.append(color_n)
            #plot_pc(ts, pts, color=i, label=seg, plot=True)
            # Mesh(pts).show()
            if not label:
                print(f'Saving point cloud as {pc_path}')

                pct = trimesh.PointCloud(pts,colors=color_n)
                pct.export(pc_path)
                #Mesh(pts).write_ply(pc_path)

    pts_all_bones = np.vstack(pts_all_bones)
    colors_all_bones = np.vstack(colors_all_bones)


    pct_bones = trimesh.PointCloud(pts_all_bones, colors=colors_all_bones)
    if with_offsets:
        pct_bones.export(os.path.join(pc_folder, 'BONES_CONTOUR_pc_corrected.ply'))
    else:
        pct_bones.export(os.path.join(pc_folder, 'BONES_CONTOUR_pc.ply'))


    pts_all = np.vstack(pts_all)
    colors_all = np.vstack(colors_all)


    pct = trimesh.PointCloud(pts_all, colors=colors_all)

    pct.export(os.path.join(pc_folder, pc_path_all))


if __name__ == '__main__':
    subject_path = "/media/varora/LaCie/Datasets/machann_v4/processed/segmented/female/AF"#GKF5_AK_1614"
    #plot_folder(subject_path, save_path=None, bone=True)
    #generate_pcs(subject_path, label=False, with_offsets=True)
    mri_values = get_subject_dcm_all_array(subject_path, normalize=False)
    print(mri_values[:,:,0])
