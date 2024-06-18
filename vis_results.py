import argparse
from os.path import join
import open3d as o3d
import numpy as np
import os


def get_all_sids(data_path):
    # List to store folder paths
    sids = []
    # Iterate through the entries in the directory
    for entry in os.listdir(data_path):
        if os.path.isdir(join(data_path, entry)):
            sids.append(entry)
    return sids


def get_gender(sid, data_path):
    all_male_sids = get_all_sids(join(data_path, 'male'))
    if sid in all_male_sids:
        return 'male'
    all_female_sids = get_all_sids(join(data_path, 'female'))
    if sid in all_female_sids:
        return 'female'
    return None


def get_all_meshes_and_pointclouds(paths_dict):
    """Load all meshes and pointclouds from the provided dictionary paths in parallel."""
    # Read all files
    sid_data = {}
    for k, v in paths_dict.items():
        if '/pc/' in v:
            mesh_or_pc = o3d.io.read_point_cloud(v)
        else:
            mesh_or_pc = o3d.io.read_triangle_mesh(v)
        sid_data[k.split('_path')[0]] = mesh_or_pc
    return sid_data


def get_all_paths(data_path, results_path, config_name):
    return {
        "mri_smpl_mesh_path": join(data_path, 'mri_smpl.ply'),  # mri_smpl path
        "mri_skin_pc_path": join(data_path, 'pc', 'BODY_CONTOUR_pc_corrected.ply'),  # gt skin pc path
        "mri_skel_pc_path": join(data_path, 'pc', 'BONES_CONTOUR_pc_corrected.ply'),  # gt skeleton pc path
        "mri_skel_mesh_path": join(results_path, config_name, 'meshes', 'skel_fit.ply'),
        # get optimized skel fit mesh path
        "mri_skin_mesh_path": join(results_path, config_name, 'meshes', 'skin_fit.ply'),
        # get optimized skin mesh path
        "osso_mesh_path": join(results_path, 'osso', 'mri_smpl_skel_posed.ply'),  # get osso mesh path
        "skel_mesh_path": join(results_path, 'skel', 'skel_inf.ply')  # get skel mesh path
    }


def set_camera_front_view(vis):
    ctr = vis.get_view_control()
    parameters = ctr.convert_to_pinhole_camera_parameters()

    # Manually set the extrinsic matrix for a front view
    extrinsic = np.array([[1, 0, 0, 5],
                          [0, 2, 0, -2],  # Move the camera up a bit
                          [0, 0, 1, -5],  # Move the camera back
                          [0, 0, 0, 1]])

    parameters.extrinsic = extrinsic
    ctr.convert_from_pinhole_camera_parameters(parameters)


def vis_sample(data):
    """
    :param sample: HIT dataset sample
    :return:
    """
    coor_frame = o3d.geometry.TriangleMesh.create_coordinate_frame()

    # visualize sample
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # vis.add_geometry(coor_frame.translate((0, 1, 0)))

    # vis mesh-free-verts with pointcloud
    vis.add_geometry(data['mri_smpl_mesh'].compute_vertex_normals().paint_uniform_color([0, 1., 0.]))
    vis.add_geometry(data['mri_skin_pc'].translate((0, 0, 0)))
    vis.add_geometry(data['mri_skel_pc'].paint_uniform_color([1, 0., 0.]).translate((0, 0, 0)))

    vis.add_geometry(data['mri_skel_pc'].translate((0, -1, 0)))
    vis.add_geometry(data['mri_skel_mesh'].compute_vertex_normals().paint_uniform_color([0, 0., 1.]).translate((0, -1, 0)))

    vis.add_geometry(data['mri_skin_mesh'].compute_vertex_normals().translate((0, -2, 0)))
    vis.add_geometry(data['mri_smpl_mesh'].__copy__().translate((0, -2, 0)))

    vis.add_geometry(data['osso_mesh'].paint_uniform_color([1, 1., 1.]).compute_vertex_normals().translate((0, -3, 0)))
    vis.add_geometry(data['mri_skel_mesh'].__copy__().translate((0, -2, 0)))

    vis.add_geometry(data['skel_mesh'].paint_uniform_color([1, 1., 1.]).compute_vertex_normals().translate((0, -4, 0)))
    vis.add_geometry(data['mri_skel_mesh'].__copy__().translate((0, -3, 0)))

    # Set camera to front view
    ctr = vis.get_view_control()
    ctr.set_up(np.array([0, 0, 1]))
    ctr.set_front(np.array([-1, 0, 0]))
    vis.get_view_control().change_field_of_view(step=90)

    # render
    # vis.get_render_option().mesh_show_wireframe = True
    vis.get_render_option().point_size = 2
    vis.poll_events()
    vis.update_renderer()
    vis.run()

    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MRI Bones mesh GT and Results visualization')
    parser.add_argument('--data_path', '-p', type=str, default=None, help="Path of the processed data (root of male/female) input for mri_bones")
    parser.add_argument('--results_path', '-o', type=str, default=None, help="Path of the results data (root of male/female) output from mri_bones")
    parser.add_argument('--sid', type=str, default=None, help="Subject ID")
    parser.add_argument('--config_name', type=str, default='results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization')

    # get args
    args = parser.parse_args()

    """
    usage:
    python vis_results.pu -h
    python vis_results.py -p /media/veracrypt1/Datasets/mri_bones_dataset/mribones_dataset_clean/processed/segmented -o /media/veracrypt1/Datasets/mri_bones_dataset/mribones_dataset_clean/results  --sid AE249
    """

    gender = get_gender(args.sid, args.data_path)
    if not gender:
        print("check sid")
        exit()

    sid_data_path = join(args.data_path, gender, args.sid)
    sid_result_path = join(args.results_path, gender, args.sid)

    paths_dict = get_all_paths(sid_data_path, sid_result_path, args.config_name)

    # visualize the sample
    sid_data = get_all_meshes_and_pointclouds(paths_dict)

    vis_sample(sid_data)

