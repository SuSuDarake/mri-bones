import argparse
from os.path import join
import open3d as o3d
import numpy as np
import os
from tqdm import tqdm

blacklist = [
    'RES_3045_JB', 'TULIP_1548_HR', 'NUP_2623_EL', 'TULIP_1645_GZ', 'KE1162', 'GS300553', 'MS695',
    'NASI_3269_BS', 'GKF_DBneu_', 'NASI_3430_KU', 'PLIS_3602_HN', 'NUP_2436_MK', 'PLIS_4031_KF', 'GKF_TSneu_',
    'PLIS_2902_MH', 'TULIP002_1633_IK', 'TULIP_1365_GS', 'PLIS_3131_BH', 'NASI_3434_MB', 'PLIS_3653_WG',
    'RIM0_2008_UZ', 'NUP_2510_CV', 'NASI_3421_MK', 'PLIS_1883_UB', 'KDneu', 'PLIS_517_CB', 'GKF_EFneu_',
    'PLIS_3971_LW', 'CR260152', 'NUP_2506_MD', 'PREG_3276_GS', 'PLIS_3376_PL', 'PLIS_3692_AB', 'PLIS_3856_MN',
    'TULIP00_1515_RH', 'PLIS_3972_BV', 'CD1490', 'TULIP002_1509_YS', 'PLIS_3610_MD', 'PLIS_4105_IG',
    'NRE_3217_VM', 'PLIS_3284_KH', 'PREG_3897_HP'
]

goodlist = [
    'PLIS_2619_SL', 'TULIP002_1585_MS', 'PLIS_3089_MS', 'GKF_BS_neu_', 'PLIS_3864_RF', 'NUP_2497_MN',
    'PLIS_3009_BT', 'NUP_2460_DA', 'JK569', 'WW1463', 'PLIS_3772_RH', 'NASI_3408_EB', 'PREG_2982_SM'
]

male_train = [
    "NASI_3210_MK",
    "NUP_2590_SB",
    "PLIS_3060_AM",
    "RIM0_2040_GR",
    "RES_2924_MK",
    "TULIP002_1572_JK",
    "NUP_2257_MJ",
    "NASI_3430_KU",
    "PLIS_3214_ML",
    "GKF_MPneu_",
    "TULIP002_1633_IK",
    "NUP_2648_FK",
    "PLIS_3131_BH",
    "NUP_1739_UB",
    "TULIP002_1534_JF",
    "PLIS_3913_US",
    "PLIS_2902_MH",
    "NRE_3470_CE",
    "TULIP00_1812_SS",
    "TA1329",
    "PLIS_3086_UW",
    "PLIS_3291_SZ",
    "TULIP002_1641_WS",
    "NUP_2436_MK",
    "MS695",
    "RES2_3103_US",
    "TULIP00_1378_GZ",
    "NRE_3474_ED",
    "RES_3057_MH",
    "PLIS_3817_RH",
    "NUP_2326_SS",
    "PLIS_3521_PC",
    "NASI_3227_FS",
    "RES2_3083_WD",
    "NUP_2497_MN",
    "PLIS_3814_WP",
    "GKF_TAneu_",
    "RES_2937_GE",
    "RES_2941_DG",
    "TULIP_1577_ZT",
    "PLIS_4062_BD",
    "PLIS_3262_NR",
    "PLIS_4053_JS",
    "KDneu",
    "PLIS_4020_SS",
    "NUP_2510_CV",
    "TULIP002_1334_KK",
    "GD1489",
    "NUP_2507_LL",
    "NUP_2647_BP",
    "KE1162",
    "HW1424",
    "PLIS_4037_JR",
    "BJ170559_",
    "RES_3300_DP",
    "PLIS_3818_HS",
    "RIM0_2008_UZ",
    "RES2_3096_KP",
    "TULIP_1365_GS",
    "PLIS_4109_BK",
    "NASI_3312_HG",
    "RES_2989_SF",
    "PLIS_2458_RN",
    "TULIP00_485_RM",
    "GKF_DBneu_",
    "TULIP002_1671_DH",
    "JB_201153",
    "RM1249",
    "PLIS_4031_KF",
    "HH1286",
    "NRE_2950_WW",
    "TULIP_1410_TZ"
]

female_test = [
    "JF1444",
    "NASI_3343_SZ",
    "NRE_2403_DZ",
    "PREG_3304_CK",
    "PLIS_3546_SM",
    "PREG_3195_CM",
    "ST513",
    "TULIP_1363_CP",
    "NASI_3164_ED",
    "YB915",
    "NASI_3327_AF",
    "TULIP00_1600_AS",
    "NASI_3408_EB",
    "GKF5_AK_1614",
    "PLIS_1051_HK",
    "TULIP_803_ES",
    "TULIP00_1933_SG",
    "PLIS_3613_GF",
    "TULIP002_86_DC",
    "PREG_3780_NZ",
    "PREG_3603_JB",
    "NUP_2237_JM",
    "PREG_3659_GK",
    "PLIS_3537_HR",
    "BZ1456",
    "TULIP002_1543_RF",
    "PREG_3608_OB",
    "PREG_3487_RG",
    "PREG_3372_SR",
    "NASI_2376_AH",
    "NUP_2778_MF",
    "NASI_3163_PK",
    "TULIP_1408_JV",
    "NUP_2462_CS",
    "TULIP00_1524_CS",
    "PREG_3441_LS",
    "NASI_3420_AS",
    "PLIS_3790_MM"
]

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
    vis.add_geometry(data['mri_skel_mesh'].compute_vertex_normals().paint_uniform_color([0, 0., 1.]).translate((0, 0, 0)))


    vis.add_geometry(data['mri_skel_pc'].__copy__().translate((0, -1, 0)))
    vis.add_geometry(data['mri_skel_mesh'].__copy__().compute_vertex_normals().paint_uniform_color([0, 0., 1.]).translate((0, -1, 0)))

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
    vis.get_view_control().change_field_of_view(step=0)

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
    parser.add_argument('--sid', type=str, default='-1', help="Subject ID")
    parser.add_argument('--config_name', type=str, default='results_optim_JointsDisplacement_Poses_Betas_with_skin_surface_regularization')

    # get args
    args = parser.parse_args()

    """
    usage:
    python vis_results.pu -h
    python vis_results.py -p /media/veracrypt1/Datasets/mri_bones_dataset/mribones_dataset_clean/processed/segmented -o /media/veracrypt1/Datasets/mri_bones_dataset/mribones_dataset_clean/results  --sid AE249
    """

    all_sids_males = get_all_sids(join(args.data_path, 'male'))
    all_sids_females = get_all_sids(join(args.data_path, 'female'))

    all_sids = all_sids_males + all_sids_females

    all_sids = tqdm(all_sids)

    for sid in all_sids:
        if (args.sid != '-1' and args.sid != sid):
                continue
        if sid in blacklist:
            print(f"Skipping {sid}. Subject in blacklist.")
            continue

        gender = get_gender(sid, args.data_path)
        if not gender:
            print("check sid")
            exit()

        if sid not in female_test:
            continue

        tqdm.set_description(all_sids, desc=f"Visualizing {gender}/{sid}")

        sid_data_path = join(args.data_path, gender, sid)
        sid_result_path = join(args.results_path, gender, sid)

        paths_dict = get_all_paths(sid_data_path, sid_result_path, args.config_name)

        # visualize the sample
        sid_data = get_all_meshes_and_pointclouds(paths_dict)

        vis_sample(sid_data)


