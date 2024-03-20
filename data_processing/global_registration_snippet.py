import numpy as np
import open3d as o3d
import copy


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
    print("Registering globally.")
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
    print("Done.")
    return result


def refine_registration_p2p(source, target, result_ransac):
    print("Registering locally.")
    threshold = 0.01
    print(":: Point-to-point ICP registration is applied on original point")
    print("   clouds to refine the alignment. This time we use a strict")
    print("   distance threshold %.3f." % threshold)
    result = o3d.pipelines.registration.registration_icp(
    source, target, threshold, result_ransac.transformation,
    o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=2000))
    print("Done.")
    return result


def refine_registration_p2plane(source, target, result_ransac, voxel_size):
    print("Registering locally.")
    distance_threshold = voxel_size * 0.4
    print(":: Point-to-plane ICP registration is applied on original point")
    print("   clouds to refine the alignment. This time we use a strict")
    print("   distance threshold %.3f." % distance_threshold)
    result = o3d.pipelines.registration.registration_icp(
        source, target, distance_threshold, result_ransac.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane())
    print("Done.")
    return result


def vis_source_target(source, target, t_global=None, t_local=None):
    source_temp = copy.deepcopy(source)
    target_temp = copy.deepcopy(target)
    source_temp.paint_uniform_color([1, 0.706, 0])
    target_temp.paint_uniform_color([0, 0.651, 0.929])
    if t_global is not None:
        source_temp.transform(t_global)
    if t_local is not None:
        source_temp.transform(t_local)
    o3d.visualization.draw_geometries([source_temp, target_temp])


def vis_local_global_registration(target_zero, source, target, t_global=None, t_local=None):
    target_zero.paint_uniform_color([1, 0, 0])
    target.paint_uniform_color([0, 1, 0])

    source_global = copy.deepcopy(source)
    source_global.paint_uniform_color([1, 0.706, 0])
    source_global.transform(t_global)

    source_local = copy.deepcopy(source)
    source_local.paint_uniform_color([0, 0.651, 0.929])
    source_local.transform(t_local)

    o3d.visualization.draw_geometries([target_zero, target, source_local, source_global])


def load_geometries(source_path, target_path, source_type='pc', target_type='pc'):
    if source_type == 'pc':
        source = o3d.io.read_point_cloud(source_path)
    else:
        source = o3d.io.read_triangle_mesh(source_path)
    if target_type == 'pc':
        target = o3d.io.read_point_cloud(target_path)
    else:
        target = o3d.io.read_triangle_mesh(target_type)
    return source, target


def extract_sampled_pc(source, target, source_type='pc', target_type='pc'):
    if 'pc' in [source_type, target_type]:
        if source_type == 'pc':
            n_points = np.shape(source.points)[0]
        else:
            n_points = np.shape(target.points)[0]
    else:
        n_points = 10000
    if source_type == 'pc':
        print(f"Source is pc.")
        source_pc = source
    else:
        print(f"Sampling source mesh to get pc with {n_points}")
        source_pc = source.sample_points_poisson_disk(number_of_points=n_points)
    if target_type == 'pc':
        print(f"Target is pc.")
        target_pc = target
    else:
        print(f"Sampling source mesh to get pc with {n_points}")
        target_pc = target.sample_points_poisson_disk(number_of_points=n_points)
    return source_pc, target_pc


if __name__ == '__main__':
    path_source = "/media/veracrypt1/Datasets/HIT_inference/mpi_dataset/v15_pretrained_femaleB_compfixed_nomri_mpi/test/meshes/epoch=00000_step=00000/machann0_female_03265/BONE.obj"
    path_target = "/media/veracrypt1/Datasets/mpi/processed/segmented/female/03265/pc/BONES_CONTOUR_pc.ply"
    source_type = "mesh"
    target_type = "pc"
    local_registration = True
    local_registration_type = 'p2plane'

    assert source_type in ['mesh', 'pc']
    assert target_type in ['mesh', 'pc']
    assert local_registration_type in ['p2p', 'p2plane']

    # load source and target pc/mesh
    source, target = load_geometries(
        source_path=path_source,
        target_path=path_target,
        source_type=source_type,
        target_type=target_type
    )

    # extract pc from pc/mesh
    source_pc, target_pc = extract_sampled_pc(
        source,
        target,
        source_type=source_type,
        target_type=target_type
    )

    # vis sampled pc
    vis_source_target(source_pc, target_pc, t_global=None, t_local=None)

    target_zero = copy.deepcopy(target_pc)

    # initialization
    xyz = (-np.pi / 2, 0, 0)
    R1 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)
    xyz = (0, np.pi / 2, 0)
    R2 = o3d.geometry.get_rotation_matrix_from_xyz(xyz)
    target_pc.rotate(R1, center=(0, 0, 0))
    target_pc.rotate(R2, center=(0, 0, 0))

    vis_source_target(source_pc, target_pc, t_global=None, t_local=None)

    # global registration
    voxel_size = 0.02  # 5 cm
    source_down, source_fpfh = preprocess_point_cloud(source_pc, voxel_size)
    target_down, target_fpfh = preprocess_point_cloud(target_pc, voxel_size)
    # get source-target transformation with ransac registration
    result_ransac = execute_global_registration(source_down, target_down,
                                                source_fpfh, target_fpfh,
                                                voxel_size)
    print(result_ransac.transformation)
    # vis source pc registered to target pc
    vis_source_target(source_down, target_down, t_global=result_ransac.transformation, t_local=None)

    # vis source registered to target
    vis_source_target(source, target, t_global=result_ransac.transformation, t_local=None)

    # refine registration with ICP point-to-plane
    if local_registration:
        if local_registration_type == 'p2plane':
            result_icp = refine_registration_p2plane(source_down, target_down, result_ransac, voxel_size)
            print(result_icp.transformation)
        else:
            result_icp = refine_registration_p2p(source_down, target_down, result_ransac)
            print(result_icp.transformation)
        # vis refined registration
        vis_local_global_registration(target_zero, source, target, t_global=result_ransac.transformation, t_local=result_icp.transformation)
        #vis_source_target(source, target, t_global=None, t_local=result_icp.transformation)



