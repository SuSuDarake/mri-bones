

# Input:
#   skel model - initialized with estimation of skel from the skin
#   per bone pointclouds
#   skin pointcloud ?

# Output:
#   skel pose parameters -> skel meshes
#   skel per bone scale parameters? new shape space? Use osso shape space?


def split_left_right_bone(pointcloud, mesh_left, mesh_right):

    # assign via closest mesh

    return left_pointcloud, right_pointcloud


#Different runs of the algorithm:
#   - just run for individual bones -> pose+trans+betas
#           - single bone does not have any motivation to fit properly the kinematic joint
#
#   - optimize for pairs or triplets:
#       + "hip" : {hip, femur_l, femur_r} -> even if proportions of bones are bad, the joint should be "okish" -> to validate
#       + "arms" : {humerus_r, radius_r + humerus_l, radius_l} ? -> optimize jointly to have the same beta?
#       + "femur_r" : {hip, femur_r, tibia_r} ? or all legs together
#       + "femur_l" : {hip, femur_l, tibia_l} ? -> check consistency with r? Impose consistency after?
#
#   - optimize all bones with one beta, trans + pose

# Plug the scaling betas for left and right?


def main():

    import argparse

    # Load model and data


    # Optimization
    # Identify per bone mesh - Left and right

    # for bone_id in ['humerus', 'femur', 'radius', 'tibia']
        # Identify for each pointcloud left and right
        # -> for each point in the pointcloud (femur) -> compute distance to both femur mesheses, assign label lef and right


    # Define per bone Losses
    # for bone_id in ['humerus_r', 'humerus_l',
    #                 'femur_r', 'femur_l',
    #                 'radius_r', 'radius_l',
    #                 'tibia_r', 'tibia_l',
    #                 'hip', ] #teeth?
        # all_losses.append( point2mesh(point, associated_mesh))

    # optimize skel pose + global translation + betas (of the individual bone)?

    # save_params

    # visu ?