# from utils.mesh import fuse_meshes, location_to_spheres
from joints_data import load_joints_dataset
from joint_utils import fuse_meshes, load_pkl, save_pkl, spheres_from_joints
import numpy as np
import data as dd
import pickle as pkl
import os
from tqdm import tqdm
from psbody.mesh import Mesh, MeshViewer
from psbody.mesh import Mesh
# from smplv import STAR
from psbody.mesh.lines import Lines
from skel.skel_model import SKEL
import torch
from psbody.mesh.mesh import Mesh
from psbody.mesh.meshviewer import MeshViewers, MeshViewer
from skel.kin_skel import skel_joints_name

def eval_regressor(name, out_path, skin_verts_list, skel_ldm_list, J_regressor, title, display=False):

    njoints = J_regressor.shape[0]
    nsamples = len(skin_verts_list) * 3
    nb_vertices = J_regressor.shape[1]

    # result = generate_samples(skin_datas, skel_datas, star_model, landmarks_set)
    vs = np.hstack(skin_verts_list).T
    js = np.hstack(skel_ldm_list).T

    assert(nsamples == vs.shape[0])
    assert(njoints == js.shape[1])
    assert(nb_vertices == vs.shape[1])

    print(f"Nb joints: {njoints}; Nb vertices: {nb_vertices};  cNb samples: {nsamples}")

    assert(vs.shape[0] )

    #Test results are coherent
    print("Test each joint prediction")
    res = np.zeros((njoints, 5))
    if True:
        per_joint_error = []
        for joint_id in tqdm(range(njoints)):
            # print(f"Testing joint {joint_id}")
            errors  = []
            for i in range(nsamples):
                from chumpy.ch import MatVecMult
                # import ipdb; ipdb.set_trace()
                eval = MatVecMult(J_regressor[joint_id], vs[i, :]) - js[i, joint_id]  # js[:,i]
                errors.append(eval[0].r[0])

            mean_error = np.mean(np.abs(errors))
            max_error = np.max(np.abs(errors))
            sparcity = np.sum(J_regressor[joint_id] > 0)
            normalized = np.sum(J_regressor[joint_id])
            # print(f"\tSample errors to joint: mean {np.mean(np.abs(errors))}; max {np.max(np.abs(errors))}")
            # print(f"\tSparcity {sparcity}")#sh, dst_skel
            # print(f"\tNormalized {normalized}")
            per_joint_error.append(np.abs(errors)*1000)

            res[joint_id,0] = joint_id
            res[joint_id,1] = mean_error
            res[joint_id,2] = max_error
            res[joint_id,3] = sparcity
            res[joint_id,4] = normalized

        import pandas
        res_array = pandas.DataFrame(res, 
                    columns=["joint_id","mean_error","max_error","sparcity","normalized"])
                    # dtype = {"joint_id": int})
                    # dtype=[int, float, float, int, float])
        # res = res.astype({"joint_id": int"}) #Don't know why this does not work ..
        pandas.set_option("display.max_rows", None, "display.max_columns", None)

        print(res_array)

        import matplotlib.pyplot as plt
        plt.figure(figsize=(15, 15))
        plt.suptitle(title)
        plt.boxplot(per_joint_error)
        plt.grid(True)
        plt.ylim(0, 30)
        plt.xlabel("Joint index")
        plt.ylabel("Joint regression error (mm)")
        # plt.xticks(range(1, len(per_joint_error)+1), range(len(per_joint_error))) #xticks starting in 0
        plt.xticks(range(1,25), skel_joints_name, rotation=90)
        # figpath = os.path.join(dd.get_evaluation_folder(dxa_set, align_method), f"{landmarks_set}_prediction_errors_{nsamples}.png")
        figpath = os.path.join(out_path, f"{name}_prediction_errors_{nsamples}.png")
        plt.savefig(figpath)
        print(f"Joints prediction error figure saved in {figpath}")
        # if display:
        #     plt.show()


def solve(d):
    import sys
    A = d['A']
    b = d['b']
    index = d['index']
    maxindex = d['index']
    import numpy as np

    if False:
        from sklearn.linear_model import LassoLarsCV
        pred = LassoLarsCV(fit_intercept=False, max_iter=10000, cv=10)
        pred.fit(A, b)
        result = pred.coef_ / np.sum(pred.coef_)
    elif False:
        result = np.linalg.lstsq(A, b)[0]
        result = result / np.sum(result)
    else:
        from scipy.optimize import nnls
        result = nnls(A, b)[0]

        if True:
            es = []
            # import ipdb; ipdb.set_trace()
            for k in range(A.shape[0]):
                e = np.dot(result, A[k,:]) - b[k]
                es.append(e)
            es = np.array(es)
            es = np.linalg.norm(es[:-1].reshape(-1,3), axis=1)    
            print('max ', np.max(es))
            print('mean ', np.mean(es))
            print(es)
            # import ipdb; ipdb.set_trace()

        # result = result / np.sum(result)
    # plt.scatter3d(data[:,0], data[:,1])

    sys.stderr.write('%d/%d\n' % (index, maxindex))
    return result



def compute_joint_regressor(skin_verts_list, skel_ldm_list, display_per_landmark=False):
    import chumpy as ch
    from chumpy.ch import MatVecMult

    # if False:
    #     print('compute_joint_regressor: generating samples...')
    #     tm = time.time()
    #     results = parallel_map(generate_samples, ds)
    #     print('compute_joint_regressor: generating samples...done in %.2f minutes' % ((time.time() - tm) / 60.,))
    #     vs = []
    #     ls = []
    #     for result in results:
    #         vs.append(result['vs'])
    #         ls.append(result['ls'])
    #     vs = np.hstack(vs).T
    #     ls = np.hstack(ls).T


    # if  False:
    #     result = generate_test_samples(star_model)
    # else:
    #     # Skin meshes are the star  model,
    #     # with the betas and pose  but  WITHOUT corrective blendshapes
    #     # for that  you need to create verts_decorated without pose dependent defs
    #     # result = generate_samples(skin_datas, bone_datas, star_model, landmarks_set)

    # vs = result['vs']
    # ls = result['ls']


    vs = np.hstack(skin_verts_list).T
    ls = np.hstack(skel_ldm_list).T

    # import ipdb; ipdb.set_trace()
    nsamples = vs.shape[0]
    nlandmarks = ls.shape[1]
    nb_vertices = vs.shape[1]

    print(f"Nb landmarks: {nlandmarks}; Nb vertices: {nb_vertices};  cNb samples: {nsamples}")

    # import ipdb; ipdb.set_trace()
    vs = np.vstack([vs, np.ones((1, vs.shape[1]))]).copy()
    ls = np.vstack([ls, np.ones((1, ls.shape[1]))]).copy()

    # Don't use weights now, could find some mask to enforce sparcity

    if False:
        all_weights = np.dstack([m.weights.r for m in models])
        median_weights = np.mean(all_weights, axis=2)
        mask = median_weights > .005
        # mask = np.abs(median_weights - .5) > .25
        # mask = median_weights > .25

    else:
        mv = MeshViewer()
        
        # mask = np.ones((nb_vertices, nlandmarks)).astype(bool) #todo add mask
        
        mask = np.zeros((nb_vertices, nlandmarks)).astype(bool)
        skel_model = SKEL('male')
        skinning_weights = skel_model.weights
        
        mask = skinning_weights > 0.1
        mask = mask.cpu().numpy()
       
        # mask = np.zeros((nb_vertices, nlandmarks))
        # mask = load_pkl(os.path.join(dd.get_constants_folder(), 'ldm_mask.pkl'))
        # mask = mask.T.astype(bool)
        # print(f"Mask size: {mask.shape}")
        for ldm_i in range(nlandmarks):
            # if landmarks_set == "gloss_ldm_v0":
            #     from joint_regressor.gloss2starjoints import glossldm2starbodyparts as lookup_parts
            # elif landmarks_set == "gloss_ldm":
            #     ldm_2_star_joint = load_pkl(os.path.join(dd.get_constants_folder(), 'ldm_2_star_joint.pkl'))
            #     lookup_parts = ldm_2_star_joint
            # else:
            #     from joint_regressor.gloss2starjoints import gloss_joints2starbodyparts as lookup_parts
            # #list of the star joints this landmark is related to
            # joints_list = lookup_parts[ldm_i]
            

            # a gloss landmark can corresponf to 2 star body parts
            # if isinstance(joints_list, list):
            #     for j_i in joints_list:
            #         mask[:, ldm_i] += star_model.weights[:, j_i]
            #     mask[:, ldm_i] /= mask[:, ldm_i].max()
            # else:
            #     mask[:, ldm_i] = star_model.weights[:,joints_list]

            # mask = mask > .01
            # print(f"Mask size: {mask.shape}")

            if display_per_landmark:
                mv.set_titlebar(f'Landmark {ldm_i}')

                # import ipdb; ipdb.set_trace()
                st_mesh = Mesh(vs[0:3, :].T, f=[])
                st_mesh.set_vertex_colors_from_weights(mask[:, ldm_i].astype(float))

                l_pos = ls[0:3, ldm_i].T
                spheres = spheres_from_joints(np.array([l_pos]))

                # mv = Mesh(vs[0], star.f).show(meshes=[])
                m = fuse_meshes([st_mesh])
                m.write_ply(f'/tmp/m_{ldm_i}.ply')
                mv.set_dynamic_meshes([st_mesh] + spheres)
                mv.get_mouseclick()



    # import ipdb; ipdb.set_trace()
    ds = []
    for i in range(ls.shape[1]):
        ds.append({
        'A': vs[:, mask[:, i]],
        'b': ls[:, i],
        'index': i,
        'maxindex': ls.shape[1]
        })

    results = []
    for i in range(ls.shape[1]):
        res_i = solve(ds[i])
        
        if False:
            # use linear regressor hack

            #linear regressor with rearned sparse verts
            # vs_i = vs[:, mask[:, i]][:,res_i>0]
            X = vs[:, mask[:, i]][:,res_i>0] #Nx3xK, N bs subjects, K nb of sparce vertices 
            y = ls[:, i]
            
            from sklearn.linear_model import LinearRegression
            reg = LinearRegression().fit(X, y).coef_
            # import ipdb; ipdb.set_trace()
            
            res_i[res_i>0] = reg
         
        # vs = A.reshape(-1,3)
        # vs[]
        results.append(res_i)
    # result = np.zeros(star_model.weights.T.shape) # not sure why those dimension were given
    result = np.zeros((nlandmarks, nb_vertices))

    for i in range(len(results)):
        result[i, mask[:, i]] = results[i]

    #import scipy.sparse as sp
    #result = sp.csc_matrix(result)

    J_regressor = result

    print(f"Regressor Shape {J_regressor.shape}")
    print(f"vs Shape {vs.shape}")
    print(f"ls Shape {ls.shape}")

    if  False:
        #Test results are coherent
        per_joint_error = []
        for joint_id in  range(njoints):
            print(f"Testing joint {joint_id}")
            errors  = []
            for i in range(nsamples):
                eval = MatVecMult(J_regressor[joint_id], vs[i, :]) - ls[i, joint_id]  # ls[:,i]
                errors.append(eval[0].r[0])

            print(f"\tSample errors to joint: mean {np.mean(np.abs(errors)):.4f}; max {np.max(np.abs(errors)):.4f}")
            print(f"\tSparcity {np.sum(J_regressor[joint_id] > 0)}")#sh, dst_skel
            print(f"\tNormalized {np.sum(J_regressor[joint_id])}")
            per_joint_error.append(np.abs(errors))

        import matplotlib.pyplot as plt
        plt.figure(figsize=(15,15))
        plt.suptitle("Joint prediction error on training data (m)")
        plt.boxplot(per_joint_error)
        plt.grid(True)
        plt.ylim(0, 0.14)
        plt.xticks(range(1, len(per_joint_error)+1), range(len(per_joint_error))) #xticks starting in 0
        figpath = os.path.join(dd.get_evaluation_folder(dxa_set, align_method), f"{landmarks_set}_prediction_errors.png")
        plt.savefig(figpath)
        print(f"Landmarks prediction error figure saved in {figpath}")
        plt.show()

    if False:
        for ldm_i in range(nlandmarks):
            from star_model.star import STAR
            mv.set_titlebar(f'joint {ldm_i}')

            st_mesh = Mesh(vs[0:3, :].T, f=[])
            st_mesh.set_vertex_colors_from_weights(J_regressor[ldm_i])

            # l_pos = joints_from_bones([Mesh(st.r, st.f)])
            l_pos = ls[0:3, ldm_i].T
            spheres = spheres_from_joints(np.array([l_pos]))

            # mv = Mesh(vs[0], star.f).show(meshes=[])
            mv.set_dynamic_meshes([st_mesh] + spheres)
            mv.get_mouseclick()


    return J_regressor


def test_pose_dirs(star_model, star_model_noposedirs):

    # Modify pose, check difference
    star_model.pose[5] = 1.4
    star_model_noposedirs.pose[5] = 1.4

    dist = np.linalg.norm(star_model.r - star_model_noposedirs.r, axis=1)

    m=Mesh(star_model_noposedirs.r, star_model_noposedirs.f)
    m.set_vertex_colors_from_weights(dist)

    m.show()
    import ipdb
    ipdb.set_trace()

    import sys
    sys.exit()
    

def run_compute_joint_regressor(input_folder, name, force_recompute=False, display=False, use_all=True):
    # Two different regressors for each gender
    for gender in ["female", "male"]:
        # load dxa meshes in lists
        name_base = name
        if name == 'skel':
            name = '2s' # Best method for now
            input_folder = input_folder.replace('skel', '2s')
        train_skin, train_joints = load_joints_dataset(input_folder, name, "train", gender=gender)
        test_skin, test_joints = load_joints_dataset(input_folder, name, "test", gender=gender)
        
        assert len(train_skin) > 0, "List of train skin is empty"
        assert len(test_joints) > 0, "List of test skin is empty"
        
        nb_train_samples = len(train_skin)

        output_folder = os.path.join(input_folder, '..', 'regressors')
        os.makedirs(output_folder, exist_ok=True)
        regressor_path = os.path.join(output_folder, f'{name}_{gender}_lin_regressor.pkl')
        # regressor_path = dd.get_ldm_regressor_path(dxa_set, landmarks_set, nb_train_samples_str, align_method)
        if os.path.exists(regressor_path) and not force_recompute:
            print("Regressor already computed, will be evaluated.")
            J_regressor = load_pkl(regressor_path)

        else:
            # import ipdb; ipdb.set_trace()
            name = name_base
            if name == 'skel':
                import ipdb; ipdb.set_trace()
                J_regressor = skel_model.J_regressor_OSIM
            else:
                J_regressor = compute_joint_regressor(train_skin,
                                                train_joints)

            save_pkl(J_regressor, regressor_path)

        if use_all:
            title = f'Prediction of the joints, Trained on {nb_train_samples}, Train set'
            outpath =  os.path.join(input_folder, '..', 'results')
            os.makedirs(outpath, exist_ok=True)
            eval_regressor(name, outpath, test_skin, test_joints, J_regressor, title, display)
        else:
            title = f'Prediction of {landmarks_set}, Trained on {nb_train_samples}, Train set'
            eval_regressor(skin_verts_list[:nb_train_samples], skel_ldm_list[:nb_train_samples], star_model, J_regressor, landmarks_set, title, display)

            print("\nTesting on left out data:")
            title = f'Prediction of {landmarks_set}, Trained on {nb_train_samples}, Test set'
            eval_regressor(skin_verts_list[nb_train_samples:], skel_ldm_list[nb_train_samples:], star_model, J_regressor, landmarks_set, title, display)

        if display:
    
            mvs = MeshViewers(shape=(1, 3))
            
            # default model
            
            # star_model = STAR("male")
            skel_model = SKEL("male")
            
            def pred_comparison_meshes(beta1):
                betas = torch.zeros(1,10)
                poses = torch.zeros(1,46)
                trans = torch.zeros(1,3)
                
                betas[0,1] = beta1
                
                skel_output = skel_model.forward(betas=betas, poses=poses, trans=trans)
                verts = skel_output.skin_verts.detach().numpy()
                skel_J = skel_output.joints_tpose.detach().numpy()[0]
                
                spheres = spheres_from_joints(J_regressor.dot(verts), colors=[[0,1,0]]*24)
                spheres_skel = spheres_from_joints(skel_J, colors=[[1,0,0]]*24)
                
                return [Mesh(v=verts, f=[])] + spheres + spheres_skel
        
            
            mvs[0][0].dynamic_meshes = pred_comparison_meshes(beta1=0)
            mvs[0][1].dynamic_meshes = pred_comparison_meshes(beta1=2)
            mvs[0][2].dynamic_meshes = pred_comparison_meshes(beta1=-2)
        
            # # change in betas
            # betas[0,1]=4
            # skel_output = skel_model.forward(betas=betas, poses=poses, trans=trans)
            # verts = skel_output.skin_verts.detach().numpy()
            # skel_J = skel_output.joints_tpose.detach().numpy()[0]
            
            # spheres = spheres_from_joints(J_regressor.dot(verts), colors=[[0,1,0]]*24)
            # spheres_skel = spheres_from_joints(skel_J, colors=[[1,0,0]]*24)
            
            # mvs[0][1].static_meshes = [Mesh(v=verts, f=[])]
            # mvs[0][1].dynamic_meshes = spheres + spheres_skel


            # # change in betas
            # betas[0,1]=-4
            # skel_output = skel_model.forward(betas=betas, poses=poses, trans=trans)
            # verts = skel_output.skin_verts.detach().numpy()
            # skel_J = skel_output.joints_tpose.detach().numpy()[0]
            
            # spheres = spheres_from_joints(J_regressor.dot(verts), colors=[[0,1,0]]*24)
            # spheres_skel = spheres_from_joints(skel_J, colors=[[1,0,0]]*24)
            
            # mvs[0][2].static_meshes = [Mesh(v=verts, f=[])]
            # mvs[0][2].dynamic_meshes = spheres + spheres_skel



if __name__ == '__main__':
    '''
        This script computes the mapping between the skin
        and the skeleton gloss locations


    '''

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_folder", type=str, help='Folder containing the joints data', default='/home/mkeller2/data2/Code/mri-bones/joint_reg/data/v2/archive')
    parser.add_argument("-n", "--data_name", type=str, help='Folder containing the joints data',
                        default='dj', choices=['skel', 'dj', 'dj_q_beta', 'dj_q_beta_h', '2s', 'skin'])
    
    parser.add_argument("-F", dest="force_recompute", action='store_true', help="If set, recompute the regressor")

    parser.add_argument("-t", "--test_mode", action='store_true', help='Train on 80\% of the data and test on the rest')
    parser.add_argument("-D", "--display", action='store_true')

    args = parser.parse_args()
    
    #input_folder = os.path.join('/home/mkeller2/data2/Code/mri-bones/joint_reg/data/v2/data_' + args.data_name)


    run_compute_joint_regressor(args.input_folder,
                                name = args.data_name,
                                force_recompute=args.force_recompute, 
                                display=args.display, 
                                use_all=not args.test_mode)


