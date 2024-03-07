# from utils.mesh import fuse_meshes, location_to_spheres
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

def save_pkl(obj, path, verbose=True, dryrun=False):
    if dryrun:
        print(f"Pickle would be saved to {path}. Dryrun mode, not doing it.")
        return
    import pickle as pkl
    pkl.dump(obj, open(path, 'wb'))
    if verbose:
        print(f"Pickle saved at {path}")

def load_pkl(path, verbose=True):
    import pickle as pkl
    if verbose:
        print(f"Loading pickle from {path}")
    data = pkl.load(open(path, 'rb'))
    return data


def eval_regressor(skin_verts_list, skel_ldm_list, J_regressor, title, display=False):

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
            per_joint_error.append(np.abs(errors))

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
        plt.ylim(0, 0.06)
        plt.xticks(range(1, len(per_joint_error)+1), range(len(per_joint_error))) #xticks starting in 0
        # figpath = os.path.join(dd.get_evaluation_folder(dxa_set, align_method), f"{landmarks_set}_prediction_errors_{nsamples}.png")
        # plt.savefig(figpath)
        # print(f"Landmarks prediction error figure saved in {figpath}")
        if display:
            plt.show()



def get_landmarks_position(skeleton_mesh, landmarks_set):
    ''' Return skel ldm positions'''
    assert landmarks_set in ["gloss_ldm", "gloss_joints", "gloss_ldm_tpose", "gloss_ldm_tpose2"]
    if landmarks_set == "gloss_ldm_v0":
        # The skel mesh is in Gloss topology. The landmarks indices are in Skel topology
        # Load Skel landmarks indices
        ldm_skel_indices_file = cg.gloss_data_path + 'model_3D_landmarks.pkl'
        ldm_skel_indices = pkl.load(open(ldm_skel_indices_file, "rb"))['vids']

        # skel 2 gloss lookup of size skel_vertices
        #vert skel indices to gloss indices
        skel2gloss_lookup_file = cg.gloss_data_path + 'gloss_to_skel_indices.pkl'
        skel2gloss_lookup = pkl.load(open(skel2gloss_lookup_file, 'rb'))
        ldm_gloss_indices = skel2gloss_lookup[ldm_skel_indices]
        #convert to gloss topology
        #todo

    if landmarks_set in ["gloss_ldm", "gloss_ldm_tpose", "gloss_ldm_tpose2"]:
        #Those final ldm are directly in gloss topology
        ldm_gloss_indices = load_pkl(os.path.join(dd.get_constants_folder(), 'gloss_final_ldm.pkl'))
        skel_ldm = skeleton_mesh.v[ldm_gloss_indices]

    elif landmarks_set == "gloss_joints":
        # Load lookup for gloss joints
        from smpl.serialization import load_model
        gloss_shape_model = load_model('/ps/project/rib_cage_breathing/Code/skeleton/bones_smpl/bones_smpl.pkl')
        from unpose.unpose_skin_skel import convert_gloss2skel
        skel_ldm = gloss_shape_model.J_regressor.dot(convert_gloss2skel(skeleton_mesh.v))
    

    return skel_ldm


def get_landmarks(dxa_set, dxa_id, align_method, landmarks_set, save_res=True):
    '''Return skin_verts, skel_ldm'''
    assert landmarks_set in ["gloss_ldm", "gloss_ldm_tpose", "gloss_ldm_tpose2"]
    if landmarks_set == "gloss_ldm":
        # load gloss skeleton mesh
        skel_file = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='skel') \
                        + '.ply'
        # load star datas
        skin_file = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='skin') + '.ply'
    
    elif landmarks_set == "gloss_ldm_tpose":
        # load gloss skeleton tpose mesh
        # import ipdb; ipdb.set_trace()
        skel_file = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='skel') \
                        + '_tpose.ply'
        # load star datas
        skin_file = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='skin') + '_tpose.ply'

    elif landmarks_set == "gloss_ldm_tpose2":
        # load gloss skeleton tpose mesh
        skel_file = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='skel') \
                        + '_tpose_ldm.ply'
        # load star datas
        skin_file = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='skin') + '_tpose.ply'


    skin_verts = None
    skel_ldm = None

    if os.path.exists(skel_file) and os.path.exists(skin_file):
        skeleton_mesh = Mesh(filename=skel_file)
        skin_mesh = Mesh(filename=skin_file)

        # print(skin_data)
        skin_verts = skin_mesh.v
        skel_ldm = get_landmarks_position(skeleton_mesh, landmarks_set)

        res = {
            'skin_verts': skin_verts,
            'skel_ldm': skel_ldm
        }
        ldm_path = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='') + f'ldm_location_{landmarks_set}.pkl'
        # print(ldm_path)
        if save_res:
            save_pkl(res, ldm_path)

        if False:
            location_to_spheres
            jm = location_to_spheres(np.array(skel_ldm))
            st_mesh = Mesh(skin_verts, f=[])
            gl_mesh = skeleton_mesh
            m = fuse_meshes([st_mesh, gl_mesh]+jm)
            m = fuse_meshes([st_mesh])
            m.write_ply(dd.get_tmp_path('m.ply'))
            
            mv = MeshViewer()
            mv.set_dynamic_meshes([st_mesh, gl_mesh]+jm)
            mv.get_mouseclick()
            mv.close()
    else:
        assert False, f'Could not load skin and skeleton filed {skin_file}, {skel_file}'

    return skin_verts, skel_ldm

def regress_landmarks(dxa_set, dxa_index, align_method, reg_dxa_set, reg_align_method, landmarks_set='gloss_ldm', 
                    nb_train_samples_str='all', force_recompute=True):

    regression_path = dd.get_dxa_alignment_filename(dxa_set, dxa_index, align_method, input_mask='') \
                    + f'regressed_{landmarks_set}_REG_{reg_dxa_set}_{reg_align_method}.pkl'
    if not os.path.exists(regression_path) or not force_recompute:
        regressor_path = dd.get_ldm_regressor_path(dxa_set, landmarks_set, nb_train_samples_str, align_method)   
        J_regressor = load_pkl(regressor_path)

        skin_verts, skel_ldm = get_landmarks(dxa_set, dxa_index, align_method, landmarks_set)  
        assert skin_verts is not None, 'Loading of GT landmarks failed.'
        
        # import ipdb; ipdb.set_trace()
        reg_ldms = np.dot(J_regressor, skin_verts)
        error = reg_ldms - skel_ldm

        res = {
        'reg_ldms' : reg_ldms ,
        'error' : error  
        }

        save_pkl(res, regression_path)

    else:
        res = load_pkl(regression_path)
        reg_ldms = res['reg_ldms'] ,
        error = res['error'] 
        
    return reg_ldms, error


def load_skin_skel_ldm(dxa_set, align_method, landmarks_set, force_recompute=False):
    """

    :param dxa_set:
    :param star_model:
    :return skin_datas, skel_datas
    """
    dl = DxaLoader('dxa', dd.get_dxa_patientlist_path(dxa_set), dxa_set)

    skin_verts_list = []
    skel_ldm_list = []

    print('Loading meshes verts and skeleton landmarks location...')
    for dxa_id in tqdm(dl.get_idx_list()):

        ldm_path = dd.get_dxa_alignment_filename(dxa_set, dxa_id, align_method, input_mask='') + f'ldm_location_{landmarks_set}.pkl'
        if os.path.exists(ldm_path) and not force_recompute:
            ldm_data = load_pkl(ldm_path, verbose=False)
            # print(ldm_data)
            skin_vert =  ldm_data['skin_verts']
            skel_ldm =  ldm_data['skel_ldm']
        else:
            skin_vert, skel_ldm = get_landmarks(dxa_set, dxa_id, align_method, landmarks_set)
        
        skin_verts_list.append(skin_vert)
        skel_ldm_list.append(skel_ldm)

    print('Loading done.')

    return skin_verts_list, skel_ldm_list




def lines_for_joints(J_regressor, template_v):
    J = J_regressor.dot(np.asarray(template_v))
    vv = np.vstack((np.asarray(template_v), np.asarray(J)))
    ee = []
    ec = []
    for i in range(J_regressor.shape[0]):
        e = np.nonzero(np.array(J_regressor[i] != 0).ravel())[0]
        e = np.vstack((e, e * 0 + template_v.shape[0] + i))
        e = e.T
        ee.append(e)
        print(i)
        ec.append(np.asarray(J_regressor[i][0, e[:, 0]]).ravel())
    ee = np.vstack(ee)
    ec = np.concatenate(ec).reshape((-1, 1))
    ec = ec / np.max(ec.ravel())
    ec = np.hstack((ec, 2. * (-np.abs(ec - .5) + .5), 1. - ec)) ** 0.

    return Lines(v=vv, e=ee, ec=ec)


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

#
# def joints_from_bones(skel_data, ldm_gloss_indices):
#
#     from unpose.unpose_gloss import load_gloss
#     gv = load_gloss(skel_data)
#     gloss_shape_model.pose[:] = gv.get_r_rel().ravel().r
#     points3D = gloss_shape_model.J_regressor.dot(gloss_shape_model.r)
#
#     if False:
#         from skel_model.skel import spheres_from_joints
#         jm = spheres_from_joints(np.array(points3D))
#         gv_mesh = Mesh(gv.r, gv.f)
#         mv = MeshViewer()
#         mv.set_dynamic_meshes([gv_mesh] + jm)
#         mv.get_mouseclick()
#
#     return points3D



def generate_test_samples(star_model):
    vs = []
    js = []

    for i in range(10):
        star_model.betas[i] = 2
        vs.append(star_model.r.copy())
        js.append(star_model.J.r.copy())

        star_model.betas[i] = 0

    #print(f"Len vs: {len(vs)}")

    vs = np.hstack(vs).T
    js = np.hstack(js).T

    return {'vs': vs, 'js': js}


def generate_samples(skin_datas, skel_datas, star_model, landmarks_set):
    assert landmarks_set in ["gloss_ldm", "gloss_joints"]
    if landmarks_set == "gloss_ldm_v0":
        # The skel mesh is in Gloss topology. The landmarks indices are in Skel topology
        # Load Skel landmarks indices
        ldm_skel_indices_file = cg.gloss_data_path + 'model_3D_landmarks.pkl'
        ldm_skel_indices = pkl.load(open(ldm_skel_indices_file, "rb"))['vids']

        # skel 2 gloss lookup of size skel_vertices
        #vert skel indices to gloss indices
        skel2gloss_lookup_file = cg.gloss_data_path + 'gloss_to_skel_indices.pkl'
        skel2gloss_lookup = pkl.load(open(skel2gloss_lookup_file, 'rb'))
        ldm_gloss_indices = skel2gloss_lookup[ldm_skel_indices]
        #convert to gloss topology

    if landmarks_set == "gloss_ldm":
        #Those final ldm are directly in gloss topology
        ldm_gloss_indices = load_pkl(os.path.join(dd.get_constants_folder(), 'gloss_final_ldm.pkl'))

    elif landmarks_set == "gloss_joints":
        # Load lookup for gloss joints
        from smpl.serialization import load_model
        gloss_shape_model = load_model('/ps/project/rib_cage_breathing/Code/skeleton/bones_smpl/bones_smpl.pkl')

    vs = []
    js = []
    print('Getting vertices and skeleton joints ...')
    for i in tqdm(range(len(skin_datas))):
        # skin vertices
        star_model.betas[:] = skin_datas[i]["betas"]
        star_model.pose[:] = skin_datas[i]["pose"]
        star_model.trans[:] = skin_datas[i]["trans"]
        skin_v = star_model.r
        vs.append(skin_v)


        #gloss landmarks location
        if landmarks_set == "gloss_ldm":
            points3D = skel_datas[i].v[ldm_gloss_indices]
        else:
            from unpose.unpose_skin_skel import convert_gloss2skel
            points3D = gloss_shape_model.J_regressor.dot(convert_gloss2skel(skel_datas[i].v))
            # points3D = gloss_shape_model.J_regressor.dot(skel_datas[i].v)


            # from unpose.unpose_gloss import load_gloss
            # gv = load_gloss(skel_datas_dict[i])


            # gloss_shape_model.pose[:] = gv.get_r_rel().ravel().r
            # points3D = gloss_shape_model.J_regressor.dot(gloss_shape_model.r)
            # pass
            # gv.to_template_topology()

        js.append(points3D)
        # js.append(star_model.J.r)
        # print(star_model.J.r.shape)
        # print(points3D.shape)

        if False:
            from skel_model.skel import spheres_from_joints
            jm = spheres_from_joints(np.array(points3D))
            st_mesh = Mesh(skin_v, f=[])
            gl_mesh = Mesh(skel_datas[i].v, skel_datas[i].f)
            mv = MeshViewer()
            mv.set_dynamic_meshes([st_mesh, gl_mesh]+jm)
            mv.get_mouseclick()
            mv.close()
    print('Done.')


    # for i in range(len(skin_meshes)):
    #     vs.append(skin_meshes[i].v.copy())
    #     js.append(joints[i].copy())
    vs = np.hstack(vs).T
    js = np.hstack(js).T

    return {'vs': vs, 'js': js}


def compute_joint_regressor(skin_verts_list, skel_ldm_list):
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
        mask = np.ones((nb_vertices, nlandmarks)).astype(bool) #todo add mask
       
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

            if False:
                from star_model.star import STAR
                from skel_model.skel import spheres_from_joints
                mv.set_titlebar(f'Landmark {ldm_i}')

                # import ipdb; ipdb.set_trace()
                st_mesh = Mesh(vs[0:3, :].T, f=[])
                st_mesh.set_vertex_colors_from_weights(mask[:, ldm_i])

                # l_pos = joints_from_bones([Mesh(st.r, st.f)])
                l_pos = ls[0:3, ldm_i].T
                spheres = spheres_from_joints(np.array([l_pos]))

                # mv = Mesh(vs[0], star.f).show(meshes=[])
                m = fuse_meshes([st_mesh])
                m.write_ply(dd.get_tmp_path(f'm_{ldm_i}.ply'))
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
            from skel_model.skel import spheres_from_joints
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
    
def load_joints_dataset(input_folder):
    
    train_skin = []
    train_joints = []
    
    val_skin = []
    val_joints = []
    
    test_skin = []
    test_joints = []
    
    # joint_reg/data/splits/test.txt
    # Read the .txt and put the subjects in a list
    
    with open(os.path.join(input_folder, '..', 'splits', 'test.txt')) as f:
        test_subjects = f.readlines()
    test_subjects = [x.strip() for x in test_subjects]

    with open(os.path.join(input_folder, '..', 'splits', 'train.txt')) as f:
        train_subjects = f.readlines()
    train_subjects = [x.strip() for x in train_subjects]
    
    with open(os.path.join(input_folder, '..', 'splits', 'val.txt')) as f:
        val_subjects = f.readlines()
    val_subjects = [x.strip() for x in val_subjects]
    
    # Load the .pkl files and put them in the corresponding list
    for i, filename in enumerate(os.listdir(input_folder)):
        if filename.endswith(".npz"):
            data = np.load(os.path.join(input_folder, filename), allow_pickle=True)
            data = {key: data[key] for key in data}
            assert 'v_shaped' in data, f"File {filename} does not contain v_shaped key"
            assert 'joints' in data, f"File {filename} does not contain joints key"
            subj_name = filename[:-4]
            skin = data['v_shaped'][0]
            joints = data['joints'][0]
            if subj_name in test_subjects:
                test_skin.append(skin)
                test_joints.append(joints)
            elif subj_name in train_subjects:
                train_skin.append(skin)
                train_joints.append(joints)
            elif subj_name in val_subjects:
                val_skin.append(skin)
                val_joints.append(joints)
            else :
                pass 
                print(f"Ignoring subject {subj_name} because it does not appear in any split, it is probably blacklisted.")
                # raise ValueError(f"Sujet {i}: {subj_name} does not appear in any split")
        else:
                print(f"Unknown data type for file {filename}")
    
    return train_skin, train_joints, val_skin, val_joints, test_skin, test_joints


def run_compute_joint_regressor(input_folder, force_recompute=False, display=False, use_all=True):

    # load dxa meshes in lists
    
    train_skin, train_joints, val_skin, val_joints, test_skin, test_joints = load_joints_dataset(input_folder)

    nb_train_samples = len(train_skin)
    # star_model = STAR(gender='male', num_betas=10)
    # skel_model = STAR(gender='male', num_betas=10, use_pose_dirs=True)

    output_folder = os.path.join(input_folder, '..', 'regressors')
    os.makedirs(output_folder, exist_ok=True)
    regressor_path = os.path.join(output_folder, 'lin_regressor_v0.pkl')
    # regressor_path = dd.get_ldm_regressor_path(dxa_set, landmarks_set, nb_train_samples_str, align_method)
    if os.path.exists(regressor_path) and not force_recompute:
        print("Regressor already computed, will be evaluated.")
        J_regressor = load_pkl(regressor_path)

    else:
        import ipdb; ipdb.set_trace()
        J_regressor = compute_joint_regressor(train_skin,
                                            train_joints)

        save_pkl(J_regressor, regressor_path)

    if use_all:
        title = f'Prediction of the joints, Trained on {nb_train_samples}, Train set'
        eval_regressor(test_skin, test_joints, J_regressor, title, display)
    else:
        title = f'Prediction of {landmarks_set}, Trained on {nb_train_samples}, Train set'
        eval_regressor(skin_verts_list[:nb_train_samples], skel_ldm_list[:nb_train_samples], star_model, J_regressor, landmarks_set, title, display)

        print("\nTesting on left out data:")
        title = f'Prediction of {landmarks_set}, Trained on {nb_train_samples}, Test set'
        eval_regressor(skin_verts_list[nb_train_samples:], skel_ldm_list[nb_train_samples:], star_model, J_regressor, landmarks_set, title, display)


    # from psbody.mesh.mesh import Mesh
    # from psbody.mesh.meshviewer import MeshViewers, MeshViewer
    #
    # mvs = MeshViewers(shape=(1, 2))
    #
    # # default model
    #
    # # star_model = STAR("male")
    # from skel_model.skel import spheres_from_joints
    #
    # star_model.betas[:] = 0
    # star_model.pose[:] = 0
    # spheres = spheres_from_joints(J_regressor.dot(star_model.r))
    #
    # mvs[0][0].static_meshes = [Mesh(v=star_model.r, f=[])]
    # mvs[0][0].dynamic_meshes = spheres
    # #mvs[0][0].static_lines = [lines_for_joints(J_regressor, star_model.r)]
    #
    # # change in betas
    # star_model.betas[1] = 4
    # spheres = spheres_from_joints(J_regressor.dot(star_model.r))
    #
    # mvs[0][1].static_meshes = [Mesh(v=star_model.r, f=[])]
    # mvs[0][1].dynamic_meshes = spheres



if __name__ == '__main__':
    '''
        This script computes the mapping between the skin
        and the skeleton gloss locations


    '''

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_folder", type=str, help='Folder containing the joints data', default='/home/mkeller2/data2/Code/mri-bones/joint_reg/data/archive')
    
    parser.add_argument("-F", dest="force_recompute", action='store_true', help="If set, recompute the regressor")

    parser.add_argument("-t", "--test_mode", action='store_true', help='Train on 80\% of the data and test on the rest')
    parser.add_argument("-D", "--display", action='store_true')

    args = parser.parse_args()


    run_compute_joint_regressor(args.input_folder, 
                                force_recompute=args.force_recompute, 
                                display=args.display, 
                                use_all=not args.test_mode)


