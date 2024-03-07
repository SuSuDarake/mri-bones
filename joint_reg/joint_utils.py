from psbody.mesh.sphere import Sphere
from psbody.mesh.mesh import Mesh
from numpy import asarray
import numpy as np
import pickle as pkl

def save_pkl(obj, path, verbose=True, dryrun=False):
    if dryrun:
        print(f"Pickle would be saved to {path}. Dryrun mode, not doing it.")
        return  
    pkl.dump(obj, open(path, 'wb'))
    if verbose:
        print(f"Pickle saved at {path}")


def load_pkl(path, verbose=True):
    import pickle as pkl
    if verbose:
        print(f"Loading pickle from {path}")
    data = pkl.load(open(path, 'rb'))
    return data


def spheres_from_joints(joints, colors=None, radius=0.02):
    # from verse_colors import vertebrae_colormap
    spheres = []
    for i in range(joints.shape[0]):
        if colors is None:
            c = np.array([1,1,0])
        else:
            c = np.array(colors[i])
        sphere = Sphere(asarray(joints[i,:]), radius=radius).to_mesh(color = c)
        # sphere.set_vertex_colors(vertebrae_colormap(24 - i))
        spheres.append(sphere)
    return spheres


def fuse_meshes(mesh_list):
    """Fuse a list of meshes and return one mesh. The meshes can be point clouds or have faces""" 
    # import ipdb; ipdb.set_trace()
    # Filter out the meshes that are point cloud to process them separately
    # as mesh fusion does not work when no faces
    pc = []
    mesh_list_copy = mesh_list.copy()
    for mi, m in enumerate(mesh_list_copy):
        if not hasattr(m, 'f') or len(m.f)==0:
            pc.append(mesh_list.pop(mesh_list.index(m)))

    if mesh_list:
        M =mesh_list[0]
        M = Mesh(M.v, M.f, vc='white')
        if not hasattr(m, 'f'):
            m.set_vertex_colors('white')
    else:
        M = Mesh(v=[], f=[], vc='white')
    
    for m in mesh_list:
        if not hasattr(m, 'vc'):
            m.set_vertex_colors('white')
            print(f'vc : {m.vc}')
        M.concatenate_mesh(m)
        # print(len(M.v))

    for m in pc:
        if len(M.v) == 0:
            M.v = m.v
        else:
            M.v = np.vstack([M.v, m.v])
    return M
