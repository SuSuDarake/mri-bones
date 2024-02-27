from psbody.mesh import Mesh, MeshViewers
from glob import glob
from os import path
from tqdm import tqdm
import argparse
from tqdm import tqdm
import json
from core.parse import ParseOriginalMachann
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
from core.process import ProcessMachann


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Overwrites config arguments')
    parser.add_argument('--sid', type=str, default='-1')
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('-c', '--continue_from_last', action='store_true')

    config_file = './config.yaml'
    config = parse_config(config_file)
    args = parser.parse_args()
    directory_handler = DirectoryHandler()

    subject_paths = directory_handler.get_all_segmented_subject_filepaths(config['data_root'])

    sids_to_watch = []
    sids_skip = []
    if args.continue_from_last:
        fpc = './viewed.txt'
        with open(fpc, "r") as f:
            lines = f.readlines()
            for line in lines:
                words = line.split()
                if 'Press' in words:
                    continue
                if len(words) == 0:
                    continue
                subject_id_skip = words[-1].split('/')[-1]
                sids_skip.append(subject_id_skip)

    viewed = []
    for c, subject_path in enumerate(subject_paths):
        try:
            sid = path.basename(subject_path)
            if (args.sid != '-1' and args.sid != sid):
                continue
            if sid in sids_skip:
                continue
            gender = path.basename(path.dirname(subject_path))
            if gender not in ['female', 'male']:
                continue
            print(f"Viewing {c}/{len(subject_paths)} {gender}/{sid}")
            # visualize the two pointclouds side by side
            pc_path = path.join(subject_path, 'pc', 'BODY_CONTOUR_pc_corrected.ply')
            pc_corrected_path = path.join(subject_path, 'pc', 'BODY_CONTOUR_pc_corrected.ply') #
            pc = Mesh(filename=pc_path)
            pc_corrected = Mesh(filename=pc_corrected_path)
            # orient the pointclouds
            pc.v = pc.v[:, [0, 2, 1]]
            pc.v[:, 0] *= 1
            pc.v[:, 1] *= 1
            pc.v[:, 2] *= 1
            pc_corrected.v = pc_corrected.v[:, [1, 2, 0]]
            pc_corrected.v[:, 0] *= 1
            pc_corrected.v[:, 1] *= 1
            pc_corrected.v[:, 2] *= -1
            mvs = MeshViewers(shape=(1, 2))
            mvs[0][0].set_static_meshes([pc])
            #mvs.set_titlebar(title=f"{sid}")
            mvs[0][1].set_static_meshes([pc_corrected])
            # pause until user presses a key
            key = input("Press Q to save sid, W to continue X to quit.")
            print()
            #assert key in ['Q', 'W', 'q', 'w', 'X', 'x']
            if key in ['Q', 'q']:
                sids_to_watch.append(sid)
            elif key in ['W', 'w']:
                mvs[0][0].close()
                continue
            elif key in ['X', 'x']:
                mvs[0][0].close()
                break
            # close the window
            mvs[0][0].close()
        except Exception as e:
            print(f"Error in {subject_path}")
            print("Sids to watch:", sids_to_watch)
            # save sids already viewed
            with open('./viewed.txt', 'w') as f:
                for sid in viewed:
                    f.write(f'{sid}\n')
            # save sids to watch to file
            with open('./blacklist.txt', 'w') as f:
                for sid in sids_to_watch:
                    f.write(f'{sid}\n')
            exit()

    print("Sids to watch:", sids_to_watch)
    # save sids to watch to file
    with open('./blacklist.txt', 'w') as f:
        for sid in sids_to_watch:
            f.write(f'{sid}\n')


