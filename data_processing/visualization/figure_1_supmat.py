import os

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import cv2
from PIL import Image

subject_path = '/media/varora/LaCie/Datasets/machann_v4/processed/segmented/male/NASI_3411_FS/'
subject_path_pc = '/media/veracrypt1/Datasets/mri_bones_dataset/processed/segmented/male/NASI_3411_FS/'
bone_pc_path = os.path.join(subject_path_pc, 'pc', 'BONES_CONTOUR_pc_corrected.ply')
skin_pc_path = os.path.join(subject_path_pc, 'pc', 'BODY_CONTOUR_pc_corrected.ply')
png_path = os.path.join(subject_path, 'png', '00046.png')
colored_mask_path = os.path.join(subject_path, 'colored_mask', '00046.png')

fig, axs = plt.subplots(2, 1, figsize=(2, 2))
#plt.subplots_adjust(top=0.9, bottom=0.1, hspace=.2, wspace=0.2)
axs[0].imshow(np.asarray(Image.open(png_path)), cmap='bone')
axs[1].imshow(np.asarray(Image.open(colored_mask_path)))
# space nicely
axs[0].set_xticks([])
axs[0].set_yticks([])
axs[1].set_xticks([])
axs[1].set_yticks([])
axs[0].axis('off')
axs[1].axis('off')
plt.tight_layout()
# Adjust spacing between subplots
plt.subplots_adjust(left=0.0, right=0.99, top=0.98, bottom=0.02, wspace=0.00, hspace=.05)
# Remove white border
#fig.patch.set_facecolor('none')
#fig.patch.set_alpha(0)
#plt.show(bbox_inches='tight', pad_inches=0)
plt.savefig('/home/varora/PythonProjects/mri-bones/miccai_figs/fig_1_supmat/hit_png_sample.png', bbox_inches='tight')


pc_bone = o3d.io.read_point_cloud(bone_pc_path)
#pc_bone.paint_uniform_color([0.8627450980392157, 0.8117647058823529, 0.7411764705882353])
pc_bone.paint_uniform_color([0.24313725490196078, 0.3764705882352941, 0.24705882352941178])

pc_skin = o3d.io.read_point_cloud(skin_pc_path)
pc_skin.paint_uniform_color([0.24313725490196078, 0.3764705882352941, 0.24705882352941178])

pc_bone.translate((0, 1.0, 0))

vis = o3d.visualization.Visualizer()
vis.create_window()
vis.add_geometry(pc_bone)
vis.add_geometry(pc_skin)
vis.poll_events()
vis.update_renderer()
vis.run()
vis.destroy_window()