import os
from os.path import join

from glob import glob
from tqdm import tqdm

import numpy as np
import cv2

from core.utils.data import normalize_image_uint8


def is_contour(thresh):
    height, width = thresh.shape
    patch = np.array(thresh[0:50, width//2 - 25:width//2 + 25])
    mean = np.mean(patch)
    return mean < 200


def contours_from_segmented_mri_slice(path, index):
    img = cv2.imread(path)

    # make sure the image has values 0 or 255
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY)

    im_floodfill = thresh.copy()

    h, w = thresh.shape[:2]
    mask = np.zeros((h + 2, w + 2), np.uint8)

    cv2.floodFill(im_floodfill, mask, (0, 0), 255)

    im_floodfill_inv = cv2.bitwise_not(im_floodfill)

    # Combine the two images to get the foreground.
    im_foreground = thresh | im_floodfill_inv

    # Copy the thresholded image.
    forground_contours = im_foreground.copy()

    # forground_contours = forground_contours.astype(np.uint8)
    contours, hierarchy = cv2.findContours(forground_contours.astype(np.uint8), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)

    contours = list(contours)  # contours is a tuple, and a tuple can not be sorted
    contours.sort(key=lambda x: len(x), reverse=True)

    slice_location = None  # f.ImagePositionPatient
    slice_orientation = None  # f.ImageOrientationPatient
    slice_pixel_size = None  # np.array(f.PixelSpacing).astype(np.float)
    # To draw contoursgray
    img_norm = normalize_image_uint8(gray)

    contour_img = cv2.cvtColor(img_norm, cv2.COLOR_GRAY2RGB)  # forground_contours
    cv2.drawContours(contour_img, contours, -1, (0, 0, 255), thickness=2)
    cv2.putText(contour_img, 'No. Contours: {0}'.format(len(contours)),
                (20, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1)
    os.makedirs('./core/helper/debug_contours', exist_ok=True)
    cv2.imwrite(join('./core/helper/debug_contours', 'segmented_%05d.png' % index), contour_img.astype('uint8'))

    is_include = is_contour(thresh)

    colors = {
        0: [100],
        1: [110],
        2: [120, 130],
        3: [120, 150, 130]
    }

    if len(contours) < 4:
        color_list = colors[len(contours)]
    else:
        color_list = colors[0] * len(contours)

    return gray, contours, color_list, slice_location, slice_orientation, None, is_include, slice_pixel_size


def build_mesh_from_dcm(subject_path):
    """
    Generates a mesh from a set of DCM files.
    :param subject_path: path to the subject folder
    :return:
    """
    def segment_all_slices():
            for i, path in tqdm(enumerate(paths)):
                # print('WARNING: remove this 5, this is debug')
                if folder=='ALL':
                    output_mask_file = path.replace('ALL', 'BODY')#join(subject_path, 'BODY', '%05d.png' % i) #path.replace('ALL', 'BODY') #
                    output_contour_file = path.replace('ALL', 'BODY_CONTOUR')  #join(subject_path, 'BODY_CONTOUR', '%05d.png' % i) # #
                else:
                    output_contour_file = path.replace(folder, folder+'_CONTOUR')
                gray, contours, cont_colors, slice_location, slice_orientation, segmented_slice_path, is_include, slice_pixel_size = contours_from_segmented_mri_slice(
                    path, i)

                # Save segmentations as images
                contour_img = np.zeros_like(gray)
                for contour, cont_color in zip(contours, cont_colors):
                    cv2.drawContours(contour_img, [contour], -1, cont_color, thickness=1)

                mask_img = np.zeros_like(gray)
                cv2.drawContours(mask_img, contours, -1, 255, thickness=-1)
                if folder=='ALL':
                    cv2.imwrite(output_mask_file, mask_img.astype('uint8'))
                # This is the final result: an image where each pixel is 255 if the contour is there
                cv2.imwrite(output_contour_file, contour_img.astype('uint8'))
                nb_contour.append(len(contours))
            return nb_contour
    for folder in ['ALL','Femur', 'Humerus', 'Pelvis','Radius-Ulna','Teeth','Tibia-Fibula']:
        input_folder = os.path.join(subject_path, folder)
        # Some folders have the dcm outside, not in a dcm folder, move them
        #if not os.path.exists(input_folder) or len(glob(join(input_folder, '*.png'))) == 0:
        #    os.makedirs(input_folder, exist_ok=True)
        #    os.system(f'mv {input_folder[:-4] + "/*.png"} {input_folder}')

        paths_unsorted = glob(join(input_folder, '*.png'))
        try:
            paths = sorted(paths_unsorted, key=lambda x: int(x.split('/')[-1].split('.')[0]))
        except:
            paths = sorted(paths_unsorted, key=lambda x: x.split('/')[-1].split('.')[0])

        assert len(paths) > 0, "No DCM files found in {0}".format(input_folder)
        if folder=='ALL':
            for path in [join(subject_path, 'BODY'), join(subject_path, 'BODY_CONTOUR')]:
                if not os.path.exists(path):
                    os.makedirs(path)
        else:
            path=join(subject_path,folder+'_CONTOUR')
            if not os.path.exists(path):
                os.makedirs(path)

        nb_contour = []

        

        nb_contour = segment_all_slices()
        nb_cont = np.array(nb_contour)
        a = np.argmin(nb_cont[10:])
        b = np.argmin(np.flipud(nb_cont)[10:])
        nb_cont[a:-b] = 1
    return


if __name__ == '__main__':
    subject_path = '/media/veracrypt1/Data/mri_segmentation/goldeen/mri_paired_final/female/VS114_'
    build_mesh_from_dcm(subject_path=subject_path)
