#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Feb 16 13:02:14 2024

@author: lchallie
"""
import yaml
import os
import numpy as np
import argparse
import json
from glob import glob
from tqdm import tqdm
from core.utils.io import parse_config
from core.utils.data import DirectoryHandler
from pydicom import dcmread
import cv2
from PIL import Image
from core.convert import ConvertMachann
import matplotlib.pyplot as plt


palette = {0: [0.0, 0.0, 0.0],
 1: [0.8823529411764706, 0.6549019607843137, 0.18823529411764706],
 2: [0.1568627450980392, 0.4745098039215686, 0.7529411764705882],
 3: [0.6705882352941176, 0.2235294117647059, 0.06274509803921569],
 4: [0.27058823529, 0.80784313725, 0.63529411764],
 5: [0.27058823529, 0.80784313725, 0.63529411764],
 6: [0.8784313725490196, 0.8901960784313725, 0.8431372549019608],
 7: [0.27058823529, 0.80784313725, 0.63529411764],
 8: [0.78039215686, 0.50196078431, 0.90980392156],
 9: [0.8784313725490196, 0.8901960784313725, 0.8431372549019608],
10: [0.27058823529, 0.80784313725, 0.63529411764]}

all_bones = ['Femur', 'Humerus', 'Pelvis', 'Radius-Ulna', 'Tibia-Fibula']
with open('data/palette.json', 'rb') as f:
    multilabel_dict = json.load(f)


def overlay_masks_on_dcm(dcm_array, multibone_array, merged_multibone_array,path_patient):
    num = len(dcm_array)
    if 'tmp2' not in os.listdir(path_patient):
        os.mkdir(os.path.join(path_patient,'tmp2'))
    for i in range(num):
        if type(merged_multibone_array[i]) == int:
            continue
        sample = Image.fromarray(dcm_array[i])

        segmentation_merged = mask2img_8labels(merged_multibone_array[i])
        segmentation_merged = (segmentation_merged * 255).astype(np.uint8)

        segmentation = mask2img_8labels(multibone_array[i])
        segmentation = (segmentation * 255).astype(np.uint8)

        prediction = Image.fromarray(segmentation)
        prediction.paste(sample, (0, 0), sample)

        prediction_merged = Image.fromarray(segmentation_merged)
        prediction_merged.paste(sample, (0, 0), sample)

        fig, axs = plt.subplots(1, 2)
        axs[0].imshow(np.asarray(prediction))
        axs[0].set_title('Before')

        axs[1].imshow(np.asarray(prediction_merged))
        axs[1].set_title('After')

        plt.savefig(os.path.join(path_patient,f'tmp2/000{i}.png'))
        plt.close(fig)
        #prediction.save(f'tmp2/000{i}.png')
        #prediction.save(os.path.join(path_patient,f'tmp2/000{i}.png'))


def get_bone_all_mask_array(path, dataset='bone'):
    bone_folder_path = os.path.join(path, dataset)
    bone_paths = glob(os.path.join(bone_folder_path, '*'))
    bone_paths.sort()
    bone_masks_array = []
    for p in bone_paths:
        bone_mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        bone_masks_array.append(bone_mask)
    return bone_masks_array


def get_multibone_masks(path):
    all_paths = glob(os.path.join(path, 'png', '*'))
    all_paths.sort()
    multi_labeled_mask_array = []
    for file in all_paths:
        multi_labeled_mask = np.zeros((192, 256))
        for b in all_bones:
            specific_bone_path = os.path.join(path, b, os.path.basename(file))
            specific_bone_mask = cv2.imread(specific_bone_path, cv2.IMREAD_GRAYSCALE)
            multi_labeled_mask[specific_bone_mask == 255] = multilabel_dict[b]['Pixel']
        multi_labeled_mask_array.append(multi_labeled_mask)
    return multi_labeled_mask_array


def mask2img(im_v, im_l):
    rows = im_l.shape[0]
    cols = im_l.shape[1]
    image = np.zeros((rows, cols, 3))  # , dtype=np.uint8)
    for j in range(rows):
        for i in range(cols):
            if im_v[j, i] == 255 and im_l[j, i] == 255:
                image[j, i] = [255, 255, 255]
            elif im_v[j, i] == 0 and im_l[j, i] == 255:
                image[j, i] = [0, 0, 255]
            elif im_v[j, i] == 255 and im_l[j, i] == 0:
                image[j, i] = [0, 255, 0]
    return image


def paste_two_masks(m1, m2):
    rows = m1.shape[0]
    cols = m2.shape[1]
    m1_colored = np.zeros((rows, cols, 3), dtype=np.uint8)  # , dtype=np.uint8)
    m2_colored = np.zeros((rows, cols, 3), dtype=np.uint8)  # , dtype=np.uint8)
    for j in range(rows):
        for i in range(cols):
            if m1[j, i] == 255:
                m1_colored[j, i] = [0, 0, 255]
            if m2[j, i] == 255:
                m2_colored[j, i] = [0, 255, 0]
    m1_colored_pil = Image.fromarray(m1_colored)
    m2_colored_pil = Image.fromarray(m2_colored)
    m1_colored_pil.putalpha(200)
    m2_colored_pil.putalpha(128)
    Image.alpha_composite(m1_colored_pil, m2_colored_pil).show()


def plot_overlaps(binary_all_mask, multilabel_all_mask):
    im = mask2img(binary_all_mask, multilabel_all_mask)
    #image = cv2.cvtColor(np.float32(im), cv2.COLOR_BGR2RGB)
    plt.imshow(im)
    plt.show()


def mask2img_8labels(mask):
    if len(mask.shape) > 2:
        mask = mask[:, :, 0]
    rows = mask.shape[0]
    cols = mask.shape[1]
    image = np.zeros((rows, cols, 3))
    for j in range(rows):
        for i in range(cols):
            image[j, i] = palette[mask[j, i]]
    return image


def plt_before_and_after_merge(labeled_mask, new_labeled_mask, path_patient, idx=0, save=False):
    im_labeled = mask2img_8labels(labeled_mask)
    im_labeled_new = mask2img_8labels(new_labeled_mask)
    fig, axs = plt.subplots(1,2)
    axs[0].imshow(im_labeled)
    axs[0].set_title('Before')

    axs[1].imshow(im_labeled_new)
    axs[1].set_title('After')
    
    if 'tmp' not in os.listdir(path_patient):
        os.mkdir(os.path.join(path_patient,'tmp'))
    if save:
        plt.savefig(os.path.join(path_patient,f'tmp/000{idx}.png'))
        plt.close()
    else:
        plt.show()


def extend_multilabeled_mask(island_mask, island_dilated_mask, labeled_mask, path_patient,idx=0, debug=False):
    # connected components
    nb_blobs, labels, stats, centroids = cv2.connectedComponentsWithStats(island_dilated_mask.astype('uint8'), connectivity=4)
    
    # if no empty, nothing to be done
    if nb_blobs <= 1:
        return labeled_mask, False

    # remove background statistics
    stats = stats[1:]
    nb_blobs -= 1
    sizes = stats[:, -1]
    arbitrated_mask=False
    new_labeled_mask = labeled_mask.copy()
    
    for blob in range(nb_blobs):
        # get a blob mask. Note these are dilated for assigning labels
        blob_mask_dilated = (labels == blob + 1)
        # get the non-dilated blob for merging
        blob_mask = (labels == blob + 1) & (island_mask == 255.0)
        # labels overlapped and in neighborhood
        intersection = labeled_mask[blob_mask_dilated]
        belongs_to = np.unique(intersection).tolist()
        assert belongs_to[0] == 0.0
        if len(belongs_to) == 2:
            # unique label
            bone_class = belongs_to[1]
            new_labeled_mask[blob_mask] = bone_class
        elif len(belongs_to) > 2:
            # need arbitration
            arbitrated_mask=True
            # rule 1: take the bigger overlap
            first_label = intersection[intersection == belongs_to[1]]
            second_label = intersection[intersection == belongs_to[2]]
            blob_size=np.sum(blob_mask)
            
            """
            For small chunks, we let the majority vote decide
            For bigger chunk, if the voting is even, we set the chunk to background
            """
            if blob_size<=20:
                if len(first_label) > len(second_label):
                    bone_class = first_label[0]
                else:
                    bone_class = second_label[0]
            else:
                if len(first_label) > 2 * len(second_label):
                    bone_class = first_label[0]
                elif len(second_label) > 2 * len(first_label):
                    bone_class = second_label[0]
                else:
                    bone_class=0

            new_labeled_mask[blob_mask] = bone_class
            
            
            
        else:
            arbitrated_mask=True
            """
            This is a batch with no overlap with the multilabel segmentation:
            If no label is detected by the multimask, we put it to background
            If only one label is detected, we use this label
            If label detected, we set it to background
            """
            labels_list=np.unique(labeled_mask)
            nb_labels = len(labels_list)
            # print('', labels_list)
            if nb_labels==1:
                new_labeled_mask[blob_mask] = labels_list[0]
            else:
                new_labeled_mask[blob_mask] = 0.0
           
    if debug:
        save=False
    else:
        save=True
    if debug:
        plt_before_and_after_merge(labeled_mask, new_labeled_mask, path_patient, idx=idx, save=save)
    return new_labeled_mask, arbitrated_mask


def fix_mask(binary_all_mask, multilabel_all_mask, multi_labeled_mask_labeled, path_patient, idx=0, debug=False):
    white = np.zeros((192,256))
    red = np.zeros((192,256))
    green = np.zeros((192,256))
    to_keep = np.zeros((192,256))
    white[(binary_all_mask == 255) & (multilabel_all_mask == 255)] = 255

    red[(binary_all_mask == 0) & (multilabel_all_mask == 255)] = 255

    to_keep[(red==255) | (white==255)] = 255

    green[(binary_all_mask == 255) & (multilabel_all_mask == 0)] = 255
    
    # dilate
    kernel = np.ones((3, 3), np.uint8)
    green_dilated = cv2.dilate(green, kernel, iterations=1)
    
    
    
    
    if debug:
        plot_overlaps(binary_all_mask, multilabel_all_mask)
        paste_two_masks(to_keep, green_dilated)
        plt.imshow(white, cmap='gray')
        plt.title('white')
        plt.show()
        plt.imshow(red, cmap='gray')
        plt.title('red')
        plt.show()
        plt.imshow(green, cmap='gray')
        plt.title('green')
        plt.show()
        plt.imshow(to_keep, cmap='gray')
        plt.title('To Keep = red + white So far. Additionally arbitrated green')
        plt.show()
        plt.imshow(green_dilated, cmap='gray')
        plt.title('green dilated')
        plt.show()
    
    new_mask, arbitrated_mask = extend_multilabeled_mask(green, green_dilated, multi_labeled_mask_labeled, path_patient, idx=idx, debug=debug)
    if arbitrated_mask:
        with open(os.path.join(path_patient,'Arbitration.txt'),'a+') as f:
            f.write(f'Arbitration im {idx}\n')
       
        # Save green red image comparaison
        im = mask2img(binary_all_mask, multilabel_all_mask) 
        cv2.imwrite(os.path.join(path_patient,'BONES_comp',f'{idx}.png'),im)
        
    return new_mask

def save_new_masks(path_patient,new_mask,i):
    file=sorted(os.listdir(os.path.join(path_patient,'png')))[i]
    for bone in all_bones:
        
        b=np.where(new_mask==multilabel_dict[bone]['Pixel'],255,0)
        
        cv2.imwrite(os.path.join(path_patient,bone,file),b)
    return


def arbitrate_binary_and_multilabel_masks(
        binary_all_masks,
        multilabel_all_masks,
        multi_labeled_mask_array,
        path_patient,
        debug=False
):
    num_images = len(binary_all_masks)
    new_mask_array = []
    for i in range(num_images):
        if not np.any(binary_all_masks[i]) and not np.any(multilabel_all_masks[i]):
            new_mask=multilabel_all_masks[i]
        else:
            
            new_mask = fix_mask(binary_all_masks[i],
                multilabel_all_masks[i],
                multi_labeled_mask_array[i],
                path_patient,
                idx=i,
                
                debug=debug
            )
        save_new_masks(path_patient, new_mask,i)
        
        new_mask_array.append(new_mask)
        
    return new_mask_array


def get_dcm_array(path):
    dcm_folder_path = os.path.join(path, 'dcm')
    dcm_paths = glob(os.path.join(dcm_folder_path, '*'))
    dcm_paths.sort()
    dcm_array = []
    for p in dcm_paths:
        dcm = ConvertMachann.fetch_png(p)
        dcm_array.append(dcm)
    return dcm_array


if __name__=='__main__':
    config_file = './config.yaml'
    config = parse_config(config_file)
    
    if 'processed' in os.listdir(config['data_root']):
        data_path=os.path.join(config['data_root'],'processed','segmented')
    else:
        data_path=config['data_root']
    
    
    parser = argparse.ArgumentParser()
    
    # parser.add_argument('--data_path', type=str, default='/home/lchallie/Documents/leo/pujades/pujades/processed/segmented/')
    # parser.add_argument('--model_path', type=str, default='/home/lchallie/Documents/nnunet_data/nnUNet_results/Dataset011_machann/nnUNetTrainer_2000epochs__nnUNetPlans__2d/')
    parser.add_argument('-F', '--force_recompute', action='store_true')
    parser.add_argument('-D', '--debug', action='store_true')
    parser.add_argument('--sid', type=str, default='-1')
    args = parser.parse_args()
    
    # with open(config['palette_color'],'r') as file:
    #     palette=json.load(file)
    # all_bones=['Femur','Humerus','Pelvis','Radius-Ulna','Tibia-Fibula']  
    
    for gender in ['female','male']:
        pbar=tqdm(sorted(os.listdir(os.path.join(data_path,gender))))
        for patient in pbar:
            #if patient in os.listdir(os.path.join(data_path,'vaibhav',gender)) and (args.sid=='-1' or patient==args.sid):
            if args.sid=='-1' or patient==args.sid:
                pbar.set_description(f"Fixing multilabel bones for {patient}")
                path_patient=os.path.join(data_path,gender,patient)
                path_patient_v = path_patient
                
                binary_bone_all_mask = get_bone_all_mask_array(path_patient_v)

                # fetch multibone all mask png
                multibone_all_mask = get_bone_all_mask_array(path_patient, dataset='multibone')

                assert len(binary_bone_all_mask) == len(multibone_all_mask), ("Diff no. of images in binary and "
                                                                              "multilabel bone dataset.")

                #print(f'{len(binary_bone_all_mask)}, {len(multibone_all_mask)}')
                
                dcm_array = get_dcm_array(path_patient)
                # fetch multibone masks
                multi_labeled_mask_array = get_multibone_masks(path_patient)
                with open(os.path.join(path_patient,'Arbitration.txt'),'w') as f:
                    pass
                assert len(binary_bone_all_mask) == len(multi_labeled_mask_array), ("Diff no. of images in png folder and "
                                                                              "individual bone folders in multilabel dataset.")
                
                merged_multibone_array = arbitrate_binary_and_multilabel_masks(binary_bone_all_mask,
                                                      multibone_all_mask,
                                                      multi_labeled_mask_array,path_patient, debug=args.debug)
                
                if args.debug:
                    overlay_masks_on_dcm(dcm_array, multi_labeled_mask_array, merged_multibone_array,path_patient)