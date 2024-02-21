import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import os
import numpy as np
import json
import math


def save_filepaths(bad_samples_filepaths, missing_gt_files, bad_samples_folder, data_type="train"):
    bad_samples = dict()
    bad_samples["noisy_samples"] = bad_samples_filepaths
    if data_type == "train":
        bad_samples["missing_gt"] = \
            [f.replace(".png", "_0000.png").replace("labelsTr", "imagesTr") for f in missing_gt_files]
    elif data_type == "test":
        bad_samples["missing_gt"] = \
            [f.replace(".png", "_0000.png").replace("labelsTs", "imagesTs") for f in missing_gt_files]
    outpath = os.path.join(bad_samples_folder, data_type + ".json")
    with open(outpath, 'w') as fp:
        json.dump(bad_samples, fp, indent=4)


def summary_postprocessing(summary, data_type='tissue'):
    summary_new = dict()
    metric_per_case = summary["metric_per_case"]
    # see if bones or tissues
    if data_type == 'bones':
        for case in metric_per_case:
            filename = os.path.basename(case["reference_file"]).split('.')[0]
            dice_1 = case["metrics"]["1"]["Dice"]
            summary_new[filename] = [dice_1]
        return summary_new
    else:
        for case in metric_per_case:
            filename = os.path.basename(case["reference_file"]).split('.')[0]
            dice_1 = case["metrics"]["1"]["Dice"]
            dice_2 = case["metrics"]["2"]["Dice"]
            dice_3 = case["metrics"]["3"]["Dice"]
            summary_new[filename] = [dice_1, dice_2, dice_3]
        return summary_new


def mask2img(mask):
    palette = {
        0: (0.0, 0.0, 0.0),
        1: (0.803921568627451, 0.3607843137254902, 0.3607843137254902),
        2: (0.8549019607843137, 0.6470588235294118, 0.12549019607843137),
        3: (0.27450980392156865, 0.5098039215686274, 0.7058823529411765),
    }
    if len(mask.shape) > 2:
        mask = mask[:, :, 0]
    rows = mask.shape[0]
    cols = mask.shape[1]
    image = np.zeros((rows, cols, 3))
    for j in range(rows):
        for i in range(cols):
            image[j, i] = palette[mask[j, i]]
    return image


class FilterGUI(tk.Tk):
    # init the class
    def __init__(self,
                 current_batch_idx=0,
                 sample_list=None,
                 gt_list=None,
                 prediction_list=None,
                 mapping=None,
                 summary=None,
                 total_samples=None,
                 keep=None,
                 filtered_filename=None,
                 data_path=None,
                 scale=3,
                 inference=False,
                 data_type='tissue'
                 ):
        super().__init__()

        self.current_batch_idx = current_batch_idx
        self.sample_list = sample_list
        self.gt_list = gt_list
        self.prediction_list = prediction_list
        self.mapping = mapping
        self.summary = summary
        self.total_samples = total_samples
        self.keep = keep
        self.filtered_filename = filtered_filename
        self.data_path = data_path
        self.button_id = None

        self.scale = scale

        self.inference = inference
        self.data_type = data_type

        self.total_samples = len(sample_list)

        # Create a window
        self.title("Image Review GUI")
        self.style = ttk.Style(self)
        self.current_theme = self.style.theme_use('classic')

        # Create a frame for the images
        self.frame = ttk.Frame(self)
        self.frame.grid(row=0, column=0, sticky="nsew")

        self.counter_label = ttk.Label(self.frame)

        self.sample_label = ttk.Label(self.frame)
        self.sample_text_label = ttk.Label(self.frame, text="Sample")
        self.gt_label = ttk.Label(self.frame)
        self.gt_text_label = ttk.Label(self.frame, text="Ground truth")
        self.prediction_label = ttk.Label(self.frame)
        self.prediction_text_label = ttk.Label(self.frame, text="Prediction")

        self.sample_dice_label = ttk.Label(self.frame, text="Dice")
        self.gt_dice_label = ttk.Label(self.frame, text="Dice")
        self.prediction_dice_label = ttk.Label(self.frame, text="Dice")

        # Create a label for the filepaths
        #self.path_root_label = ttk.Label(self.frame, text="Root: ")
        self.sample_path_label = ttk.Label(self.frame, text="Sample: ")
        self.gt_path_label = ttk.Label(self.frame, text="Ground truth: ")
        self.prediction_path_label = ttk.Label(self.frame, text="Prediction: ")
        self.mapping_path_label = ttk.Label(self.frame, text="Source file: ")

        # Create buttons
        self.keep_gt_button = ttk.Button(self.frame, text="Keep Ground Truth", command=self.keep_gt)
        self.keep_pred_button = ttk.Button(self.frame, text="Keep Predicted", command=self.keep_pred)
        self.keep_none_button = ttk.Button(self.frame, text="Keep None", command=self.keep_none)
        # Create a button for finishing the review
        self.finish_button = ttk.Button(self.frame, text="Finish", command=self.finish_review)
        # Create a button for continuing from last idx
        self.continue_button = ttk.Button(self.frame, text="Continue from last", command=self.continue_last)

        self.error_label = tk.Label(self.frame, text="Error: None", fg="green")

        # create a label to enter a threshold value
        self.th = "1.0"
        self.threshold_label = ttk.Label(self.frame, text="Threshold: ")
        self.threshold_entry = ttk.Entry(self.frame, width=5)
        self.threshold_entry.insert(0, self.th)
        self.threshold_button = ttk.Button(self.frame, text="Apply threshold", command=self.threshold)
        self.threshold_desc = ttk.Label(self.frame, text=f"Showing {self.total_samples} samples out of {self.total_samples} with dice < 1.0")

        self.previous_button = ttk.Button(self.frame, text="Previous", command=self.prev_sample)

        # Pack GUI components
        self.pack_gui()

        self.protocol("WM_DELETE_WINDOW", self.finish_review)

    def start(self, error=False, idx_last=False):
        if error:
            if idx_last:
                self.current_batch_idx = self.total_samples
                self.error_label.config(text="Error: Already at the last sample", fg="red")
            else:
                self.current_idx = 0
                self.error_label.config(text="Error: Already at the first sample", fg="red")
        else:
            self.error_label.config(text="Error: None", fg="green")
            self.display_next_batch(idx=self.current_batch_idx)
            self.current_batch_idx += 1

    def out_of_samples(self, idx_last=False):
        if idx_last:
            self.start(error=True, idx_last=True)
        else:
            self.start(error=True)

    def prev_sample(self):
        # TODO: this will be buggy if previous button used after any other button besides keep_gt, keep_pred, keep_none
        if self.button_id is None:
            print("Possibly buggy since previous used after a button that is not keep_gt, keep_pred, keep_none. TO-DO.")
            exit()
        self.current_batch_idx -= 1
        if self.current_batch_idx < 0:
            self.out_of_samples()
        else:
            self.error_label.config(text="Error: None", fg="green")
        if self.button_id == 1:
            #remove last entry from keep
            self.keep['keep_gt'] = self.keep['keep_gt'][:-1]
        if self.button_id == 2:
            #remove last entry from keep
            self.keep['keep_pred'] = self.keep['keep_pred'][:-1]
        if self.button_id == 3:
            #remove last entry from keep
            self.keep['keep_none'] = self.keep['keep_none'][:-1]
        self.display_next_batch(idx=self.current_batch_idx)
        # get the last Button used


    # Function to keep the gt
    def keep_gt(self):
        self.button_id = 1
        self.keep['keep_gt'].append(
            [self.sample_list[self.current_batch_idx], self.gt_list[self.current_batch_idx]]
        )
        self.current_batch_idx += 1
        if self.current_batch_idx == self.total_samples:
            self.finish_review()
        else:
            # Display the next batch of images
            self.display_next_batch(self.current_batch_idx)

    # Function to keep the prediction
    def keep_pred(self):
        self.button_id = 2
        self.keep['keep_pred'].append(
            [self.sample_list[self.current_batch_idx], self.prediction_list[self.current_batch_idx]]
        )
        self.current_batch_idx += 1
        if self.current_batch_idx == self.total_samples:
            self.finish_review()
        else:
            # Display the next batch of images
            self.display_next_batch(self.current_batch_idx)

    # Function to reject the current batch
    def keep_none(self):
        self.button_id = 3
        self.keep['keep_none'].append(
            [self.sample_list[self.current_batch_idx], self.gt_list[self.current_batch_idx]]
        )
        self.current_batch_idx += 1
        if self.current_batch_idx == self.total_samples:
            self.finish_review()
        else:
            # Display the next batch of images
            self.display_next_batch(self.current_batch_idx)

    # Function to finish the review
    def finish_review(self):
        # Close the GUI
        self.destroy()
        current_batch_idx_path = os.path.join(self.data_path, "current_batch_idx.txt")
        # Remove all the files in the list of rejected samples
        print(f"Saving filenames to be filtered...")
        #if self.th != "1.0":
        # th = "-".join(self.th.split('.')[1])
        # self.filtered_filename = self.filtered_filename.replace(".json", f"_th-{th}.json")
        # current_batch_idx_path = current_batch_idx_path.replace(".txt", f"_th-{th}.txt")
        with open(self.filtered_filename, 'w') as fp:
            json.dump(self.keep, fp, indent=4)
        with open(current_batch_idx_path, 'w') as fp:
            fp.write(str(self.current_batch_idx))
        print(f"Saved filenames to be filtered to {self.filtered_filename}")

    def continue_last(self):
        self.button_id = None
        try:
            current_batch_idx_path = os.path.join(self.data_path, "current_batch_idx.txt")
            #if self.th != "1.0":
            #th = "-".join(self.th.split('.')[1])
            #self.filtered_filename = self.filtered_filename.replace(".json", f"_th-{th}.json")
            #current_batch_idx_path = current_batch_idx_path.replace(".txt", f"_th-{th}.txt")
            with open(current_batch_idx_path, 'r') as fp:
                self.current_batch_idx = int(fp.read())
            with open(self.filtered_filename, 'r') as fp:
                self.keep = json.load(fp)
            if self.current_batch_idx < 0:
                print(f"Error: current_batch_idx must be >= 0. Found {self.current_batch_idx}. Remove file and restart.")
                exit()
            self.display_next_batch(self.current_batch_idx)
        except FileNotFoundError:
            self.error_label.config(text="Error: No previous batch found. Start from beginning.", fg="red")

    # Function to display the next batch of images
    def display_next_batch(self, idx=0):
        self.error_label.config(text="Error: None", fg="green")
        # Read the next batch of images from the corresponding directories
        sample = Image.open(self.sample_list[idx])
        im_size = (sample.size[0] * self.scale, sample.size[1] * self.scale)
        sample = sample.resize(im_size, Image.LANCZOS)

        gt = mask2img(np.array(Image.open(self.gt_list[idx])))
        gt = Image.fromarray((gt * 255).astype(np.uint8))
        gt = gt.resize(im_size, Image.LANCZOS)

        prediction = mask2img(np.array(Image.open(self.prediction_list[idx])))
        prediction = Image.fromarray((prediction * 255).astype(np.uint8))
        prediction = prediction.resize(im_size, Image.LANCZOS)

        if self.data_type == 'bones':
            # overlay sample and prediction
            prediction.paste(sample, (0, 0), sample)
            gt.paste(sample, (0, 0), sample)

        # Display the images
        photo = ImageTk.PhotoImage(image=sample)
        self.sample_label.config(image=photo)
        self.sample_label.image = photo

        photo = ImageTk.PhotoImage(image=gt)
        self.gt_label.config(image=photo)
        self.gt_label.image = photo

        photo = ImageTk.PhotoImage(image=prediction)
        self.prediction_label.config(image=photo)
        self.prediction_label.image = photo

        #self.path_root_label.config(text=f"Root: {self.data_path}")

        # find common path in sample, gt, and prediction
        self.sample_path_label.config(text=f"Sample: {self.sample_list[idx]}")
        self.gt_path_label.config(text=f"Ground truth: {self.gt_list[idx]}")
        self.prediction_path_label.config(text=f"Prediction: {self.prediction_list[idx]}")

        sample_fn = "_".join(os.path.basename(self.sample_list[idx]).split('.')[0].split('_')[:2])
        gt_fn = os.path.basename(self.gt_list[idx]).split('.')[0]
        prediction_fn = os.path.basename(self.prediction_list[idx]).split('.')[0]

        source_file = self.mapping[gt_fn][0]
        self.mapping_path_label.config(text=f"Root file: {source_file}")

        if self.data_type == 'bones':
            self.sample_dice_label.config(text=f"Dice Bones: {self.summary[sample_fn][0] * 100:2f}")
        else:
            self.sample_dice_label.config(text=f"Dice LT: {self.summary[sample_fn][0] * 100:2f}")
            self.gt_dice_label.config(text=f"Dice AT: {self.summary[gt_fn][1] * 100:2f}")
            vat_dice = self.summary[prediction_fn][2]
            if math.isnan(vat_dice):
                vat_dice = 1.0
                self.prediction_dice_label.config(text=f"Dice VAT: {vat_dice}")
            else:
                self.prediction_dice_label.config(text=f"Dice VAT: {self.summary[gt_fn][2] * 100:2f}")

        self.counter_label.config(text=f"Batch {self.current_batch_idx}/{self.total_samples}")

        assert sample_fn == gt_fn == prediction_fn, print(
            f"Sample, ground truth and prediction filenames must be equal. Found {sample_fn}, {gt_fn}, {prediction_fn}")

    def threshold(self):
        th = self.threshold_entry.get()
        self.th = str(th)
        th = float(th)
        to_keep = []
        for k, v in self.summary.items():
            if math.isnan(v[2]):
                v[2] = 1.0
            if v[0] < th or v[1] < th or v[2] < th:
                to_keep.append(k)
        self.threshold_desc.config(text=f"Showing {len(to_keep)} samples out of {self.total_samples} with dice < {th}")
        idxs_to_keep = [i for i, f in enumerate(self.sample_list) if "_".join(os.path.basename(f).split('.')[0].split('_')[:2]) in to_keep]
        self.sample_list = [self.sample_list[i] for i in idxs_to_keep]
        self.gt_list = [self.gt_list[i] for i in idxs_to_keep]
        self.prediction_list = [self.prediction_list[i] for i in idxs_to_keep]
        self.total_samples = len(self.sample_list)
        self.display_next_batch(0)

    def pack_gui(self):
        # Pack GUI components
        self.counter_label.grid(row=0, column=0, sticky="nw")

        self.sample_text_label.grid(row=2, column=0)
        if not self.inference:
            self.gt_text_label.grid(row=2, column=1)
            self.prediction_text_label.grid(row=2, column=2)
        else:
            self.prediction_text_label.grid(row=2, column=1)

        self.sample_label.grid(row=3, column=0, ipadx=0, padx=1)
        if not self.inference:
            self.gt_label.grid(row=3, column=1, ipadx=0, padx=1)
            self.prediction_label.grid(row=3, column=2, ipadx=0, padx=1)
        else:
            self.prediction_label.grid(row=3, column=1, ipadx=0, padx=1)

        if not self.inference:
            self.sample_dice_label.grid(row=4, column=1)
            if self.data_type != 'bones':
                self.gt_dice_label.grid(row=5, column=1)
                self.prediction_dice_label.grid(row=6, column=1)

        self.keep_gt_button.grid(row=7, column=1)
        self.keep_pred_button.grid(row=8, column=1)
        self.keep_none_button.grid(row=9, column=1)
        self.finish_button.grid(row=10, column=1)

        #self.path_root_label.grid(row=11, column=1)
        self.sample_path_label.grid(row=11, column=1)
        self.gt_path_label.grid(row=12, column=1)
        self.prediction_path_label.grid(row=13, column=1)
        self.mapping_path_label.grid(row=14, column=1)

        self.continue_button.grid(row=15, column=1)

        self.error_label.grid(row=16, column=1)
        if not self.inference:
            self.threshold_label.grid(row=17, column=1)
            self.threshold_entry.grid(row=18, column=1)
            self.threshold_button.grid(row=19, column=1)
            self.threshold_desc.grid(row=20, column=1)

        self.previous_button.grid(row=21, column=1)

