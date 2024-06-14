import numpy as np
from typing import Tuple
import os
from os import makedirs
from os import path
from glob import glob
from core.utils.io import dump_files

class DirectoryHandler:
    def __init__(self):
        pass

    @staticmethod
    def get_data_stats_filename(data_root: str) -> str:
        return path.join(data_root, 'processed', 'original_data-stats.json')

    @staticmethod
    def get_sid_dict_filename(data_root: str) -> str:
        return path.join(data_root, 'processed', 'sid_dict.pkl')

    @staticmethod
    def get_log_dir_path(data_root: str) -> str:
        return path.join(data_root, 'processed', 'logs')

    @staticmethod
    def get_all_original_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'original', '*'))

    @staticmethod
    def get_all_sorted_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'sorted', '**', '*'))

    @staticmethod
    def get_all_splitted_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'splitted', '**', '*'))

    @staticmethod
    def get_all_renamed_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'renamed', '**', '*'))

    @staticmethod
    def get_all_segmented_subject_filepaths(data_root: str) -> [str]:
        if 'processed' in os.listdir(data_root):
            return glob(path.join(data_root, 'processed', 'segmented', '**', '*'))
        else:
            return glob(path.join(data_root, '**', '*'))

    @staticmethod
    def get_all_nnunet_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, 'processed', 'nnUNet_raw', '**', '*'))

    @staticmethod
    def get_all_machann_paired_subject_filepaths(data_root: str) -> [str]:
        return glob(path.join(data_root, '**', '*'))

    @staticmethod
    def get_all_registered_subject_filepaths(registered_path: str) -> [str]:
        return glob(path.join(registered_path, '*'))

    @staticmethod
    def get_splitted_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'splitted')

    @staticmethod
    def get_sorted_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'sorted')

    @staticmethod
    def get_renamed_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'renamed')

    @staticmethod
    def get_nnunet_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'nnUNet_raw')

    @staticmethod
    def get_segmented_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'segmented')

    @staticmethod
    def get_packaged_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'packaged')

    @staticmethod
    def get_hit_path(data_root: str) -> [str]:
        return path.join(data_root, 'processed', 'hit')

    @staticmethod
    def get_mapping_path(subject_nnunet_path: str) -> [str]:
        return path.join(subject_nnunet_path, "mapping.json")

    @staticmethod
    def get_sid_from_subject_path(subject_path: str) -> str:
        # we use foldernames as sid
        return path.basename(subject_path)

    @staticmethod
    def make_processed_folder(data_root: str) -> [str]:
        processed_path = path.join(data_root, 'processed')
        makedirs(processed_path, exist_ok=True)

    @staticmethod
    def get_gender_from_subject_path(subject_path: str) -> str:
        gender = path.basename(path.dirname(subject_path))
        assert gender in ['male', 'female'], "Assure data pipeline is followed in order."
        return path.basename(path.dirname(subject_path))


def normalize_image_uint8(img):
    min_val = np.min(img)
    max_val = np.max(img)
    span = max_val - min_val
    if span == 0:
        span = 1
    return ((img.astype(float) - min_val) / span * 255).astype('uint8')


# adapted from nnunetv2.dataset_conversion.generate_dataset_json
def generate_dataset_json(output_folder: str,
                          channel_names: dict,
                          labels: dict,
                          num_training_cases: int,
                          file_ending: str,
                          regions_class_order: Tuple[int, ...] = None,
                          dataset_name: str = None, reference: str = None, release: str = None, license: str = None,
                          description: str = None,
                          overwrite_image_reader_writer: str = None, **kwargs):
    """
    Generates a dataset.json file in the output folder

    channel_names:
        Channel names must map the index to the name of the channel, example:
        {
            0: 'T1',
            1: 'CT'
        }
        Note that the channel names may influence the normalization scheme!! Learn more in the documentation.

    labels:
        This will tell nnU-Net what labels to expect. Important: This will also determine whether you use region-based training or not.
        Example regular labels:
        {
            'background': 0,
            'left atrium': 1,
            'some other label': 2
        }
        Example region-based training:
        {
            'background': 0,
            'whole tumor': (1, 2, 3),
            'tumor core': (2, 3),
            'enhancing tumor': 3
        }

        Remember that nnU-Net expects consecutive values for labels! nnU-Net also expects 0 to be background!

    num_training_cases: is used to double check all cases are there!

    file_ending: needed for finding the files correctly. IMPORTANT! File endings must match between images and
    segmentations!

    dataset_name, reference, release, license, description: self-explanatory and not used by nnU-Net. Just for
    completeness and as a reminder that these would be great!

    overwrite_image_reader_writer: If you need a special IO class for your dataset you can derive it from
    BaseReaderWriter, place it into nnunet.imageio and reference it here by name

    kwargs: whatever you put here will be placed in the dataset.json as well

    """
    has_regions: bool = any([isinstance(i, (tuple, list)) and len(i) > 1 for i in labels.values()])
    if has_regions:
        assert regions_class_order is not None, f"You have defined regions but regions_class_order is not set. " \
                                                f"You need that."
    # channel names need strings as keys
    keys = list(channel_names.keys())
    for k in keys:
        if not isinstance(k, str):
            channel_names[str(k)] = channel_names[k]
            del channel_names[k]

    # labels need ints as values
    for l in labels.keys():
        value = labels[l]
        if isinstance(value, (tuple, list)):
            value = tuple([int(i) for i in value])
            labels[l] = value
        else:
            labels[l] = int(labels[l])

    dataset_json = {
        'channel_names': channel_names,  # previously this was called 'modality'. I didnt like this so this is
        # channel_names now. Live with it.
        'labels': labels,
        'numTraining': num_training_cases,
        'file_ending': file_ending,
    }

    if dataset_name is not None:
        dataset_json['name'] = dataset_name
    if reference is not None:
        dataset_json['reference'] = reference
    if release is not None:
        dataset_json['release'] = release
    if license is not None:
        dataset_json['licence'] = license
    if description is not None:
        dataset_json['description'] = description
    if overwrite_image_reader_writer is not None:
        dataset_json['overwrite_image_reader_writer'] = overwrite_image_reader_writer
    if regions_class_order is not None:
        dataset_json['regions_class_order'] = regions_class_order

    dataset_json.update(kwargs)

    dump_files(dataset_json, path.join(output_folder, 'dataset.json'))

