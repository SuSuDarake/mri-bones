import yaml
from os import path
import json
import pickle as pkl

def parse_config(config_file):
    """Parse the configuration file
    Args:
        config_file (str): path to the configuration file
    Returns:
        dict: configuration dictionary
    """
    with open(config_file) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    return config


def check_create_folders(fp, option='create'):
    assert option in ['create', 'check', 'exists'], f'Invalid option {option}. Must be one of: create, check, exists'
    if option == 'create':
        os.makedirs(fp, exist_ok=True)
        return None
    elif option == 'check':
        if path.exists(fp):
            return True
        else:
            return False
    elif option == 'exists':
        # TODO: this uses heuristic of folders to include > 5 files. sometimes when python crashes midway
        # you can have 20 processed images and so the folder exists but is incomplete
        all_files = [os.path.join(root, filename) for root, _, filenames in os.walk(fp) for filename in filenames]
        count_pngs = len([f for f in all_files if f.endswith('.png')])
        #print(f"BEWARE OF THIS HEURISTIC. NO FILEs: {len(all_files)}")
        if len(all_files) > 5:#20: # if there are more than 5 files, assume the folder is complete
            # <20 is good for pngs folder. <5 is good for registrations folder
            return True

def dump_files(content=None, filename=''):
    assert content is not None, 'Content is empty.'

    ext = filename.split('.')[-1]
    assert ext in ['json', 'pkl'], f'Unknown file extension {filename}'
    if ext == 'json':
        with open(path.join(filename), 'w') as f:
            json.dump(content, f, indent=4)
    elif ext == 'pkl':
        with open(path.join(filename), 'wb') as f:
            pkl.dump(content, f)
    print(f'\nSaved {filename}')


def read_sid_dict(sid_dict):
    if isinstance(sid_dict, str):
        try:
            with open(sid_dict, 'rb') as f:
                sids = pkl.load(f)
        except FileNotFoundError:
            print("Invalid sid_dict.pkl filepath.")
            exit()
    elif isinstance(sid_dict, dict):
        sids = sid_dict
    return sids

import logging
import os
import sys


def block_print():
    """
    Block printing to stdout.
    :return: void
    """
    sys.stdout = open(os.devnull, 'w')


def enable_print():
    """
    Enable printing to stdout.
    :return: void
    """
    sys.stdout = sys.__stdout__


def set_logging(filename):
    """
    Set up logging.
    :param filename: the filename to log to
    :return: void
    """
    logging.basicConfig(filename=filename, level=logging.INFO)


def log_print(message, print_to_console=True):

    # Log the message
    logging.info(message)

    # Print the message to the console if enabled
    if print_to_console:
        print(message)

if __name__ == '__main__':
    config_file = '../../config.yaml'
    config = parse_config(config_file)
    print(config)