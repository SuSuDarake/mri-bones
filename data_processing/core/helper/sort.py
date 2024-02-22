import os
from pydicom.filereader import read_file
from glob import glob
from os.path import join, basename
from shutil import copyfile
from os.path import exists
from core.utils.io import check_create_folders

def get_TP_from_metadata(dc):
    TP_value = dc[0x51, 0x1012].value
    slice = getattr(dc, 'SliceLocation')

    if 'TP' not in TP_value:
        return None, None

    part_v = TP_value[3]
    if part_v == 'H':
        part = 'HEAD'
        position = int(TP_value[4:]) + slice
    elif part_v == 'F':
        part = 'FEET'
        # WARNING It seems the sign is reversed for FEET
        position = int(TP_value[4:]) - slice
    elif part_v == '0':
        part = 'Unknown'
        position = 0 + slice
    else:
        part = None
        position = None

    return part, position


def get_part_from_filenames(filenames):
    """
     Given a list of filenames
        - if they are HEAD and Unknown: return HEAD
        - if they are FEET and Unknown: return FEET
        - Otherwise return None
    """
    aa = [get_TP_from_metadata(read_file(f, force=True))[0] for f in filenames]
    assert(None not in aa)
    if 'FEET' not in aa:
        return 'HEAD'
    if 'HEAD' not in aa:
        return 'FEET'
    return None


def get_part_from_tulip(filenames):
    # This reads the TULIP sequence format
    aa = [(read_file(f, force=True))[0x18, 0x5100].value for f in filenames]
    assert(None not in aa)

    if 'FFP' not in aa:
        return 'HEAD'
    if 'HFP' not in aa:
        return 'FEET'
    return None


def assign_feet_head(paths1, paths2):
    ''' Return feet first, then head'''
    try:
        label1 = get_part_from_filenames(paths1)
        label2 = get_part_from_filenames(paths2)
    except KeyError:
        print("f'KeyError: (0051, 1012) in metadata. Trying with [0x18, 0x5100]")
        label1 = get_part_from_tulip(paths1)
        label2 = get_part_from_tulip(paths2)

    if label1 == 'HEAD' and label2 == 'FEET':
        return paths2, paths1
    if label2 == 'HEAD' and label1 == 'FEET':
        return paths1, paths2
    return None, None


def sort_name_with_TP(feet_half, hands_half):

    # create dict with TP position as key
    feet_dict = {get_TP_from_metadata(read_file(f, force=True))[1]: f for f in feet_half }
    hands_dict = {get_TP_from_metadata(read_file(f, force=True))[1]: f for f in hands_half }

    # add to sorted_final_names (reversed for feet)
    sorted_final_names = []
    for key in reversed(sorted(feet_dict)):
        sorted_final_names.append(feet_dict[key])

    for key in sorted(hands_dict):
        sorted_final_names.append(hands_dict[key])

    return sorted_final_names


def get_feet_prefix():
    return 'bottom_'


def get_hands_prefix():
    return 'upper_'


def copy_final_names(sorted_final_names, nb_feet_images, output_folder):

    check_create_folders(output_folder, option='create')

    for i, filename in enumerate(sorted_final_names):
        if i < nb_feet_images:
            str = get_feet_prefix()
            img_nb = i
        else:
            str = get_hands_prefix()
            img_nb = i - nb_feet_images

        str += '{0:03}.dcm'.format(img_nb)
        str = join(output_folder, str)
        copyfile(filename, str)


def sort_dcm_files(input_folder, output_folder, extension='dcm'):

    paths = sorted(glob(join(input_folder, '*.' + extension)))

    # Split the paths into the two packs
    prev_slice_nb = 0
    for i, p in enumerate(paths):
        slice_nb = int(basename(p).split('_')[1])
        if slice_nb >= prev_slice_nb:
            prev_slice_nb = slice_nb
        else:
            split_index = i
            break

    # For some cases (one so far), previous methods does not work
    # TODO: check if some other cases are not handled. Ignoring for now for new machann data
    # split_index = get_feet_slices_nb(sid, split_index)

    feet_half, hands_half = assign_feet_head(paths[:split_index], paths[split_index:])

    if not feet_half or not hands_half:
        print("case not handled yet for ", input_folder)
        return False

    sorted_final_names = sort_name_with_TP(feet_half, hands_half)
    nb_feet_images = len(feet_half)

    copy_final_names(sorted_final_names, nb_feet_images, output_folder)

    return True


def sort_no_TP_metadata(input_folder, output_folder, extension='dcm'):

    paths = sorted(glob(join(input_folder, '*.' + extension)))

    # Split the paths into the two packs
    prev_slice_nb = 0
    for i, p in enumerate(paths):
        slice_nb = int(basename(p).split('_')[1])
        if slice_nb >= prev_slice_nb:
            prev_slice_nb = slice_nb
        else:
            split_index = i
            break

    feet_half, hands_half = assign_feet_head(paths[:split_index], paths[split_index:])

    if not feet_half or not hands_half:
        print("case not handled yet for ", input_folder)
        return False

    nb_feet_images = len(feet_half)

    sorted_final_names = []
    # Feet need to be reversed by 5 packs
    for i in range(0, nb_feet_images, 5):
        for j in range(5):
            # Start by the end: + nb_feet_images
            # for each 5 pack ( - i), move to the beginning of the pack ( - 5)
            # then add the images + j
            index = nb_feet_images - i - 5 + j
            sorted_final_names.append(feet_half[index])

    # Head seem to be sorted, just append
    for f in hands_half:
        sorted_final_names.append(f)

    copy_final_names(sorted_final_names, nb_feet_images, output_folder)

    return True

def sort_short_dicom_name(input_folder, output_folder, extension='dcm'):

    paths = sorted(glob(join(input_folder, '*.' + extension)))

    feet_half = []
    hands_half = []

    seen_positions = []
    for p in paths:
        part_value = read_file(p, force=True)[0x18, 0x5100].value

        if part_value == 'FFS': # Does this stand for feet forward supine?
            feet_half.append(p)
            seen_positions.append('supine')
        elif part_value == 'HFP': # Does this stand for head forward prone?
            hands_half.append(p)
            seen_positions.append('prone')
        elif part_value == 'FFP': # Does this stand for feet forward prone?
            feet_half.append(p)
            seen_positions.append('prone')
        else:
            print(part_value)
            print('ERROR: unhandled header case for dicoms in ', p)
            return False

    # check seen positions
    positions = set(seen_positions)
    if len(positions) > 1:
        print("Both PRONE and SUPINE positions seen in ", input_folder)
        print("Subject not usable")
        return False

    sorted_final_names = sort_name_with_TP(feet_half, hands_half)
    nb_feet_images = len(feet_half)

    copy_final_names(sorted_final_names, nb_feet_images, output_folder)

    return True

if __name__ == "__main__":
    '''
        This script is specific to the database of MRI date from the Tubingen University.
        The whole body is acquired in two passes:
        - one for the upper part (belly to hands)
        - one for the bottom part (belly to feet)
        We split the two sets of images, sort them and remove duplicates
        Final names are chosen "bottom" and "upper" so that they are alphabetically sorted
        '''
    sid = 1614  # special method for certain sid to get split_index. Doesn't apply to all (one so far)
    input_folder = '/media/varora/LaCie1/Datasets/machann/processed/male/NASI_950_LS'
    output_folder = '/media/varora/LaCie1/Datasets/machann/processed/sorted/NASI_950_LS'
    os.makedirs(output_folder, exist_ok=True)

    if not exists(input_folder):
        print("MISSING input folder: ", input_folder)
        exit(0)

    print("Processing ", input_folder)
    sort_dcm_files(input_folder, output_folder)
