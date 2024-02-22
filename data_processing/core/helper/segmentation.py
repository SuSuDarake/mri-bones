from batchgenerators.utilities.file_and_folder_operations import join
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

def get_predictor(
        nnUNet_results_path,
        device,
        data_type='tissue',
):
    assert data_type in ['tissue', 'bone', 'all'], f"Invalid data_type: {data_type}"
    if data_type == 'tissue':
        model_path = join(nnUNet_results_path, 'Dataset025_adipose/nnUNetTrainer_500epochs__nnUNetPlans__2d/')
    elif data_type == 'bone':
        #model_path = join(nnUNet_results_path, 'Dataset031_bones/nnUNetTrainer_500epochs__nnUNetPlans__2d/')
        model_path = join(nnUNet_results_path, 'Dataset060_RefinedBones/nnUNetTrainer_500epochs__nnUNetPlans__2d/')
    elif data_type == 'all':
        #model_path = join(nnUNet_results_path, 'Dataset050_TissueBones/nnUNetTrainer__nnUNetPlans__2d/')
        model_path = join(nnUNet_results_path, 'Dataset080_TissueBones_Refined/nnUNetTrainer__nnUNetPlans__2d/')

    # instantiate the nnUNetPredictor
    predictor = nnUNetPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_gpu=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True
    )
    print("Loading model from", model_path)
    # initializes the network architecture, loads the checkpoint
    predictor.initialize_from_trained_model_folder(
        model_path,
        use_folds=(0,),
        checkpoint_name='checkpoint_best.pth',
    )
    return predictor


def segmentation_labels():
    value_dict = {
        'NO': 0,
        'LT': 1,
        'AT': 2,
        'VAT': 3,
        'BONE': 4
    }
    return value_dict


def slice_segmentations2numpy_array(arr_dict):
    '''LT -> lean tissue segmentation
       AT -> adipose tissue
       VAT -> visceral adipose tissue'''
    value_dict = segmentation_labels()
    arr_all = None
    for seg in ['NO', 'LT', 'AT', 'VAT', 'BONE']:
        #3D segmentation image with value between 0 and 1
        arr = arr_dict[seg]

        if arr_all is None:
            # Initialize array
            arr_all = value_dict[seg] * arr
        else:
            # Set the value of the mask 'seg' to the specific color given by value_dict
            arr_all[arr > 0] = value_dict[seg] * arr[arr > 0]
    return arr_all
