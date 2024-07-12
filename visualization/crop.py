
import os
from PIL import Image


def crop_images_in_directory(directory_path, crop_size=(300, 1000)):
    """
    Crop all PNG images in the given directory and its subdirectories to the specified size.

    :param directory_path: Path to the directory containing images.
    :param crop_size: Tuple indicating the crop size (width, height).
    """
    for root, _, files in os.walk(directory_path):
        for file in files:
            if file.lower().endswith('.png'):
                file_path = os.path.join(root, file)
                try:
                    with Image.open(file_path) as img:
                        width, height = img.size
                        left = (width - crop_size[0]) // 2
                        top = (height - crop_size[1]) // 2
                        right = (width + crop_size[0]) // 2
                        bottom = (height + crop_size[1]) // 2

                        # Ensure cropping coordinates are within the image dimensions
                        left = max(left, 0)
                        top = max(top, 0)
                        right = min(right, width)
                        bottom = min(bottom, height)

                        cropped_img = img.crop((left, top, right, bottom))
                        cropped_img.save(file_path)
                        print(f"Cropped and saved: {file_path}")
                except Exception as e:
                    print(f"Failed to process {file_path}: {e}")


if __name__ == "__main__":
    import argparse

    path = "/home/varora/PythonProjects/mri-bones/miccai_figs/tmp/fig5_main/"
    path = "/home/varora/PythonProjects/mri-bones/miccai_figs/tmp/fig2_supmat"
    path = "/home/varora/PythonProjects/mri-bones/miccai_figs/tmp/fig_mpi_supmat_2/"

    crop_images_in_directory(path)
