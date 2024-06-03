from typing import Tuple, Union, List
from nnunetv2.imageio.base_reader_writer import BaseReaderWriter
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import cv2


class Hit2DIO(BaseReaderWriter):
    """
    ONLY SUPPORTS 2D IMAGES!!!
    """

    # there are surely more we could add here. Everything that can be read by PIL Image should be supported
    supported_file_endings = [
        '.png'
    ]

    def read_images(self, image_fnames: Union[List[str], Tuple[str, ...]]) -> Tuple[np.ndarray, dict]:
        images = []
        for f in image_fnames:
            npy_img = np.array(Image.open(f))
            """if len(npy_img.shape) == 3:
                # this must be the 3 channel segmentation mask
                # rgb image, last dimension should be the color channel and the size of that channel should be 3
                # (or 4 if we have alpha)
                assert npy_img.shape[-1] == 3
                # ensure we have shape (1, c, X, Y), where c is 3
                images.append(npy_img.transpose((2, 0, 1))[None])"""
            assert len(npy_img.shape) == 2
            # this must be dicom image converted to png
            # grayscale image
            images.append(npy_img[None, None])

        if not self._check_all_same([i.shape for i in images]):
            print('ERROR! Not all input images have the same shape!')
            print('Shapes:')
            print([i.shape for i in images])
            print('Image files:')
            print(image_fnames)
            raise RuntimeError()
        return np.vstack(images).astype(np.float32), {'spacing': (999, 1, 1)}

    def read_seg(self, seg_fname: str) -> Tuple[np.ndarray, dict]:
        return self.read_images((seg_fname, ))

    def write_seg(self, seg: np.ndarray, output_fname: str, properties: dict) -> None:
        cv2.imwrite(output_fname, seg[0].astype(np.uint8))


if __name__ == '__main__':
    images = ('/media/veracrypt1/Data/mri_segmentation/goldeen/mri_paired_final/nnunet_raw_format/imagesTr/adipose_1655_0000.png',)
    segmentation = '/media/veracrypt1/Data/mri_segmentation/goldeen/mri_paired_final/nnunet_raw_format/labelsTr/adipose_1655.png'
    imgio = Hit2DIO()
    img, props = imgio.read_images(images)
    seg, segprops = imgio.read_seg(segmentation)
    print()
