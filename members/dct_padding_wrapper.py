"""External preprocessing/postprocessing wrapper for the authoritative notebook DCT."""

import numpy as np

from .member5_lab7_dct import dct_2d, idct_2d


def dct_with_padding(img: np.ndarray):
    """Pad only at the boundary, run the notebook code, then crop to original size."""
    original_height, original_width = img.shape
    padded_height = ((original_height + 7) // 8) * 8
    padded_width = ((original_width + 7) // 8) * 8
    padded_img = np.pad(
        img,
        ((0, padded_height - original_height), (0, padded_width - original_width)),
        mode="edge",
    )

    # Original notebook DCT block processing and threshold code.
    img = padded_img
    img_size = img.shape
    dct_result = np.zeros(img_size)
    for i in range(0,img_size[0] , 8):
      for j in range(0 , img_size[1] , 8):
        dct_result[i:(i+8) , j:(j+8)] = dct_2d(img[i:(i+8) , j :(j+8)])

    dct_max = np.max(dct_result)
    thresh = 0.012
    dct_thresh = dct_result*(abs(dct_result) > thresh*dct_max)

    img_dict = np.zeros(img_size)
    for i in range(0,img_size[0],8):
      for j in range(0 , img_size[1],8):
        img_dict[i:(i+8) , j:(j+8)] = idct_2d(dct_thresh[i:(i+8), j:(j+8)])

    return img_dict[:original_height, :original_width], dct_thresh[:original_height, :original_width]


def dct_coefficients_with_padding(img: np.ndarray):
    """Run the notebook DCT stage alone and return thresholded coefficients."""
    original_height, original_width = img.shape
    padded_height = ((original_height + 7) // 8) * 8
    padded_width = ((original_width + 7) // 8) * 8
    padded_img = np.pad(
        img,
        ((0, padded_height - original_height), (0, padded_width - original_width)),
        mode="edge",
    )

    img = padded_img
    img_size = img.shape
    dct_result = np.zeros(img_size)
    for i in range(0,img_size[0] , 8):
      for j in range(0 , img_size[1] , 8):
        dct_result[i:(i+8) , j:(j+8)] = dct_2d(img[i:(i+8) , j :(j+8)])

    dct_max = np.max(dct_result)
    thresh = 0.012
    dct_thresh = dct_result*(abs(dct_result) > thresh*dct_max)
    return dct_thresh[:original_height, :original_width]


def idct_from_original_with_padding(img: np.ndarray):
    """Run the notebook's thresholded inverse stage from the original image."""
    return dct_with_padding(img)
