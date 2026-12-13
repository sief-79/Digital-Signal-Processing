"""Team modules corresponding to Multimedia Labs 1 through 7."""

from .member1_lab1_core import ImageDocument
from .member2_lab2_numpy_audio import (
    adjust_brightness_numpy,
    compute_image_histogram_figure,
    compute_rms,
    generate_sine_wave,
    create_loudness_plot_figure,
    play_sine_wave_async,
)
from .member3_lab3_basics import (
    convert_to_grayscale,
    convert_grayscale_to_binary,
    rotate_image,
    resize_with_pil_thumbnail,
    swap_rgb_bgr,
)
from .member4_lab4_5_transforms import (
    crop_image,
    resize_image_skimage,
    rescale_image_skimage,
    quantize_image,
)
from .member5_lab6_colorspace import (
    convert_to_cmy,
    convert_to_cmyk,
    convert_to_hsv,
    ensure_rgb_uint8,
    get_cmyk_channels_grid,
)
from .member5_lab7_dct import dct_2d, idct_2d

__all__ = [
    "ImageDocument",
    "adjust_brightness_numpy",
    "compute_image_histogram_figure",
    "compute_rms",
    "generate_sine_wave",
    "create_loudness_plot_figure",
    "play_sine_wave_async",
    "convert_to_grayscale",
    "convert_grayscale_to_binary",
    "rotate_image",
    "resize_with_pil_thumbnail",
    "swap_rgb_bgr",
    "crop_image",
    "resize_image_skimage",
    "rescale_image_skimage",
    "quantize_image",
    "convert_to_cmy",
    "convert_to_cmyk",
    "convert_to_hsv",
    "ensure_rgb_uint8",
    "get_cmyk_channels_grid",
    "dct_2d",
    "idct_2d",
]
