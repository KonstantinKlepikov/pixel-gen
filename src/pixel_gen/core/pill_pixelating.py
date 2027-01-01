from pathlib import Path

from PIL import Image

from ..constants import PIXELATED_SIZE


def _resize_and_pixelate(
    path_to_img: Path,
    resample_method: Image.Resampling,
    suffix: str,
    keep_pixel_size: bool,
) -> Path:
    """
    Resize and pixelate the image at the specified path using the given resample method.

    Args:
        path_to_img: Path to the source image.
        resample_method: Resampling method to use for resizing.
        suffix: Suffix to append to the output file name.

    Returns:
        Path to the pixelated image.
    """
    current = path_to_img.stem + f'_{suffix}_pixelate.png'
    path_to_save = path_to_img.with_name(current)
    img = Image.open(path_to_img)
    img_small = img.resize(
        (PIXELATED_SIZE, PIXELATED_SIZE),
        resample=resample_method,
    )
    result = (
        img_small
        if keep_pixel_size
        else img_small.resize(img.size, Image.Resampling.NEAREST)
    )
    result.save(path_to_save)

    return path_to_save


def pixelate(
    path_to_img: Path,
    keep_pixel_size: bool = False,
) -> list[Path]:
    """
    Pixelate the image at the specified path using multiple resampling methods.

    Args:
        path_to_img: Path to the source image.

    Returns:
        List of paths to the pixelated images.
    """
    paths: list[Path] = []
    for method, suffix in [
        (Image.Resampling.BICUBIC, 'bicubic'),
        (Image.Resampling.LANCZOS, 'lanczos'),
        (Image.Resampling.MKS2013, 'mks2013'),
        (Image.Resampling.MKS2021, 'mks2021'),
    ]:
        paths.append(
            _resize_and_pixelate(
                path_to_img,
                method,
                suffix,
                keep_pixel_size,
            )
        )

    return paths
