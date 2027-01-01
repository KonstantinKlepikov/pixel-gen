from pathlib import Path

from PIL import Image


def simplificate(path_to_img: Path, num: int) -> Path:
    """
    Simplify the image at the specified path by reducing the number of colors.

    Args:
        path_to_img: Path to the source image.
        num: Number of colors to reduce the image to.

    Returns:
        Path to the simplified image.
    """
    current = path_to_img.stem + '_simplificate.png'
    path_to_save = path_to_img.with_name(current)

    with Image.open(path_to_img) as source:
        rgba_img = source.convert('RGBA')

    alpha = rgba_img.getchannel('A')
    rgb_img = rgba_img.convert('RGB')
    quantized = rgb_img.quantize(
        colors=num,
        method=Image.Quantize.MAXCOVERAGE,
    ).convert('RGBA')
    quantized.putalpha(alpha)
    result = quantized
    result.save(path_to_save)
    return path_to_save
