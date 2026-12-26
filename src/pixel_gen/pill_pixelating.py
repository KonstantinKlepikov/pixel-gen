from pathlib import Path

from PIL import Image


def _resize_and_pixelate(
    path_to_img: Path,
    resample_method: Image.Resampling,
    suffix: str,
) -> Path:
    current = path_to_img.stem + f'_{suffix}_pixelate.png'
    path_to_save = path_to_img.with_name(current)
    img = Image.open(path_to_img)
    img_small = img.resize((104, 104), resample=resample_method)
    result = img_small.resize(img.size, Image.Resampling.NEAREST)
    result.save(path_to_save)

    return path_to_save


def pixelate(path_to_img: Path) -> list[Path]:
    paths: list[Path] = []
    for method, suffix in [
        (Image.Resampling.BICUBIC, 'bicubic'),
        (Image.Resampling.LANCZOS, 'lanczos'),
        (Image.Resampling.MKS2013, 'mks2013'),
        (Image.Resampling.MKS2021, 'mks2021'),
    ]:
        paths.append(_resize_and_pixelate(path_to_img, method, suffix))

    return paths
