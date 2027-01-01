import os
import pathlib
from functools import lru_cache

from PIL import Image
from rembg import new_session, remove

from ..constants import MODELS_CACHE_PATH


@lru_cache
def _get_session():
    """
    Get a cached Rembg session for background removal.

    Returns:
        A Rembg session object.
    """
    MODELS_CACHE_PATH.mkdir(parents=True, exist_ok=True)
    previous_home = os.environ.get('REMBG_HOME')
    previous_legacy_home = os.environ.pop('U2NET_HOME', None)
    os.environ['REMBG_HOME'] = str(MODELS_CACHE_PATH / 'rembg')

    try:
        return new_session('bria-rmbg')
    finally:
        if previous_home is None:
            os.environ.pop('REMBG_HOME', None)
        else:
            os.environ['REMBG_HOME'] = previous_home

        if previous_legacy_home is not None:
            os.environ['U2NET_HOME'] = previous_legacy_home


def remove_bg(path_to_img: pathlib.Path) -> pathlib.Path:
    """
    Remove the background from the image at the specified path.

    Args:
        path_to_img: Path to the source image.

    Returns:
        Path to the image with the background removed.
    """
    current = path_to_img.stem + '_rmbg.png'
    path_to_save = path_to_img.with_name(current)
    img = Image.open(path_to_img)
    result = remove(img, session=_get_session())
    result.save(path_to_save)
    return path_to_save
