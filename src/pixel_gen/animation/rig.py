from pathlib import Path
from typing import Any

import yaml
from PIL import Image, UnidentifiedImageError

from .models import AnimationRig, PoseFrame


class AnimationRigError(ValueError):
    """Raised when an animation rig manifest is invalid."""


def _as_pair(value: Any, field_name: str) -> tuple[int, int]:
    """Convert a value to a pair of integers, validating the input."""
    if not isinstance(value, list) or len(value) != 2:
        raise AnimationRigError(f'{field_name} must contain two integers')
    if any(not isinstance(item, int) or isinstance(item, bool) for item in value):
        raise AnimationRigError(f'{field_name} must contain two integers')
    return value[0], value[1]


def _load_image(path: Path, index: int) -> Image.Image:
    """Load an image from the specified path, validating its existence and format."""
    try:
        with Image.open(path) as source:
            return source.convert('RGB')
    except (OSError, UnidentifiedImageError) as error:
        raise AnimationRigError(f'Cannot read frame {index}: {path}') from error


def _parse_frame(
    value: Any,
    index: int,
    manifest_path: Path,
) -> PoseFrame:
    """Parse and validate a single frame entry from the manifest."""
    if not isinstance(value, dict):
        raise AnimationRigError(f'frames[{index}] must be a mapping')
    pose = value.get('pose')
    if not isinstance(pose, str) or not pose:
        raise AnimationRigError(f'frames[{index}].pose must be a path')
    image_path = manifest_path.parent / pose
    return PoseFrame(
        index=index,
        image=_load_image(image_path, index),
        path=pose,
        anchor=_as_pair(value.get('anchor'), f'frames[{index}].anchor'),
    )


def _load_manifest(path: Path) -> dict[str, Any]:
    """Load and validate the YAML animation rig manifest."""
    try:
        data: Any = yaml.safe_load(path.read_text(encoding='utf-8'))
    except OSError as error:
        raise AnimationRigError(f'Cannot read rig manifest: {path}') from error
    except yaml.YAMLError as error:
        raise AnimationRigError(f'Cannot parse rig manifest: {path}') from error
    if not isinstance(data, dict):
        raise AnimationRigError('Rig manifest must be a mapping')
    return data


def _parse_manifest_header(
    data: dict[str, Any],
) -> tuple[str, int, bool, list[Any], tuple[int, int]]:
    """Parse and validate the header section of the animation rig manifest."""
    name = data.get('name')
    fps = data.get('fps')
    loop = data.get('loop')
    frames = data.get('frames')
    if not isinstance(name, str) or not name:
        raise AnimationRigError('name must be a non-empty string')
    if not isinstance(fps, int) or isinstance(fps, bool) or fps < 1:
        raise AnimationRigError('fps must be a positive integer')
    if not isinstance(loop, bool):
        raise AnimationRigError('loop must be a boolean')
    if not isinstance(frames, list) or not frames:
        raise AnimationRigError('frames must be a non-empty list')
    sprite_size = _as_pair(data.get('sprite_size'), 'sprite_size')
    if any(size < 1 for size in sprite_size):
        raise AnimationRigError('sprite_size values must be positive')
    return name, fps, loop, frames, sprite_size


def load_rig(path: Path) -> AnimationRig:
    """Load and validate an animation rig manifest.

    Args:
        path: Path to the YAML animation manifest.

    Returns:
        A validated animation rig with loaded pose images.

    Raises:
        AnimationRigError: If the manifest is invalid or a frame cannot be read.
    """
    data = _load_manifest(path)
    name, fps, loop, frame_data, sprite_size = _parse_manifest_header(data)
    frames = [
        _parse_frame(value, index, path) for index, value in enumerate(frame_data)
    ]
    reference_size = frames[0].image.size
    if any(frame.image.size != reference_size for frame in frames):
        raise AnimationRigError('All pose images must have the same size')
    return AnimationRig(
        name=name,
        fps=fps,
        loop=loop,
        sprite_size=sprite_size,
        frames=frames,
    )
