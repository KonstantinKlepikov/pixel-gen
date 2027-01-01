from pathlib import Path
from typing import Protocol

from PIL import Image

from .models import AnimationRig, SpriteGenerationConfig


class SpriteFrameGenerator(Protocol):
    """Define the backend contract for one sprite frame."""

    def generate(
        self,
        config: SpriteGenerationConfig,
        pose: Image.Image,
        reference: Image.Image | None,
        seed: int,
    ) -> Image.Image: ...


def _save_frame(
    image: Image.Image,
    output_dir: Path,
    index: int,
) -> None:
    """Save a single frame to the output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image.save(output_dir / f'frame_{index:03d}.png')


def generate_sprite_frames(
    backend: SpriteFrameGenerator,
    rig: AnimationRig,
    config: SpriteGenerationConfig,
    output_dir: Path,
) -> tuple[list[Image.Image], Image.Image]:
    """Generate an animation sequence from a rig.

    The first generated frame is reused as the visual reference for all later
    frames unless the caller supplied an explicit reference image.

    Args:
        backend: Frame generation backend.
        rig: Validated animation rig.
        config: Generation options shared by all frames.
        output_dir: Directory for raw frame files.

    Returns:
        The generated frames and the reference image used for consistency.
    """
    frames: list[Image.Image] = []
    reference = config.image
    for frame in rig.frames:
        image = backend.generate(
            config=config,
            pose=frame.image,
            reference=reference,
            seed=config.seed,
        )
        frames.append(image)
        _save_frame(image, output_dir, frame.index)
        if reference is None:
            reference = image

    if reference is None:
        raise RuntimeError('Animation rig did not contain any frames')
    return frames, reference
