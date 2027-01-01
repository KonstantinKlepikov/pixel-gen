from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ..core.background import remove_bg
from ..core.outline import add_outline_image
from .models import AnimationRig, PoseFrame


def _remove_background(image: Image.Image, work_dir: Path) -> Image.Image:
    """Remove the background from an image using the specified working directory."""
    source_path = work_dir / 'source.png'
    image.save(source_path)
    result_path = remove_bg(source_path)
    with Image.open(result_path) as source:
        return source.convert('RGBA')


def _align_frame(
    image: Image.Image,
    pose_frame: PoseFrame,
    sprite_size: tuple[int, int],
) -> Image.Image:
    """Align a generated frame to the pose frame using the sprite size."""
    resized = image.convert('RGBA').resize(
        sprite_size,
        Image.Resampling.LANCZOS,
    )
    pose_width, pose_height = pose_frame.image.size
    sprite_width, sprite_height = sprite_size
    source_anchor = (
        round(pose_frame.anchor[0] * sprite_width / pose_width),
        round(pose_frame.anchor[1] * sprite_height / pose_height),
    )
    target_anchor = (sprite_width // 2, sprite_height - 1)
    offset = (
        target_anchor[0] - source_anchor[0],
        target_anchor[1] - source_anchor[1],
    )
    aligned = Image.new('RGBA', sprite_size, (0, 0, 0, 0))
    aligned.alpha_composite(resized, offset)
    return aligned


def _apply_shared_palette(
    frames: list[Image.Image],
    colors: int,
) -> list[Image.Image]:
    """Apply a shared color palette to all frames for consistent coloring."""
    if colors <= 1:
        return frames

    width, height = frames[0].size
    combined = Image.new('RGB', (width * len(frames), height))
    for index, frame in enumerate(frames):
        combined.paste(frame.convert('RGB'), (index * width, 0))
    quantized = combined.quantize(
        colors=colors,
        method=Image.Quantize.MAXCOVERAGE,
    )
    palette = quantized.getpalette()
    if palette is None:
        return frames
    palette_image = Image.new('P', (1, 1))
    palette_image.putpalette(palette)

    result: list[Image.Image] = []
    for frame in frames:
        indexed = frame.convert('RGB').quantize(
            palette=palette_image,
            dither=Image.Dither.NONE,
        )
        rgba_frame = indexed.convert('RGBA')
        rgba_frame.putalpha(frame.getchannel('A'))
        result.append(rgba_frame)
    return result


def process_sprite_frames(
    frames: list[Image.Image],
    rig: AnimationRig,
    output_dir: Path,
    palette_colors: int,
    rmbg: bool,
    outline: bool,
    outline_width: int,
    outline_color: tuple[int, int, int, int],
) -> list[Path]:
    """Pixelate, align, and consistently color an animation sequence.

    Args:
        frames: Generated full-resolution animation frames.
        rig: Animation rig used to align generated frames.
        output_dir: Directory for processed frame images.
        palette_colors: Maximum shared palette size. Values below two disable it.
        rmbg: Whether to remove the background from every frame.
        outline: Whether to add an outline after pixelization.
        outline_width: Outline width in sprite pixels.
        outline_color: RGBA outline color.

    Returns:
        Paths of the processed animation frames.
    """
    if len(frames) != len(rig.frames):
        raise ValueError('Frame count must match the animation rig')
    output_dir.mkdir(parents=True, exist_ok=True)
    aligned_frames: list[Image.Image] = []
    with TemporaryDirectory(dir=output_dir) as temporary_dir:
        work_dir = Path(temporary_dir)
        for image, pose_frame in zip(frames, rig.frames, strict=True):
            source = (
                _remove_background(image, work_dir) if rmbg else image.convert('RGBA')
            )
            aligned_frames.append(
                _align_frame(source, pose_frame, rig.sprite_size),
            )

    processed = _apply_shared_palette(aligned_frames, palette_colors)
    paths: list[Path] = []
    for pose_frame, image in zip(rig.frames, processed, strict=True):
        if outline:
            image = add_outline_image(
                image,
                color=outline_color,
                width=outline_width,
            )
        path = output_dir / f'frame_{pose_frame.index:03d}.png'
        image.save(path)
        paths.append(path)
    return paths
