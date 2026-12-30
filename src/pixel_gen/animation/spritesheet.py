import json
import math
from pathlib import Path

from PIL import Image

from .models import AnimationRig


def save_sprite_sheet(
    frame_paths: list[Path],
    rig: AnimationRig,
    output_dir: Path,
    columns: int | None = None,
) -> tuple[Path, Path]:
    """Save processed frames as a sheet and write animation metadata.

    Args:
        frame_paths: Paths to processed frames in animation order.
        rig: Animation rig describing sheet metadata.
        output_dir: Destination directory.
        columns: Number of columns. Defaults to a near-square layout.

    Returns:
        Paths to the sprite sheet and its JSON metadata.
    """
    if not frame_paths:
        raise ValueError('At least one frame is required')
    column_count = columns or math.ceil(math.sqrt(len(frame_paths)))
    if column_count < 1:
        raise ValueError('columns must be positive')
    row_count = math.ceil(len(frame_paths) / column_count)
    width, height = rig.sprite_size
    sheet = Image.new(
        'RGBA',
        (width * column_count, height * row_count),
        (0, 0, 0, 0),
    )
    for index, path in enumerate(frame_paths):
        with Image.open(path) as source:
            frame = source.convert('RGBA')
        if frame.size != rig.sprite_size:
            raise ValueError(f'Frame has unexpected size: {path}')
        x = (index % column_count) * width
        y = (index // column_count) * height
        sheet.alpha_composite(frame, (x, y))

    output_dir.mkdir(parents=True, exist_ok=True)
    sheet_path = output_dir / f'{rig.name}_spritesheet.png'
    metadata_path = output_dir / f'{rig.name}.json'
    sheet.save(sheet_path)
    metadata = {
        'image': sheet_path.name,
        'name': rig.name,
        'frame_width': width,
        'frame_height': height,
        'frame_count': len(frame_paths),
        'fps': rig.fps,
        'loop': rig.loop,
        'columns': column_count,
        'rows': row_count,
        'anchors': [[width // 2, height - 1] for _ in frame_paths],
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding='utf-8',
    )
    return sheet_path, metadata_path
