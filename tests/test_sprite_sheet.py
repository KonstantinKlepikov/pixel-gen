import json
from pathlib import Path

from PIL import Image

from pixel_gen.animation.models import AnimationRig, PoseFrame
from pixel_gen.animation.spritesheet import save_sprite_sheet


class TestSpriteSheet:
    """Test sprite sheet and metadata output."""

    def test_save_sprite_sheet_writes_frames_and_metadata(
        self,
        tmp_path: Path,
    ) -> None:
        """Test that frame order is preserved in sheet and metadata."""
        frame_paths = []
        pose_frames = []
        for index, color in enumerate(((255, 0, 0, 255), (0, 255, 0, 255))):
            path = tmp_path / f'frame_{index}.png'
            Image.new('RGBA', (4, 3), color).save(path)
            frame_paths.append(path)
            pose_frames.append(
                PoseFrame(
                    index=index,
                    image=Image.new('RGB', (8, 8)),
                    path='',
                    anchor=(4, 7),
                )
            )
        rig = AnimationRig(
            name='walk',
            fps=12,
            loop=True,
            sprite_size=(4, 3),
            frames=pose_frames,
        )

        sheet_path, metadata_path = save_sprite_sheet(
            frame_paths,
            rig,
            tmp_path / 'output',
            columns=1,
        )

        with Image.open(sheet_path) as sheet:
            assert sheet.size == (4, 6)
            first_pixel = sheet.getpixel((0, 0))
            second_pixel = sheet.getpixel((0, 3))
            assert isinstance(first_pixel, tuple)
            assert isinstance(second_pixel, tuple)
            assert first_pixel[:3] == (255, 0, 0)
            assert second_pixel[:3] == (0, 255, 0)
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        assert metadata['frame_count'] == 2
        assert metadata['columns'] == 1
        assert metadata['fps'] == 12
