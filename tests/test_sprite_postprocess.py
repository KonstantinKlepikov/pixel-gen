from pathlib import Path

from PIL import Image

from pixel_gen.animation.models import AnimationRig, PoseFrame
from pixel_gen.animation.postprocess import process_sprite_frames


class TestSpritePostprocess:
    """Test batch sprite frame postprocessing."""

    def test_process_sprite_frames_aligns_anchors_and_shares_palette(
        self,
        tmp_path: Path,
    ) -> None:
        """Test that frames use common colors and registration points."""
        size = (8, 8)
        frames = []
        pose_frames = []
        for index, anchor in enumerate(((1, 7), (6, 7), (3, 7))):
            pose = Image.new('RGB', size, (index, 0, 0))
            pose_frames.append(
                PoseFrame(
                    index=index,
                    image=pose,
                    path=f'pose_{index}.png',
                    anchor=anchor,
                )
            )
            frame = Image.new('RGBA', size, (0, 0, 0, 0))
            frame.putpixel(anchor, (255 - index * 40, 20, 20, 255))
            frames.append(frame)
        rig = AnimationRig(
            name='walk',
            fps=8,
            loop=True,
            sprite_size=size,
            frames=pose_frames,
        )

        processed_paths = process_sprite_frames(
            frames=frames,
            rig=rig,
            output_dir=tmp_path,
            palette_colors=2,
            rmbg=False,
            outline=False,
            outline_width=1,
            outline_color=(0, 0, 0, 255),
        )

        processed = [Image.open(path).convert('RGBA') for path in processed_paths]
        anchors = [image.getpixel((4, 7)) for image in processed]
        assert all(isinstance(pixel, tuple) and pixel[3] == 255 for pixel in anchors)
        colors: set[tuple[int, int, int]] = set()
        for image in processed:
            image_colors = image.getcolors(maxcolors=8 * 8)
            assert image_colors is not None
            for _, color in image_colors:
                assert isinstance(color, tuple)
                if color[3] > 0:
                    colors.add((color[0], color[1], color[2]))
        assert len(colors) <= 2
