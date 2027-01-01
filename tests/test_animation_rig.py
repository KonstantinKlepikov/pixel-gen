from pathlib import Path

from PIL import Image

from pixel_gen.animation.rig import load_rig


class TestAnimationRig:
    """Test animation rig manifest loading."""

    def test_load_rig_resolves_paths_and_preserves_frame_order(
        self,
        tmp_path: Path,
    ) -> None:
        """Test that rig frames are loaded relative to the manifest."""
        poses_path = tmp_path / 'poses'
        poses_path.mkdir()
        Image.new('RGB', (8, 8), (255, 0, 0)).save(poses_path / 'walk_0.png')
        Image.new('RGB', (8, 8), (0, 255, 0)).save(poses_path / 'walk_1.png')
        manifest_path = tmp_path / 'walk.yaml'
        manifest_path.write_text(
            'name: walk\n'
            'fps: 8\n'
            'loop: true\n'
            'sprite_size: [4, 4]\n'
            'frames:\n'
            '  - pose: poses/walk_1.png\n'
            '    anchor: [4, 7]\n'
            '  - pose: poses/walk_0.png\n'
            '    anchor: [3, 7]\n',
            encoding='utf-8',
        )

        rig = load_rig(manifest_path)

        assert rig.name == 'walk'
        assert rig.fps == 8
        assert rig.loop is True
        assert rig.sprite_size == (4, 4)
        assert [frame.anchor for frame in rig.frames] == [(4, 7), (3, 7)]
        assert rig.frames[0].image.getpixel((0, 0)) == (0, 255, 0)
        assert rig.frames[1].image.getpixel((0, 0)) == (255, 0, 0)
