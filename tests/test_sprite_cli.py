from pathlib import Path
from unittest.mock import Mock, patch

from click.testing import CliRunner
from PIL import Image

from pixel_gen.animation.models import AnimationRig, PoseFrame
from pixel_gen.spritegen import generate_sprites


class TestSpriteCli:
    """Test the sprite animation CLI orchestration."""

    def test_generate_sprites_runs_full_pipeline(self, tmp_path: Path) -> None:
        """Test that CLI connects generation, processing, and sheet output."""
        rig_path = tmp_path / 'walk.yaml'
        rig_path.write_text('name: walk', encoding='utf-8')
        pose_frame = PoseFrame(
            index=0,
            image=Image.new('RGB', (8, 8)),
            path='pose.png',
            anchor=(4, 7),
        )
        rig = AnimationRig(
            name='walk',
            fps=8,
            loop=True,
            sprite_size=(4, 4),
            frames=[pose_frame],
        )
        generated = Image.new('RGB', (8, 8))
        processed_path = tmp_path / 'processed.png'
        sheet_path = tmp_path / 'walk.png'
        metadata_path = tmp_path / 'walk.json'
        backend = Mock()

        with (
            patch('pixel_gen.spritegen.DEST_PATH', tmp_path),
            patch('pixel_gen.spritegen.load_rig', return_value=rig),
            patch('pixel_gen.spritegen._get_pipe', return_value=Mock()),
            patch(
                'pixel_gen.spritegen.ControlNetSpriteGenerator',
                return_value=backend,
            ),
            patch(
                'pixel_gen.spritegen.generate_sprite_frames',
                return_value=([generated], generated),
            ),
            patch(
                'pixel_gen.spritegen.process_sprite_frames',
                return_value=[processed_path],
            ),
            patch(
                'pixel_gen.spritegen.save_sprite_sheet',
                return_value=(sheet_path, metadata_path),
            ),
        ):
            result = CliRunner().invoke(
                generate_sprites,
                ['--rig', str(rig_path), '--prompt', 'robot'],
            )

        assert result.exit_code == 0, result.output
        assert 'Spritesheet:' in result.output
        assert 'Metadata:' in result.output
