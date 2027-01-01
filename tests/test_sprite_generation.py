from pathlib import Path
from unittest.mock import Mock

from PIL import Image

from pixel_gen.animation.generator import generate_sprite_frames
from pixel_gen.animation.models import AnimationRig, PoseFrame, SpriteGenerationConfig
from pixel_gen.pipe import DiffusionModel


class TestSpriteGeneration:
    """Test animation frame generation orchestration."""

    def test_generate_sprite_frames_reuses_base_as_reference(
        self,
        tmp_path: Path,
    ) -> None:
        """Test that every pose after the base uses the generated reference."""
        poses = [Image.new('RGB', (8, 8), (index, 0, 0)) for index in range(3)]
        rig = AnimationRig(
            name='walk',
            fps=8,
            loop=True,
            sprite_size=(4, 4),
            frames=[
                PoseFrame(
                    index=index,
                    image=pose,
                    path=f'pose_{index}.png',
                    anchor=(4, 7),
                )
                for index, pose in enumerate(poses)
            ],
        )
        config = SpriteGenerationConfig(
            prompt='robot',
            negative_prompt='realistic',
            seed=42,
            steps=8,
            guidance_scale=1.5,
            control_strength=0.8,
        )
        generated = [Image.new('RGB', (8, 8), (index, 0, 0)) for index in range(3)]
        backend = Mock()
        backend.generate.side_effect = generated

        frames, reference = generate_sprite_frames(backend, rig, config, tmp_path)

        assert frames == generated
        assert reference is generated[0]
        assert config.model is DiffusionModel.PARTY
        assert backend.generate.call_count == 3
        assert backend.generate.call_args_list[0].kwargs['reference'] is None
        assert backend.generate.call_args_list[1].kwargs['reference'] is reference
        assert backend.generate.call_args_list[2].kwargs['reference'] is reference
        assert {call.kwargs['seed'] for call in backend.generate.call_args_list} == {42}
