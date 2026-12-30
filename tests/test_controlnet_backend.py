from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from pixel_gen.animation.controlnet import ControlNetSpriteGenerator
from pixel_gen.animation.models import SpriteGenerationConfig


class TestControlNetSpriteGenerator:
    """Test the ControlNet/IP-Adapter frame backend."""

    def test_generate_loads_ip_adapter_only_for_reference_frame(
        self,
        tmp_path: Path,
    ) -> None:
        """Test base generation and reference-conditioned generation."""
        base_pipe = Mock()
        pipeline = Mock()
        generated = [Image.new('RGB', (8, 8)), Image.new('RGB', (8, 8))]
        pipeline.return_value.images = generated
        controlnet = Mock()
        config = SpriteGenerationConfig(
            prompt='robot',
            negative_prompt='realistic',
            seed=42,
            steps=8,
            guidance_scale=1.5,
            control_strength=0.8,
        )
        pose = Image.new('RGB', (8, 8))

        with (
            patch(
                'pixel_gen.animation.controlnet.ControlNetModel.from_pretrained',
                return_value=controlnet,
            ),
            patch(
                'pixel_gen.animation.controlnet.'
                'StableDiffusionXLControlNetPipeline.from_pipe',
                return_value=pipeline,
            ),
            patch('pixel_gen.animation.controlnet.torch.Generator') as generator,
        ):
            generator.return_value.manual_seed.return_value = Mock()
            backend = ControlNetSpriteGenerator(base_pipe, tmp_path)
            base = backend.generate(config, pose, None, config.seed)
            reference = backend.generate(config, pose, base, config.seed)

        assert reference is generated[0]
        pipeline.load_ip_adapter.assert_called_once()
        pipeline.set_ip_adapter_scale.assert_called_once_with(config.ip_adapter_scale)
        first_call, second_call = pipeline.call_args_list
        assert 'ip_adapter_image' not in first_call.kwargs
        assert second_call.kwargs['ip_adapter_image'].tobytes() == base.tobytes()
        assert second_call.kwargs['controlnet_conditioning_scale'] == 0.8
