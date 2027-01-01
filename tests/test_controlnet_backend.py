from pathlib import Path
from unittest.mock import Mock, call, patch

import torch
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
        manager = Mock()
        manager.attach_mock(pipeline.disable_attention_slicing, 'disable')
        manager.attach_mock(pipeline.load_ip_adapter, 'load')

        with (
            patch(
                'pixel_gen.animation.controlnet.ControlNetModel.from_pretrained',
                return_value=controlnet,
            ) as from_pretrained,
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
        from_pretrained.assert_called_once_with(
            'thibaud/controlnet-openpose-sdxl-1.0',
            torch_dtype=torch.float16,
            cache_dir=tmp_path,
        )
        assert pipeline.enable_model_cpu_offload.call_count == 2
        pipeline.enable_model_cpu_offload.assert_called_with(device='cuda')
        pipeline.disable_attention_slicing.assert_called_once_with()
        pipeline.enable_vae_slicing.assert_called_once_with()
        pipeline.enable_vae_tiling.assert_called_once_with()
        pipeline.to.assert_not_called()
        pipeline.load_ip_adapter.assert_called_once()
        pipeline.set_ip_adapter_scale.assert_called_once_with(config.ip_adapter_scale)
        pipeline.enable_attention_slicing.assert_not_called()
        assert manager.mock_calls == [
            call.disable(),
            call.load(
                'h94/IP-Adapter',
                subfolder='sdxl_models',
                weight_name='ip-adapter_sdxl.bin',
                cache_dir=tmp_path,
            ),
        ]
        first_call, second_call = pipeline.call_args_list
        assert 'ip_adapter_image' not in first_call.kwargs
        assert second_call.kwargs['ip_adapter_image'].tobytes() == base.tobytes()
        assert second_call.kwargs['controlnet_conditioning_scale'] == 0.8
