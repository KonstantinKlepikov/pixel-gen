import os
from unittest.mock import Mock, call, patch

import torch

from pixel_gen.constants import MODELS_CACHE_PATH
from pixel_gen.core.background import _get_session
from pixel_gen.core.pixel_art_xl import get_pipe as get_art_pipe
from pixel_gen.core.pixel_party_xl import get_pipe as get_party_pipe


def _pipeline() -> Mock:
    pipeline = Mock()
    pipeline.scheduler.config = {}
    return pipeline


class TestCache:
    """Test suite for model cache behavior."""

    def test_art_model_and_loras_use_project_cache(self) -> None:
        """Test that the art model and LORAs use the project cache."""
        pipeline = _pipeline()

        with (
            patch(
                'pixel_gen.core.pixel_art_xl.DiffusionPipeline.from_pretrained',
                return_value=pipeline,
            ) as from_pretrained,
            patch(
                'pixel_gen.core.pixel_art_xl.LCMScheduler.from_config',
                return_value=Mock(),
            ),
        ):
            get_art_pipe.cache_clear()
            get_art_pipe()
            get_art_pipe.cache_clear()

        from_pretrained.assert_called_once_with(
            'stabilityai/stable-diffusion-xl-base-1.0',
            variant='fp16',
            cache_dir=MODELS_CACHE_PATH,
        )
        assert pipeline.load_lora_weights.call_args_list == [
            call(
                'latent-consistency/lcm-lora-sdxl',
                adapter_name='lora',
                cache_dir=MODELS_CACHE_PATH,
            ),
            call(
                'nerijs/pixel-art-xl',
                weight_name='pixel-art-xl.safetensors',
                adapter_name='pixel',
                cache_dir=MODELS_CACHE_PATH,
            ),
        ]

    def test_party_model_unet_and_lora_use_project_cache(self) -> None:
        """Test that the party model UNet and LORA use the project cache."""
        pipeline = _pipeline()
        unet = Mock()

        with (
            patch(
                'pixel_gen.core.pixel_party_xl.UNet2DConditionModel.from_pretrained',
                return_value=unet,
            ) as unet_from_pretrained,
            patch(
                'pixel_gen.core.pixel_party_xl.DiffusionPipeline.from_pretrained',
                return_value=pipeline,
            ) as pipeline_from_pretrained,
            patch(
                'pixel_gen.core.pixel_party_xl.LCMScheduler.from_config',
                return_value=Mock(),
            ),
        ):
            get_party_pipe.cache_clear()
            get_party_pipe()
            get_party_pipe.cache_clear()

        unet_from_pretrained.assert_called_once_with(
            'pixelparty/pixel-party-xl',
            torch_dtype=torch.float16,
            cache_dir=MODELS_CACHE_PATH,
        )
        pipeline_from_pretrained.assert_called_once_with(
            'stabilityai/stable-diffusion-xl-base-1.0',
            torch_dtype=torch.float16,
            unet=unet,
            use_safetensors=True,
            variant='fp16',
            cache_dir=MODELS_CACHE_PATH,
        )
        pipeline.load_lora_weights.assert_called_once_with(
            'latent-consistency/lcm-lora-sdxl',
            adapter_name='lora',
            cache_dir=MODELS_CACHE_PATH,
        )

    def test_rembg_model_uses_project_cache(self) -> None:
        """Test that the rembg model uses the project cache."""
        session = Mock()
        original_home = os.environ.get('REMBG_HOME')
        original_legacy_home = os.environ.get('U2NET_HOME')

        with patch(
            'pixel_gen.core.background.new_session', return_value=session
        ) as create:
            create.side_effect = lambda model_name: (
                os.environ['REMBG_HOME'] == str(MODELS_CACHE_PATH / 'rembg')
                and 'U2NET_HOME' not in os.environ
                and session
            )

            _get_session.cache_clear()
            assert _get_session() is session
            _get_session.cache_clear()

        create.assert_called_once_with('bria-rmbg')
        assert os.environ.get('REMBG_HOME') == original_home
        assert os.environ.get('U2NET_HOME') == original_legacy_home
