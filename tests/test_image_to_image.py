from pathlib import Path
from unittest.mock import Mock, patch

import click
import pytest
from click.testing import CliRunner
from PIL import Image

from pixel_gen.constants import NEGATIVE_PROMPT
from pixel_gen.pixgen import (
    DiffusionModel,
    _get_generation_pipe,
    _load_init_image,
    generate,
)


class TestImageToImage:
    """Test suite for image-to-image generation functionality."""

    def test_load_init_image_flattens_transparency(self, tmp_path: Path) -> None:
        """Test that _load_init_image flattens transparency to white."""
        path = tmp_path / 'seed.png'
        Image.new('RGBA', (2, 1), (0, 0, 0, 0)).save(path)

        image = _load_init_image(path)

        assert image.mode == 'RGB'
        assert image.size == (1024, 1024)
        assert image.getpixel((0, 0)) == (255, 255, 255)
        assert image.getpixel((512, 512)) == (255, 255, 255)

    def test_load_init_image_preserves_non_square_aspect_with_padding(
        self,
        tmp_path: Path,
    ) -> None:
        """Test that non-square input is fitted without cropping."""
        path = tmp_path / 'seed.png'
        Image.new('RGB', (20, 10), (0, 0, 0)).save(path)

        image = _load_init_image(path)

        assert image.size == (1024, 1024)
        assert image.getpixel((0, 0)) == (255, 255, 255)
        assert image.getpixel((512, 512)) == (0, 0, 0)

    def test_load_init_image_reports_unreadable_input(self, tmp_path: Path) -> None:
        """Test that _load_init_image raises an error for unreadable input."""
        path = tmp_path / 'seed.png'
        path.write_text('not an image')

        with pytest.raises(click.BadParameter, match='Cannot read image'):
            _load_init_image(path)

    def test_get_generation_pipe_preserves_text_to_image_without_seed(self) -> None:
        """Test that _get_generation_pipe returns the text-to-image pipe
        when no seed image is provided."""
        text_to_image_pipe = Mock()

        assert _get_generation_pipe(text_to_image_pipe, None) is text_to_image_pipe

    def test_get_generation_pipe_converts_loaded_pipeline_for_seed(self) -> None:
        """Test that _get_generation_pipe converts the text-to-image pipe
        to an image-to-image pipe when a seed image is provided."""
        text_to_image_pipe = Mock()
        image_to_image_pipe = Mock()
        init_image = Image.new('RGB', (8, 8))

        with patch(
            'pixel_gen.pixgen.AutoPipelineForImage2Image.from_pipe',
            return_value=image_to_image_pipe,
        ) as from_pipe:
            result = _get_generation_pipe(text_to_image_pipe, init_image)

        assert result is image_to_image_pipe
        from_pipe.assert_called_once_with(text_to_image_pipe)

    @pytest.mark.parametrize('strength', ['0', '-0.1', '1.1'])
    def test_cli_rejects_invalid_strength(self, strength: str) -> None:
        """Test that the CLI rejects invalid strength values."""
        result = CliRunner().invoke(
            generate,
            [
                '--prompt',
                'test prompt',
                '--strength',
                strength,
            ],
        )

        assert result.exit_code == 2
        assert 'Invalid value for' in result.output

    def test_cli_passes_seed_image_and_strength_to_generation(
        self,
        tmp_path: Path,
    ) -> None:
        """Test that the CLI correctly passes the seed image
        and strength to the generation pipeline."""
        seed_path = tmp_path / 'seed.png'
        Image.new('RGB', (8, 8)).save(seed_path)
        init_image = Image.new('RGB', (8, 8), (10, 20, 30))
        generated_image = Image.new('RGB', (8, 8), (40, 50, 60))
        text_pipe = Mock()
        image_pipe = Mock()
        image_pipe.return_value.images = [generated_image]

        with (
            patch('pixel_gen.pixgen.DEST_PATH', tmp_path / 'results'),
            patch('pixel_gen.pixgen._get_pipe', return_value=text_pipe) as get_pipe,
            patch(
                'pixel_gen.pixgen._load_init_image',
                return_value=init_image,
            ) as load_init_image,
            patch(
                'pixel_gen.pixgen.AutoPipelineForImage2Image.from_pipe',
                return_value=image_pipe,
            ) as from_pipe,
            patch('pixel_gen.pixgen._postprocess') as postprocess,
        ):
            (tmp_path / 'results').mkdir()
            result = CliRunner().invoke(
                generate,
                [
                    '--prompt',
                    'test prompt',
                    '--image',
                    str(seed_path),
                    '--strength',
                    '0.4',
                    '--steps',
                    '6',
                    '--cfg',
                    '1.25',
                ],
            )

        assert result.exit_code == 0, result.output
        get_pipe.assert_called_once_with(DiffusionModel.ART)
        load_init_image.assert_called_once_with(seed_path)
        from_pipe.assert_called_once_with(text_pipe)
        image_pipe.assert_called_once_with(
            prompt='test prompt',
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=6,
            guidance_scale=1.25,
            image=init_image,
            strength=0.4,
        )
        postprocess.assert_called_once()

    def test_cli_keeps_text_to_image_arguments_without_seed(
        self,
        tmp_path: Path,
    ) -> None:
        """Test that the CLI correctly keeps text-to-image arguments
        when no seed image is provided."""
        generated_image = Image.new('RGB', (8, 8), (40, 50, 60))
        text_pipe = Mock()
        text_pipe.return_value.images = [generated_image]

        with (
            patch('pixel_gen.pixgen.DEST_PATH', tmp_path / 'results'),
            patch('pixel_gen.pixgen._get_pipe', return_value=text_pipe),
            patch(
                'pixel_gen.pixgen.AutoPipelineForImage2Image.from_pipe',
            ) as from_pipe,
            patch('pixel_gen.pixgen._postprocess'),
        ):
            (tmp_path / 'results').mkdir()
            result = CliRunner().invoke(
                generate,
                [
                    '--prompt',
                    'test prompt',
                    '--steps',
                    '6',
                    '--cfg',
                    '1.25',
                ],
            )

        assert result.exit_code == 0, result.output
        from_pipe.assert_not_called()
        text_pipe.assert_called_once_with(
            prompt='test prompt',
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=6,
            guidance_scale=1.25,
        )
