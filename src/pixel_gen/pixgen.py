import datetime
from enum import Enum, member
from pathlib import Path
from typing import Any

import click
import torch
from diffusers import AutoPipelineForImage2Image
from loguru import logger
from PIL import Image, ImageOps

from .background import remove_bg
from .constants import DEST_PATH, NEGATIVE_PROMPT
from .outline import add_outline, parse_color
from .pill_pixelating import PIXELATED_SIZE, pixelate
from .pixel_art_xl import get_pipe as art_pipe
from .pixel_party_xl import get_pipe as party_pipe
from .simplifying import simplificate

INIT_IMAGE_SIZE = 1024


class DiffusionModel(Enum):
    ART = member(art_pipe)
    PARTY = member(party_pipe)


def _get_pipe(model: DiffusionModel):
    """Return the callable pipe associated with the given diffusion model."""
    return model.value()


def _load_init_image(path_to_img: Path) -> Image.Image:
    """Load an image from the given path and normalize it to RGB format."""
    try:
        with Image.open(path_to_img) as source:
            normalized = ImageOps.exif_transpose(source).convert('RGBA')
            background = Image.new('RGBA', normalized.size, (255, 255, 255, 255))
            background.alpha_composite(normalized)
            rgb_image = background.convert('RGB')
            return ImageOps.pad(
                rgb_image,
                (INIT_IMAGE_SIZE, INIT_IMAGE_SIZE),
                method=Image.Resampling.LANCZOS,
                color='white',
            )
    except OSError as error:
        raise click.BadParameter(
            f'Cannot read image: {error}',
            param_hint='--image',
        ) from error


def _get_generation_pipe(pipe, init_image: Image.Image | None) -> Any:
    """Return the appropriate generation pipe based on whether
    an initial image is provided."""
    if init_image is None:
        return pipe
    return AutoPipelineForImage2Image.from_pipe(pipe)


def _get_pixel_scale(
    path_to_img: Path,
    pill: bool,
    keep_pixel_size: bool,
) -> int:
    """Determine the pixel scale for the given image based on PILL settings."""
    if not pill or keep_pixel_size:
        return 1

    with Image.open(path_to_img) as image:
        return max(1, min(image.size) // PIXELATED_SIZE)


def _postprocess(
    path_to_img: Path,
    pill: bool,
    keep_pixel_size: bool,
    simple: int,
    rmbg: bool,
    outline: bool,
    outline_width: int,
    outline_color: tuple[int, int, int, int],
) -> None:
    pixel_scale = _get_pixel_scale(path_to_img, pill, keep_pixel_size)

    if rmbg:
        path_to_img = remove_bg(path_to_img=path_to_img)
        logger.info('Background removed')

    final_paths = [path_to_img]
    if pill:
        final_paths = pixelate(
            path_to_img=path_to_img,
            keep_pixel_size=keep_pixel_size,
        )
        logger.info('Pixelated after background removal')
    if simple > 1:
        path_to_img = simplificate(path_to_img=path_to_img, num=simple)
        logger.info('Simplificated')
    if pill:
        final_paths = pixelate(
            path_to_img=path_to_img,
            keep_pixel_size=keep_pixel_size,
        )
        logger.info('Pixelated after simplification')
    elif simple > 1:
        final_paths = [path_to_img]

    if outline:
        for path in final_paths:
            path_to_outline = add_outline(
                path_to_img=path,
                color=outline_color,
                width=outline_width,
                pixel_scale=pixel_scale,
            )
            logger.info(f'Outline added on path {path_to_outline}')


@click.command()
@click.option('--count', default=1, help='Number of generated images. Default to 1')
@click.option('--steps', default=8, help='Number of inference steps. Default to 8')
@click.option(
    '--cfg',
    type=click.FLOAT,
    default=1.5,
    help=(
        'How closely the model follows the prompt. Typically between 0.0 and 2.0. '
        'Default to 1.5'
    ),
)
@click.option('-pill', is_flag=True, help='Use PILL pixelating')
@click.option(
    '-keep',
    is_flag=True,
    help=f'Save pixelated images at {PIXELATED_SIZE}x{PIXELATED_SIZE}',
)
@click.option('-rmbg', is_flag=True, help='Remove background')
@click.option(
    '--simple',
    default=1,
    help='Number for PILL simplification pallete. Default to 1 (no changes)',
)
@click.option('-outline', is_flag=True, help='Add an outline to final images')
@click.option(
    '--outline-width',
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help='Outline width in pixels',
)
@click.option(
    '--outline-color',
    default='#000000',
    show_default=True,
    help='Outline color in RGB or RGBA hexadecimal format',
)
@click.option(
    '--model',
    type=click.Choice(DiffusionModel, case_sensitive=False),
    default=DiffusionModel.ART,
    help='Available Model. Default to ART',
)
@click.option(
    '--prompt',
    default=(
        'christmas tree, presents under it and happy plumber mario, pixelart, isometric'
    ),
    prompt='Your prompt',
)
@click.option(
    '--image',
    'path_to_init_image',
    type=click.Path(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
    help='Optional seed image for image-to-image generation.',
)
@click.option(
    '--strength',
    type=click.FloatRange(min=0.0, max=1.0, min_open=True),
    default=0.65,
    show_default=True,
    help='How strongly to transform the seed image. Only used with --image.',
)
def generate(
    count: int,
    prompt: str,
    path_to_init_image: Path | None,
    strength: float,
    steps: int,
    pill: bool,
    keep: bool,
    simple: int,
    rmbg: bool,
    outline: bool,
    outline_width: int,
    outline_color: str,
    cfg: float,
    model: DiffusionModel,
):
    parsed_outline_color = (0, 0, 0, 255)
    if outline:
        try:
            parsed_outline_color = parse_color(outline_color)
        except ValueError as error:
            message = f'Invalid value for --outline-color: {error}'
            raise click.UsageError(message) from error

    init_image = (
        _load_init_image(path_to_init_image) if path_to_init_image is not None else None
    )

    pipe = _get_pipe(model)
    pipe.to(device='cuda', dtype=torch.float16)
    generation_pipe = _get_generation_pipe(pipe, init_image)

    dt = f'{datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")}'
    p = DEST_PATH / dt
    p.mkdir()

    logger.add(p / 'gen.log')
    logger.info(f'Prompt: {prompt}')
    logger.info(f'Model: {model.name}')
    if path_to_init_image is not None:
        logger.info(f'Seed image: {path_to_init_image}')
        logger.info(
            f'Seed image size: {init_image.width}x{init_image.height}'
            if init_image is not None
            else 'Seed image size: unavailable'
        )
    logger.info(
        'Parameters: '
        f'{count=}, {steps=}, {pill=}, {keep=}, {simple=}, {outline=}, '
        f'{outline_width=}, {outline_color=}, {cfg=}, {strength=}'
    )

    for i in range(count):
        generation_args = {
            'prompt': prompt,
            'negative_prompt': NEGATIVE_PROMPT,
            'num_inference_steps': steps,
            'guidance_scale': cfg,
        }
        if init_image is not None:
            effective_steps = int(steps * strength)
            if effective_steps > 8:
                logger.warning(
                    'LCM image-to-image uses '
                    f'{effective_steps} effective denoising steps; values above 8 '
                    'may produce unstable output'
                )
            generation_args['image'] = init_image
            generation_args['strength'] = strength

        image = generation_pipe(
            **generation_args,
        ).images[0]

        path_to_img = p / f'{i}.png'
        image.save(path_to_img)
        logger.info(f'Image {i} on path {path_to_img}')

        _postprocess(
            path_to_img=path_to_img,
            pill=pill,
            keep_pixel_size=keep,
            simple=simple,
            rmbg=rmbg,
            outline=outline,
            outline_width=outline_width,
            outline_color=parsed_outline_color,
        )


if __name__ == '__main__':
    generate()
