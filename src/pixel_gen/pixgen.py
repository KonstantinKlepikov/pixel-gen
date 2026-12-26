import datetime
from enum import Enum, member
from pathlib import Path

import click
import torch
from loguru import logger
from PIL import Image

from .background import remove_bg
from .constants import DEST_PATH, NEGATIVE_PROMPT
from .outline import add_outline, parse_color
from .pill_pixelating import PIXELATED_SIZE, pixelate
from .pixel_art_xl import get_pipe as art_pipe
from .pixel_party_xl import get_pipe as party_pipe
from .simplifying import simplificate


class DiffusionModel(Enum):
    ART = member(art_pipe)
    PARTY = member(party_pipe)


def _get_pixel_scale(
    path_to_img: Path,
    pill: bool,
    keep_pixel_size: bool,
) -> int:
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
def generate(
    count: int,
    prompt: str,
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

    pipe = model.value()
    pipe.to(device='cuda', dtype=torch.float16)

    dt = f'{datetime.datetime.now().strftime("%Y-%m-%d_%H:%M:%S")}'
    p = DEST_PATH / dt
    p.mkdir()

    logger.add(p / 'gen.log')
    logger.info(f'Prompt: {prompt}')
    logger.info(f'Model: {model.name}')
    logger.info(
        'Parameters: '
        f'{count=}, {steps=}, {pill=}, {keep=}, {simple=}, {outline=}, '
        f'{outline_width=}, {outline_color=}, {cfg=}'
    )

    for i in range(count):
        image = pipe(
            prompt=(prompt),
            negative_prompt=NEGATIVE_PROMPT,
            num_inference_steps=steps,
            guidance_scale=cfg,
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
