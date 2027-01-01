import datetime
from pathlib import Path

import click
from loguru import logger

from .animation.controlnet import ControlNetSpriteGenerator
from .animation.generator import generate_sprite_frames
from .animation.models import SpriteGenerationConfig
from .animation.postprocess import process_sprite_frames
from .animation.rig import AnimationRigError, load_rig
from .animation.spritesheet import save_sprite_sheet
from .constants import DEST_PATH, MODELS_CACHE_PATH, NEGATIVE_PROMPT
from .core.outline import parse_color
from .pipe import DiffusionModel
from .pixgen import _get_pipe, _load_init_image


@click.command()
@click.option(
    '--rig',
    'rig_path',
    required=True,
    type=click.Path(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
    help='YAML animation rig manifest.',
)
@click.option('--prompt', required=True, prompt='Your prompt')
@click.option(
    '--negative-prompt',
    default=(
        f'{NEGATIVE_PROMPT}, multiple characters, extra limbs, different clothes, '
        'cropped body'
    ),
    show_default=True,
)
@click.option(
    '--reference',
    'reference_path',
    type=click.Path(
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        path_type=Path,
    ),
    help='Optional base character image. It skips base-frame generation.',
)
@click.option('--seed', type=int, default=42, show_default=True)
@click.option('--steps', type=click.IntRange(min=1), default=8, show_default=True)
@click.option(
    '--cfg',
    type=click.FloatRange(min=0.0),
    default=1.5,
    show_default=True,
)
@click.option(
    '--control-strength',
    type=click.FloatRange(min=0.0, max=2.0),
    default=0.8,
    show_default=True,
)
@click.option(
    '--ip-adapter-scale',
    type=click.FloatRange(min=0.0, max=1.0),
    default=0.7,
    show_default=True,
)
@click.option(
    '--palette',
    type=click.IntRange(min=1, max=256),
    default=16,
    show_default=True,
    help='Shared palette size. Use 1 to disable quantization.',
)
@click.option('--columns', type=click.IntRange(min=1), default=None)
@click.option('-rmbg', is_flag=True, help='Remove background from every frame.')
@click.option('-outline', is_flag=True, help='Add an outline to every frame.')
@click.option(
    '--outline-width',
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
)
@click.option('--outline-color', default='#000000', show_default=True)
@click.option(
    '--model',
    type=click.Choice(DiffusionModel, case_sensitive=False),
    default=DiffusionModel.PARTY,
)
@click.option('--device', default='cuda', show_default=True)
def generate_sprites(
    rig_path: Path,
    prompt: str,
    negative_prompt: str,
    reference_path: Path | None,
    seed: int,
    steps: int,
    cfg: float,
    control_strength: float,
    ip_adapter_scale: float,
    palette: int,
    columns: int | None,
    rmbg: bool,
    outline: bool,
    outline_width: int,
    outline_color: str,
    model: DiffusionModel,
    device: str,
) -> None:
    """Generate a consistent animated sprite set from a pose rig."""
    try:
        rig = load_rig(rig_path)
    except AnimationRigError as error:
        raise click.BadParameter(str(error), param_hint='--rig') from error
    parsed_outline_color = (0, 0, 0, 255)
    if outline:
        try:
            parsed_outline_color = parse_color(outline_color)
        except ValueError as error:
            message = f'Invalid value for --outline-color: {error}'
            raise click.UsageError(message) from error

    reference_image = (
        _load_init_image(reference_path) if reference_path is not None else None
    )
    timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    output_dir = DEST_PATH / f'{timestamp}_sprites'
    output_dir.mkdir(parents=True)
    logger.add(output_dir / 'gen.log')
    logger.info(f'Rig: {rig_path}')
    logger.info(f'Animation: {rig.name}, {len(rig.frames)} frames')
    logger.info(f'Prompt: {prompt}')
    logger.info(f'Model: {model.name}')

    config = SpriteGenerationConfig(
        prompt=f'{prompt}, full body, centered, consistent character, game sprite',
        negative_prompt=negative_prompt,
        seed=seed,
        steps=steps,
        guidance_scale=cfg,
        control_strength=control_strength,
        ip_adapter_scale=ip_adapter_scale,
        image=reference_image,
        model=model,
    )
    backend = ControlNetSpriteGenerator(
        base_pipe=_get_pipe(model),
        cache_dir=MODELS_CACHE_PATH,
        device=device,
    )
    frames, reference_image = generate_sprite_frames(
        backend=backend,
        rig=rig,
        config=config,
        output_dir=output_dir / 'raw',
    )
    reference_image.save(output_dir / 'base.png')

    processed_paths = process_sprite_frames(
        frames=frames,
        rig=rig,
        output_dir=output_dir / 'processed',
        palette_colors=palette,
        rmbg=rmbg,
        outline=outline,
        outline_width=outline_width,
        outline_color=parsed_outline_color,
    )
    sheet_path, metadata_path = save_sprite_sheet(
        frame_paths=processed_paths,
        rig=rig,
        output_dir=output_dir,
        columns=columns,
    )
    click.echo(f'Spritesheet: {sheet_path}')
    click.echo(f'Metadata: {metadata_path}')


if __name__ == '__main__':
    generate_sprites()
