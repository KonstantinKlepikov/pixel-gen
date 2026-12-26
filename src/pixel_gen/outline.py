from pathlib import Path

from PIL import Image, ImageChops, ImageFilter


def parse_color(value: str) -> tuple[int, int, int, int]:
    """
    Parse a hexadecimal color string into an RGBA tuple.

    Args:
        value: A string representing the color in RGB or RGBA hexadecimal format.

    Returns:
        A tuple of four integers representing the RGBA color.
    """
    color = value.removeprefix('#')
    if len(color) not in (6, 8):
        raise ValueError('outline color must use RGB or RGBA hexadecimal format')

    try:
        channels = tuple(
            int(color[index : index + 2], 16)  # noqa: E203
            for index in range(0, len(color), 2)
        )
    except ValueError as error:
        raise ValueError(
            'outline color contains invalid hexadecimal characters'
        ) from error

    if len(channels) == 3:
        return channels[0], channels[1], channels[2], 255

    return channels[0], channels[1], channels[2], channels[3]


def add_outline(
    path_to_img: Path,
    color: tuple[int, int, int, int] = (0, 0, 0, 255),
    width: int = 1,
    pixel_scale: int = 1,
) -> Path:
    """
    Add an outline to the image at the specified path.

    Args:
        path_to_img: Path to the source image.
        color: RGBA color of the outline.
        width: Width of the outline.
        pixel_scale: Scale factor for pixel art images.

    Returns:
        Path to the image with the added outline.
    """
    if width < 1:
        raise ValueError('outline width must be positive')
    if pixel_scale < 1:
        raise ValueError('pixel scale must be positive')

    output_path = path_to_img.with_name(f'{path_to_img.stem}_outline.png')

    with Image.open(path_to_img) as source:
        image = source.convert('RGBA')

    alpha = image.getchannel('A')
    output_width = width * pixel_scale
    expanded_alpha = alpha.filter(ImageFilter.MaxFilter(output_width * 2 + 1))
    outline_alpha = ImageChops.subtract(expanded_alpha, alpha)
    color_alpha = Image.new('L', image.size, color[3])
    outline_alpha = ImageChops.multiply(outline_alpha, color_alpha)

    outline_image = Image.new('RGBA', image.size, color)
    outline_image.putalpha(outline_alpha)
    result = Image.alpha_composite(outline_image, image)
    result.save(output_path)

    return output_path
