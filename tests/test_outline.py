from pathlib import Path
from unittest.mock import Mock, call, patch

from PIL import Image

from pixel_gen.core.outline import add_outline, parse_color
from pixel_gen.core.pill_pixelating import pixelate
from pixel_gen.core.simplifying import simplificate
from pixel_gen.pixgen import _postprocess


def test_add_outline_preserves_source_pixels_and_adds_external_border(
    tmp_path: Path,
) -> None:
    """
    Test that add_outline preserves the original pixels and adds an external border.
    """
    source_path = tmp_path / 'source.png'
    source = Image.new('RGBA', (7, 7), (0, 0, 0, 0))
    for x in range(2, 5):
        for y in range(2, 5):
            source.putpixel((x, y), (100, 150, 200, 255))
    source.save(source_path)

    output_path = add_outline(source_path, color=(10, 20, 30, 255), width=1)

    with Image.open(output_path) as result:
        assert result.getpixel((3, 3)) == (100, 150, 200, 255)
        assert result.getpixel((1, 3)) == (10, 20, 30, 255)
        pixel = result.getpixel((0, 0))
        assert isinstance(pixel, tuple)
        assert pixel[3] == 0


def test_add_outline_uses_requested_width(tmp_path: Path) -> None:
    """
    Test that add_outline uses the requested width for the outline.
    """
    source_path = tmp_path / 'source.png'
    source = Image.new('RGBA', (9, 9), (0, 0, 0, 0))
    source.putpixel((4, 4), (255, 255, 255, 255))
    source.save(source_path)

    output_path = add_outline(source_path, width=2)

    with Image.open(output_path) as result:
        outlined_pixel = result.getpixel((2, 4))
        outside_pixel = result.getpixel((1, 4))
        assert isinstance(outlined_pixel, tuple)
        assert isinstance(outside_pixel, tuple)
        assert outlined_pixel[3] == 255
        assert outside_pixel[3] == 0


def test_add_outline_scales_width_for_pixel_art(tmp_path: Path) -> None:
    """
    Test that add_outline scales the outline width correctly for pixel art images.
    """
    source_path = tmp_path / 'source.png'
    source = Image.new('RGBA', (13, 13), (0, 0, 0, 0))
    source.putpixel((6, 6), (255, 255, 255, 255))
    source.save(source_path)

    output_path = add_outline(source_path, width=1, pixel_scale=3)

    with Image.open(output_path) as result:
        outlined_pixel = result.getpixel((3, 6))
        outside_pixel = result.getpixel((2, 6))
        assert isinstance(outlined_pixel, tuple)
        assert isinstance(outside_pixel, tuple)
        assert outlined_pixel[3] == 255
        assert outside_pixel[3] == 0


def test_add_outline_applies_color_alpha(tmp_path: Path) -> None:
    """
    Test that add_outline applies the specified color and alpha to the outline.
    """
    source_path = tmp_path / 'source.png'
    source = Image.new('RGBA', (5, 5), (0, 0, 0, 0))
    source.putpixel((2, 2), (255, 255, 255, 255))
    source.save(source_path)

    output_path = add_outline(source_path, color=(10, 20, 30, 128))

    with Image.open(output_path) as result:
        pixel = result.getpixel((1, 2))
        assert isinstance(pixel, tuple)
        assert pixel[3] == 128


def test_simplification_preserves_transparency(tmp_path: Path) -> None:
    """
    Test that simplificate preserves the transparency of the image.
    """
    source_path = tmp_path / 'source.png'
    source = Image.new('RGBA', (2, 1), (0, 0, 0, 0))
    source.putpixel((1, 0), (240, 20, 30, 128))
    source.save(source_path)

    output_path = simplificate(source_path, num=2)

    with Image.open(output_path) as result:
        assert result.mode == 'RGBA'
        assert list(result.getchannel('A').getdata()) == [0, 128]


def test_parse_color_supports_rgb_and_rgba() -> None:
    """
    Test that parse_color correctly interprets both RGB and RGBA hexadecimal strings.
    """
    assert parse_color('#1a2b3c') == (26, 43, 60, 255)
    assert parse_color('1a2b3c80') == (26, 43, 60, 128)


def test_pixelate_can_keep_pixel_grid_size(tmp_path: Path) -> None:
    """
    Test that pixelate can keep the pixel grid size when requested.
    """
    source_path = tmp_path / 'source.png'
    Image.new('RGBA', (208, 312)).save(source_path)

    paths = pixelate(source_path, keep_pixel_size=True)

    assert len(paths) == 4
    for path in paths:
        with Image.open(path) as result:
            assert result.size == (104, 104)


def test_pixelate_preserves_original_size_by_default(tmp_path: Path) -> None:
    """
    Test that pixelate preserves the original size of the image by default.
    """
    source_path = tmp_path / 'source.png'
    Image.new('RGBA', (208, 312)).save(source_path)

    paths = pixelate(source_path)

    for path in paths:
        with Image.open(path) as result:
            assert result.size == (208, 312)


def test_postprocess_outlines_every_final_pixelated_variant(tmp_path: Path) -> None:
    """
    Test that _postprocess applies outlines to every final pixelated variant.
    """
    source = tmp_path / 'source.png'
    removed = tmp_path / 'source_rmbg.png'
    simplified = tmp_path / 'source_rmbg_simplificate.png'
    initial_variants = [tmp_path / 'initial-1.png', tmp_path / 'initial-2.png']
    final_variants = [tmp_path / 'final-1.png', tmp_path / 'final-2.png']
    manager = Mock()
    Image.new('RGB', (104, 104)).save(source)

    with (
        patch('pixel_gen.pixgen.remove_bg', return_value=removed) as remove_bg,
        patch(
            'pixel_gen.pixgen.pixelate',
            side_effect=[initial_variants, final_variants],
        ) as pixelate,
        patch(
            'pixel_gen.pixgen.simplificate',
            return_value=simplified,
        ) as simplificate_image,
        patch(
            'pixel_gen.pixgen.add_outline',
            side_effect=[
                tmp_path / 'final-1-outline.png',
                tmp_path / 'final-2-outline.png',
            ],
        ) as outline_image,
    ):
        manager.attach_mock(remove_bg, 'remove_bg')
        manager.attach_mock(pixelate, 'pixelate')
        manager.attach_mock(simplificate_image, 'simplificate')
        manager.attach_mock(outline_image, 'add_outline')

        _postprocess(
            path_to_img=source,
            pill=True,
            keep_pixel_size=False,
            simple=4,
            rmbg=True,
            outline=True,
            outline_width=2,
            outline_color=(1, 2, 3, 4),
        )

    assert manager.mock_calls == [
        call.remove_bg(path_to_img=source),
        call.pixelate(path_to_img=removed, keep_pixel_size=False),
        call.simplificate(path_to_img=removed, num=4),
        call.pixelate(path_to_img=simplified, keep_pixel_size=False),
        call.add_outline(
            path_to_img=final_variants[0],
            color=(1, 2, 3, 4),
            width=2,
            pixel_scale=1,
        ),
        call.add_outline(
            path_to_img=final_variants[1],
            color=(1, 2, 3, 4),
            width=2,
            pixel_scale=1,
        ),
    ]
