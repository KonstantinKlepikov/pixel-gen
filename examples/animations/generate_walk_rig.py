from math import pi, sin
from pathlib import Path

from PIL import Image, ImageDraw

IMAGE_SIZE = (1024, 1024)
FRAME_COUNT = 8
LINE_WIDTH = 24
JOINT_RADIUS = 18
OUTPUT_DIR = Path(__file__).parent / 'poses'

BACKGROUND = (0, 0, 0)
LIMB_COLORS = (
    (255, 0, 0),
    (255, 85, 0),
    (255, 170, 0),
    (255, 255, 0),
    (170, 255, 0),
    (85, 255, 0),
    (0, 255, 0),
    (0, 255, 85),
    (0, 255, 170),
    (0, 255, 255),
    (0, 170, 255),
    (0, 85, 255),
    (0, 0, 255),
    (85, 0, 255),
    (170, 0, 255),
    (255, 0, 255),
    (255, 0, 170),
    (255, 0, 85),
)
Point = tuple[int, int]


def _point(x: float, y: float) -> Point:
    return round(x), round(y)


def _draw_pose(phase: float) -> Image.Image:
    image = Image.new('RGB', IMAGE_SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    stride = sin(phase)
    bounce = abs(sin(phase)) * 20

    head = _point(512, 175 + bounce)
    neck = _point(512, 285 + bounce)
    left_shoulder = _point(410, 315 + bounce)
    right_shoulder = _point(614, 315 + bounce)
    left_hip = _point(455, 560 + bounce)
    right_hip = _point(569, 560 + bounce)

    left_elbow = _point(350 - stride * 35, 470 + bounce)
    left_wrist = _point(410 + stride * 70, 595 + bounce)
    right_elbow = _point(674 + stride * 35, 470 + bounce)
    right_wrist = _point(614 - stride * 70, 595 + bounce)

    left_knee = _point(425 - stride * 95, 730 + bounce)
    left_ankle = _point(430 - stride * 150, 925)
    right_knee = _point(599 + stride * 95, 730 + bounce)
    right_ankle = _point(594 + stride * 150, 925)

    joints = (
        head,
        neck,
        left_shoulder,
        right_shoulder,
        left_elbow,
        right_elbow,
        left_wrist,
        right_wrist,
        left_hip,
        right_hip,
        left_knee,
        right_knee,
        left_ankle,
        right_ankle,
    )
    limbs = (
        (head, neck),
        (neck, left_shoulder),
        (neck, right_shoulder),
        (left_shoulder, left_elbow),
        (left_elbow, left_wrist),
        (right_shoulder, right_elbow),
        (right_elbow, right_wrist),
        (neck, left_hip),
        (neck, right_hip),
        (left_hip, right_hip),
        (left_hip, left_knee),
        (left_knee, left_ankle),
        (right_hip, right_knee),
        (right_knee, right_ankle),
    )

    for index, (start, end) in enumerate(limbs):
        draw.line((start, end), fill=LIMB_COLORS[index], width=LINE_WIDTH)
    for index, joint in enumerate(joints):
        x, y = joint
        color = LIMB_COLORS[(index + 2) % len(LIMB_COLORS)]
        draw.ellipse(
            (
                x - JOINT_RADIUS,
                y - JOINT_RADIUS,
                x + JOINT_RADIUS,
                y + JOINT_RADIUS,
            ),
            fill=color,
        )
    return image


def main() -> None:
    """Generate an eight-frame walking pose rig."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for index in range(FRAME_COUNT):
        phase = 2 * pi * index / FRAME_COUNT
        _draw_pose(phase).save(OUTPUT_DIR / f'walk_{index:03d}.png')
    print(f'Generated {FRAME_COUNT} pose frames in {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
