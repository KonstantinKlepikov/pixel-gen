from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class PoseFrame:
    """Describe one pose frame and its registration anchor."""

    index: int
    image: Image.Image
    path: str
    anchor: tuple[int, int]


@dataclass(frozen=True)
class AnimationRig:
    """Describe an animation rig loaded from a manifest."""

    name: str
    fps: int
    loop: bool
    sprite_size: tuple[int, int]
    frames: list[PoseFrame]


@dataclass(frozen=True)
class SpriteGenerationConfig:
    """Describe model-independent sprite generation options."""

    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    control_strength: float
    ip_adapter_scale: float = 0.7
    image: Image.Image | None = None
    model: str = 'PARTY'
