from PIL import Image
from pydantic import BaseModel, ConfigDict

from pixel_gen.pipe import DiffusionModel


class PoseFrame(BaseModel):
    """Describe one pose frame and its registration anchor."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    index: int
    image: Image.Image
    path: str
    anchor: tuple[int, int]


class AnimationRig(BaseModel):
    """Describe an animation rig loaded from a manifest."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    fps: int
    loop: bool
    sprite_size: tuple[int, int]
    frames: list[PoseFrame]


class SpriteGenerationConfig(BaseModel):
    """Describe model-independent sprite generation options."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt: str
    negative_prompt: str
    seed: int
    steps: int
    guidance_scale: float
    control_strength: float
    ip_adapter_scale: float = 0.7
    image: Image.Image | None = None
    model: DiffusionModel = DiffusionModel.PARTY
