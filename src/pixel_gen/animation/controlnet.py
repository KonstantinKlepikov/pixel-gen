from pathlib import Path
from typing import Any

import torch
from diffusers import ControlNetModel, StableDiffusionXLControlNetPipeline
from PIL import Image

from pixel_gen.constants import (
    CONTROLNET_MODEL_ID,
    IP_ADAPTER_MODEL_ID,
    IP_ADAPTER_WEIGHT,
)

from .models import SpriteGenerationConfig


class ControlNetSpriteGenerator:
    """Generate consistent frames with SDXL ControlNet and IP-Adapter."""

    def __init__(
        self,
        base_pipe: Any,
        cache_dir: Path,
        controlnet_model_id: str = CONTROLNET_MODEL_ID,
        ip_adapter_model_id: str = IP_ADAPTER_MODEL_ID,
        ip_adapter_weight: str = IP_ADAPTER_WEIGHT,
        device: str = 'cuda',
    ) -> None:
        """Create a lazy sprite frame generator.

        Args:
            base_pipe: Existing SDXL pipeline containing pixel-art adapters.
            cache_dir: Shared Hugging Face model cache.
            controlnet_model_id: OpenPose ControlNet model identifier.
            ip_adapter_model_id: SDXL IP-Adapter repository identifier.
            ip_adapter_weight: IP-Adapter weight filename.
            device: Torch device used for generation.
        """
        self.base_pipe = base_pipe
        self.cache_dir = cache_dir
        self.controlnet_model_id = controlnet_model_id
        self.ip_adapter_model_id = ip_adapter_model_id
        self.ip_adapter_weight = ip_adapter_weight
        self.device = device
        self._pipe: Any | None = None
        self._ip_adapter_loaded = False

    def _get_pipe(self) -> Any:
        """Get or create the SDXL ControlNet pipeline."""
        if self._pipe is not None:
            return self._pipe
        controlnet = ControlNetModel.from_pretrained(
            self.controlnet_model_id,
            torch_dtype=torch.float16,
            cache_dir=self.cache_dir,
        )
        self._pipe = StableDiffusionXLControlNetPipeline.from_pipe(
            self.base_pipe,
            controlnet=controlnet,
        )
        self._configure_memory(self._pipe)
        return self._pipe

    def _configure_memory(self, pipe: Any) -> None:
        """Configure memory optimizations for the pipeline."""
        pipe.enable_vae_slicing()
        pipe.enable_vae_tiling()
        if self.device.startswith('cuda'):
            pipe.enable_model_cpu_offload(device=self.device)
            return
        pipe.to(device=self.device, dtype=torch.float32)

    def _load_reference_adapter(
        self,
        pipe: Any,
        scale: float,
    ) -> None:
        """
        Load the IP-Adapter reference model if not already loaded
        and set its scale.
        """
        if not self._ip_adapter_loaded:
            pipe.disable_attention_slicing()
            pipe.load_ip_adapter(
                self.ip_adapter_model_id,
                subfolder='sdxl_models',
                weight_name=self.ip_adapter_weight,
                cache_dir=self.cache_dir,
            )
            self._ip_adapter_loaded = True
            if self.device.startswith('cuda'):
                pipe.enable_model_cpu_offload(device=self.device)
        pipe.set_ip_adapter_scale(scale)

    def generate(
        self,
        config: SpriteGenerationConfig,
        pose: Image.Image,
        reference: Image.Image | None,
        seed: int,
    ) -> Image.Image:
        """Generate one frame from a pose and optional visual reference.

        Args:
            config: Shared generation configuration.
            pose: OpenPose or pose-color control image.
            reference: Optional image defining character identity.
            seed: Random seed shared by the animation sequence.

        Returns:
            Generated full-resolution frame.
        """
        pipe = self._get_pipe()
        generation_args: dict[str, Any] = {
            'prompt': config.prompt,
            'negative_prompt': config.negative_prompt,
            'image': pose.convert('RGB'),
            'num_inference_steps': config.steps,
            'guidance_scale': config.guidance_scale,
            'controlnet_conditioning_scale': config.control_strength,
            'generator': torch.Generator(device=self.device).manual_seed(seed),
        }
        if reference is not None:
            self._load_reference_adapter(pipe, config.ip_adapter_scale)
            generation_args['ip_adapter_image'] = reference.convert('RGB')
        return pipe(**generation_args).images[0]
