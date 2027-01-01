# https://huggingface.co/pixelparty/pixel-party-xl
from functools import lru_cache

import torch
from diffusers import DiffusionPipeline, LCMScheduler, UNet2DConditionModel

from ..constants import LORA_ID, MODEL_ID, MODELS_CACHE_PATH


@lru_cache
def get_pipe():
    """
    Get a cached DiffusionPipeline for the Pixel Party XL model
    with LoRA adapters loaded.

    Returns:
        A DiffusionPipeline object configured with the Pixel Party XL model
        and LoRA adapters.
    """
    MODELS_CACHE_PATH.mkdir(parents=True, exist_ok=True)
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        unet=UNet2DConditionModel.from_pretrained(
            'pixelparty/pixel-party-xl',
            torch_dtype=torch.float16,
            cache_dir=MODELS_CACHE_PATH,
        ),
        use_safetensors=True,
        variant='fp16',
        cache_dir=MODELS_CACHE_PATH,
    )
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

    pipe.load_lora_weights(
        LORA_ID,
        adapter_name='lora',
        cache_dir=MODELS_CACHE_PATH,
    )
    pipe.set_adapters(['lora'], adapter_weights=[1.0])
    return pipe
