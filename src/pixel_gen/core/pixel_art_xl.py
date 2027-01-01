# https://huggingface.co/nerijs/pixel-art-xl
from functools import lru_cache

from diffusers import DiffusionPipeline, LCMScheduler

from ..constants import LORA_ID, MODEL_ID, MODELS_CACHE_PATH


@lru_cache
def get_pipe():
    """
    Get a cached DiffusionPipeline for the Pixel Art XL model with LoRA adapters loaded.

    Returns:
        A DiffusionPipeline object configured with the Pixel Art XL model
        and LoRA adapters.
    """
    MODELS_CACHE_PATH.mkdir(parents=True, exist_ok=True)
    pipe = DiffusionPipeline.from_pretrained(
        MODEL_ID,
        variant='fp16',
        cache_dir=MODELS_CACHE_PATH,
    )
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

    pipe.load_lora_weights(
        LORA_ID,
        adapter_name='lora',
        cache_dir=MODELS_CACHE_PATH,
    )
    pipe.load_lora_weights(
        'nerijs/pixel-art-xl',
        weight_name='pixel-art-xl.safetensors',
        adapter_name='pixel',
        cache_dir=MODELS_CACHE_PATH,
    )

    pipe.set_adapters(['lora', 'pixel'], adapter_weights=[1.0, 1.2])
    return pipe
