import pathlib

PROJECT_PATH = pathlib.Path(__file__).resolve().parents[2]
MODELS_CACHE_PATH = PROJECT_PATH / 'infra' / 'models'

MODEL_ID = 'stabilityai/stable-diffusion-xl-base-1.0'
LORA_ID = 'latent-consistency/lcm-lora-sdxl'
NEGATIVE_PROMPT = '3d render, realistic'
DEST_PATH = pathlib.Path('results/')
