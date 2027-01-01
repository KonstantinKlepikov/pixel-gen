import pathlib

PROJECT_PATH = pathlib.Path(__file__).resolve().parents[2]
MODELS_CACHE_PATH = PROJECT_PATH / 'infra' / 'models'

# main settings
MODEL_ID = 'stabilityai/stable-diffusion-xl-base-1.0'
LORA_ID = 'latent-consistency/lcm-lora-sdxl'
NEGATIVE_PROMPT = '3d render, realistic'
DEST_PATH = pathlib.Path('results/')
PIXELATED_SIZE = 104
INIT_IMAGE_SIZE = 1024

# animation settings
CONTROLNET_MODEL_ID = 'thibaud/controlnet-openpose-sdxl-1.0'
IP_ADAPTER_MODEL_ID = 'h94/IP-Adapter'
IP_ADAPTER_WEIGHT = 'ip-adapter_sdxl.bin'
