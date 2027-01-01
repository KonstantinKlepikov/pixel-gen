# pixel-gen

Now we generate a pixel images.

## Dependencies

```txt
# .python-version

3.12.5
```

```toml
# poetry.toml

virtualenvs.create = true
virtualenvs.prefer-active-python = true
# ... some other variables
```

## Run

```bash
generate \
    --count=3 \
    --steps=20 \
    -pill \
    --simple=12 \
    -rmbg \
    -outline \
    -keep \
    --image=examples/robot_01.jpeg \
    --strength=0.65 \
    --model=PARTY \
    --prompt="The small agressive robot with weapon, big size, pixelart"
```

```bash
generate --image=examples/robot01.jpeg --strength=0.65 --prompt="The small agressive robot with tentacles, big size, pixelart"
```

Flags:

- `--count` Number of generated images. Default to 1.
- `--steps` Number of inference steps. Default to 8
- `--cfg` How closely the model follows the prompt. Typically between 0.0 and 2.0. Default to 1.5. Default to 1.5
- `--image` Optional seed image for image-to-image generation
- `--strength` Transformation strength for the seed image, greater than 0.0 and at most 1.0. Default to 0.65
- `-pill` Use PILL pixelating
- `-keep` Save pixelated outputs at 104×104 instead of restoring the original image dimensions
- `-rmbg` Remove background
- `--simple` Number for PILL simplification pallete. Default to 1 (no changes)
- `-outline` Add an outline to the final image variants
- `--outline-width` Outline width in pixels. Default to 1
- `--outline-color` Outline color in RGB or RGBA hexadecimal format. Default to `#000000`
- `--model` Available Model (ART, PARTY). Default to ART.

## Animated sprites

Animated sprite generation uses an ordered pose rig, SDXL ControlNet, and IP-Adapter.
The first generated frame defines the character appearance. All remaining frames use
it as a reference, while the pose rig controls movement.

Create a YAML manifest with pose images of equal dimensions:

```yaml
name: walk
fps: 8
loop: true
sprite_size: [64, 64]
frames:
  - pose: poses/walk_000.png
    anchor: [512, 960]
  - pose: poses/walk_001.png
    anchor: [512, 960]
  - pose: poses/walk_002.png
    anchor: [512, 960]
```

Pose paths are relative to the manifest. The anchor is the registration point in
pose-image coordinates, normally at the character's feet. Processed frames are
aligned to the same bottom-center anchor. All frames share one quantized palette.

Generate an animation:

```bash
generate-sprites \
    --rig examples/animations/walk.yaml \
    --prompt "small red-armored robot with a cannon, side view" \
    --seed 42 \
    --steps 8 \
    --palette 16 \
    -rmbg \
    -outline
```

Use `--reference character.png` to skip generation of the base character and use an
existing design for every frame. ControlNet pose strength and reference-image
strength are configured independently with `--control-strength` and
`--ip-adapter-scale`.

Each run creates raw frames, processed frames, a spritesheet, and JSON metadata under
`results/sprites_<timestamp>/`. The metadata includes dimensions, frame count, FPS,
loop state, sheet columns, and per-frame anchors.

When `--outline` is enabled, the outline is applied after background removal, palette simplification, and the final pixelization step.
Transparent backgrounds are preserved.
For pixelated outputs, outline width is measured in pixel-art cells.

When `--image` is omitted, generation continues in the original text-to-image mode. Seed images are oriented using their EXIF metadata, converted to RGB,
and transparent pixels are composited onto white. The image is fitted into a 1024×1024 SDXL canvas with white padding before inference.

For the LCM-based image-to-image pipeline, use a moderate total step count. For example, `--steps=8 --strength=0.65` produces about five effective
denoising steps. Values above eight effective steps (`steps × strength`) may be unstable.

Current used:

- `stabilityai/stable-diffusion-xl-base-1.0` + `nerijs/pixel-art-xl`. [pixel-art-xl](https://huggingface.co/nerijs/pixel-art-xl)
- [Pixel Party XL](https://huggingface.co/pixelparty/pixel-party-xl) This is a full model training for better pixel art adherence based on SDXL. Feel free to use this model for your own projects, but please do not host it. `stabilityai/stable-diffusion-xl-base-1.0` + `nerijs/pixel-party-xl`

## Research

- [Pixel-art icon model](https://huggingface.co/azyg0s/pixelart-50m) A small text-to-image model that draws 32×32 RGBA pixel-art game icons with transparent backgrounds.
- [pixel-art-3.5L](https://huggingface.co/nerijs/pixel-art-3.5L) LoRa aimed to produce pixel perfect and grid aligned 128x128 outputs for Stable Diffusion 3.5 Large.
- [pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5](https://huggingface.co/artificialguybr/pixelartredmond-1-5v-pixel-art-loras-for-sd-1-5)
- [more models](https://huggingface.co/models?other=pixel+art)

## Models cache

When the generator is run for the first time, Hugging Face models are automatically downloaded to `infra/models/`. Subsequent runs use this local cache, avoiding the need to re-download existing files. The directory containing the model weights is excluded from Git. The background removal model file is also downloaded to `infra/models/rembg/` the first time the `-rmbg` flag is used.

To force execution without any network requests (once the cache has been populated):

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## Check

`make check`
