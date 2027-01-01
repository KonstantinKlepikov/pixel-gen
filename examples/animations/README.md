# Walking Animation Example

This directory contains an eight-frame OpenPose-style walking rig for testing the
animated sprite pipeline.

Run the animation generator from the project root:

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

For a more stable character identity, provide an existing image with `--reference`:

```bash
generate-sprites \
    --rig examples/animations/walk.yaml \
    --reference examples/robot_01.jpeg \
    --prompt "small red-armored robot with a cannon, side view" \
    --seed 42 \
    --steps 8 \
    --palette 16 \
    -rmbg \
    -outline
```

The pose PNG files can be regenerated with:

```bash
.venv/bin/python examples/animations/generate_walk_rig.py
```
