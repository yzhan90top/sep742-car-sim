# SEP742 Dual-Boundary RC Car Simulation

**English** · [简体中文](README.zh-CN.md)

This desktop simulation runs the SEP742 self-driving car's lane perception and path planner on synthetic camera frames. The RC car follows two white tape boundaries on an S-curve. Each simulated steering and throttle command changes what the camera sees in the next frame.

[![Chase view and annotated onboard camera showing the RC car on a two-boundary track](media/preview.jpg)](media/sep742-demo.mp4)

[Watch or download the 17-second MP4](media/sep742-demo.mp4)

## How it works

1. A virtual camera projects a textured floor and two white tape boundaries into an image.
2. SEP742 crops the region of interest and detects tape using an HSV mask, Canny edges and Hough line segments. It samples horizontal bands to estimate the lane boundaries and steering target.
3. The SEP742 planner converts the target into steering and throttle commands. A kinematic bicycle model advances the vehicle with simplified steering and acceleration lag.
4. The renderer records a 3D chase view alongside the annotated onboard camera and controller outputs.

Blue and orange markers show detected left and right boundaries. Green dots show the estimated driving path. The green cross marks the horizontal steering target. The default strategy follows the left boundary with a 180-pixel offset when visible. Under perspective, the same offset can place far-away reference points close to the right boundary even when both tapes are detected. Use `--midpoint` to compare the existing SEP742 midpoint strategy.

## Run locally

Tested with Python 3.12 on Apple Silicon macOS. The lane detection and planning code is included. After cloning this repository, run from its root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python sep742_demo.py
```

The default output is `outputs/sep742-demo.mp4`. To compare the midpoint strategy:

```bash
python sep742_demo.py --midpoint --output outputs/midpoint.mp4
```

## Source files

- [Camera interface](autonomy/camera.py) defines the frames passed to the vision pipeline.
- [Lane detection](autonomy/perception.py) estimates the tape boundaries and steering target.
- [Path planner](autonomy/planning.py) converts the target into steering and throttle.
- [Simulation and recording](sep742_demo.py) runs the closed loop and saves the video.
- [3D renderer](rc_render.py) draws the car and chase view.

The camera, perception and planning modules were originally developed for the SEP742 team project and are included here.

## Simulation scope

The renderer uses Python, NumPy and OpenCV, with ImageIO for recording. The scene supplies RGB only. The steering lag, acceleration lag and vehicle dimensions are demonstration parameters. Depth-based obstacle detection and real servo, motor and tire behavior require separate validation.
