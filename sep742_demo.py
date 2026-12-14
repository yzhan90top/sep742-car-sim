"""Render a camera-in-the-loop demo using the SEP742 detector and planner."""
import argparse
import math
from pathlib import Path
import sys

import cv2
import imageio.v2 as imageio
import numpy as np

from rc_render import chase_view

parser = argparse.ArgumentParser(description=__doc__)
sim_dir = Path(__file__).resolve().parent
parser.add_argument(
    "--project",
    type=Path,
    default=sim_dir.parent,
    help="Path to the SEP742 checkout containing the autonomy package (default: parent directory).",
)
parser.add_argument("--output", type=Path, default=sim_dir / "outputs" / "sep742-demo.mp4")
parser.add_argument("--midpoint", action="store_true", help="Use both visible boundaries for steering.")
args = parser.parse_args()
project = args.project.resolve()
if not (project / "autonomy" / "planning.py").is_file():
    parser.error("Set --project to the SEP742 checkout containing autonomy/planning.py.")
args.output.parent.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(project))
from autonomy.camera import CameraFrame
from autonomy.perception import TapeDetector, VisionPreprocessor, ObstacleDetector
from autonomy.planning import PathPlanner

FPS = 30
FRAMES = 510
LANE_HALF_WIDTH = 0.153
GROUND_SCALE = 540
GROUND_ORIGIN_X = 2.1
GROUND_ORIGIN_Y = 0.8
LEFT = (248, 179, 78)
RIGHT = (119, 150, 250)
TARGET = (142, 230, 116)
TEXT = (239, 238, 232)
MUTED = (170, 176, 183)


def road_x(y):
    return 0.28 * np.sin(1.55 * y)


def ground_pixels(x, y):
    return (x + GROUND_ORIGIN_X) * GROUND_SCALE, (y + GROUND_ORIGIN_Y) * GROUND_SCALE


# The camera sees a textured floor raster. Corridor geometry is never passed to the planner.
rng = np.random.default_rng(42)
grain = rng.normal(0, 4, (3350, 2280)).astype(np.float32)
clouds = cv2.resize(rng.normal(0, 5, (45, 33)).astype(np.float32), (2280, 3350), interpolation=cv2.INTER_CUBIC)
concrete = np.clip(76 + grain + clouds, 45, 106).astype(np.uint8)
floor = cv2.merge((concrete - 9, concrete - 3, concrete))
for seam_y in (640, 1650, 2700):
    cv2.line(floor, (0, seam_y), (2279, seam_y + 12), (58, 58, 59), 2, cv2.LINE_AA)
ys = np.linspace(-0.8, 5.4, 1800)
for side in (-1, 1):
    px, py = ground_pixels(road_x(ys) + side * LANE_HALF_WIDTH, ys)
    line = np.stack((px, py), axis=1).astype(np.int32)
    cv2.polylines(floor, [line], False, (238, 240, 241), 13, cv2.LINE_AA)

rows, cols = np.indices((400, 640), dtype=np.float32)
FLOOR_HEIGHT = 0.168
FOV_FOCAL = 360
ahead = FOV_FOCAL * FLOOR_HEIGHT / np.maximum(rows - 24, 1)
across = (cols - 320) * ahead / FOV_FOCAL


def camera(x, y, heading):
    cos, sin = math.cos(heading), math.sin(heading)
    mx, my = ground_pixels(x + across * cos + ahead * sin, y - across * sin + ahead * cos)
    frame = cv2.remap(floor, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=(48, 48, 48))
    return frame


def label(img, value, x, y, scale=0.56, color=TEXT):
    cv2.putText(img, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


pre = VisionPreprocessor()
detector = TapeDetector(prefer_left_boundary=not args.midpoint)
obstacles = ObstacleDetector()
planner = PathPlanner()
x, y = 0.035, 0.0
heading = math.atan(0.28 * 1.55)
angle = speed = distance = 0.0
offsets = []
dual_frames = tracking_frames = 0

with imageio.get_writer(args.output, fps=FPS, codec="libx264", quality=8, macro_block_size=1,
                        pixelformat="yuv420p", ffmpeg_params=["-movflags", "+faststart"]) as video:
    for index in range(FRAMES):
        raw = camera(x, y, heading)
        frame = pre.run(CameraFrame(raw, None, index / FPS, "simulated"))
        tape = detector.detect(frame)
        command = planner.plan(640, tape, obstacles.detect(frame, tape.target_x))
        tracking_frames += tape.found
        dual_frames += bool(tape.left_boundary and tape.right_boundary)
        offsets.append(abs(x - road_x(y)))
        angle += (command.steering * 0.49 - angle) * (1 - math.exp(-1 / (FPS * .12)))
        scene = chase_view(floor, ground_pixels, x, y, heading, angle, distance)

        debug = raw.copy()
        cv2.rectangle(debug, (0, frame.roi_top), (639, frame.roi_bottom - 1), (122, 128, 133), 1)
        cv2.line(debug, (320, frame.roi_top), (320, frame.roi_bottom), (146, 147, 152), 1)
        for points, color in [(tape.left_boundary, LEFT), (tape.right_boundary, RIGHT),
                              (tape.centerline, TARGET)]:
            for location in points:
                cv2.circle(debug, location, 4, color, -1, cv2.LINE_AA)
        if tape.target_x is not None:
            cv2.drawMarker(debug, (tape.target_x, frame.roi_top + 18), TARGET, cv2.MARKER_CROSS, 16, 2)

        output = np.full((624, 1200, 3), (30, 26, 23), np.uint8)
        label(output, "SEP742  /  DUAL-BOUNDARY TRACK", 32, 44, 0.9)
        label(output, f"SIMULATION  {index/FPS:05.1f} s", 938, 42, 0.53, MUTED)
        label(output, "CHASE CAMERA", 32, 83)
        label(output, "ONBOARD CAMERA", 512, 83)
        output[96:556, 32:484] = scene
        output[96:496, 512:1152] = debug
        for px, caption, color in [(512, "Left boundary", LEFT), (702, "Right boundary", RIGHT),
                                   (904, "Path estimate", TARGET)]:
            cv2.circle(output, (px + 5, 521), 4, color, -1)
            label(output, caption, px + 18, 527, 0.48)
        label(output, "Two-boundary midpoint" if args.midpoint else "Left boundary + 180 px when visible",
              512, 554, 0.49, MUTED)
        label(output, f"STEERING  {command.steering:+.2f}     THROTTLE  {command.throttle:+.2f}"
                      f"     CONFIDENCE  {tape.confidence:.0%}     {command.reason.upper()}", 32, 594, 0.6)
        video.append_data(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))

        target_speed = command.throttle * (4.0 if command.throttle >= 0 else 0.45)
        speed += (target_speed - speed) * (1 - math.exp(-1 / (FPS * .18)))
        distance += abs(speed) / FPS
        x += speed * math.sin(heading) / FPS
        y += speed * math.cos(heading) / FPS
        heading += speed * math.tan(angle) / (0.21 * FPS)

print(f"{FRAMES/FPS:.1f}s, progress={y:.2f}m, max lateral offset={max(offsets):.3f}m, mean lateral offset={np.mean(offsets):.3f}m, "
      f"tracking={tracking_frames}/{FRAMES}, dual={dual_frames}/{FRAMES}")
