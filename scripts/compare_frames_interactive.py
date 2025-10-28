#!/usr/bin/env python3
"""
Interactive viewer to flip between RGB and Blender RGB frames for a run directory.

Usage:
    python scripts/compare_frames_interactive.py --run_dir dataset/run_xxx

Controls:
  d or l             : advance one frame
  a or h             : go back one frame
  s or j             : jump +10 frames
  w or k             : jump -10 frames
  Space or Tab       : cycle display mode (rgb -> blender -> overlay -> diff)
  1 / 2 / 3 / 4      : directly choose rgb / blender / overlay / diff mode
  q or ESC           : quit

Requires OpenCV (`pip install opencv-python`).
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

MODES = ["rgb", "blender", "overlay", "diff"]


def parse_args():
    parser = argparse.ArgumentParser(description="Interactive RGB vs Blender frame viewer")
    parser.add_argument("--run_dir", required=True, help="Path to run directory")
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.5,
        help="Overlay alpha for Blender frame when mode=overlay (default 0.5)",
    )
    return parser.parse_args()


def gather_frames(run_dir: Path):
    rgb_dir = run_dir / "rgb"
    blender_dir = run_dir / "blender_rgb"

    if not rgb_dir.is_dir():
        sys.exit(f"Missing rgb directory: {rgb_dir}")
    if not blender_dir.is_dir():
        sys.exit(f"Missing blender_rgb directory: {blender_dir}")

    rgb = sorted(rgb_dir.glob("frame_*.png"))
    blender = sorted(blender_dir.glob("frame_*.png"))
    if not rgb:
        sys.exit("No rgb frames found")
    if len(rgb) != len(blender):
        sys.exit("RGB and Blender frame counts differ")

    rgb_names = [p.name for p in rgb]
    blender_names = [p.name for p in blender]
    if rgb_names != blender_names:
        sys.exit("RGB and Blender frame names differ")

    return list(zip(rgb, blender))


def load_image(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Failed to load image: {path}")
    return img


def blend_images(img_a, img_b, alpha):
    return cv2.addWeighted(img_a, 1.0 - alpha, img_b, alpha, 0.0)


def diff_images(img_a, img_b):
    diff = cv2.absdiff(img_a, img_b)
    # amplify for visibility
    return cv2.applyColorMap(cv2.convertScaleAbs(diff, alpha=5), cv2.COLORMAP_JET)


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        sys.exit(f"Run directory does not exist: {run_dir}")

    frames = gather_frames(run_dir)
    idx = 0
    mode_idx = 0

    cv2.namedWindow("HybridFireModel Compare", cv2.WINDOW_NORMAL)

    while True:
        rgb_path, blender_path = frames[idx]
        rgb_img = load_image(rgb_path)
        blender_img = load_image(blender_path)

        mode = MODES[mode_idx]
        if mode == "rgb":
            display = rgb_img
        elif mode == "blender":
            display = blender_img
        elif mode == "overlay":
            display = blend_images(rgb_img, blender_img, args.alpha)
        else:  # diff
            display = diff_images(rgb_img, blender_img)

        overlay_text = f"{rgb_path.name}  mode={mode}  frame {idx + 1}/{len(frames)}"
        cv2.putText(
            display,
            overlay_text,
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("HybridFireModel Compare", display)
        key = cv2.waitKey(0)

        if key in (ord("q"), 27):  # 'q' or ESC
            break
        elif key == ord("a") or key == ord("h"):
            idx = max(0, idx - 1)
        elif key == ord("d") or key == ord("l"):
            idx = min(len(frames) - 1, idx + 1)
        elif key == ord("w") or key == ord("k"):
            idx = max(0, idx - 10)
        elif key == ord("s") or key == ord("j"):
            idx = min(len(frames) - 1, idx + 10)
        elif key in (ord(" "), ord("\t")):
            mode_idx = (mode_idx + 1) % len(MODES)
        elif key == ord("1"):
            mode_idx = 0
        elif key == ord("2"):
            mode_idx = 1
        elif key == ord("3"):
            mode_idx = 2
        elif key == ord("4"):
            mode_idx = 3

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
