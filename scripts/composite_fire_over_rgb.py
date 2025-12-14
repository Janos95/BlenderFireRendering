#!/usr/bin/env python3
"""
Composite rendered fire overlays over captured RGB frames (pure Python).

This expects:
  - capture_dir/rgb/frame_XXXXXX.png (RGB)
  - overlay_dir/frame_XXXXXX.png (RGBA, transparent background)

Output:
  - out_dir/frame_XXXXXX.png (RGBA)

Requires: Pillow (`pip install pillow`)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def frame_name(frame: int) -> str:
    return f"frame_{frame:06d}.png"


def parse_args():
    p = argparse.ArgumentParser(description="Composite fire overlay over RGB frames")
    p.add_argument("--capture_dir", required=True)
    p.add_argument("--overlay_dir", required=True)
    p.add_argument("--frame_start", type=int, default=0)
    p.add_argument("--frame_count", type=int, default=30)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--opacity", type=float, default=1.0, help="Multiply overlay alpha by this (default 1.0)")
    return p.parse_args()


def main():
    args = parse_args()
    if args.frame_count <= 0:
        raise SystemExit("--frame_count must be > 0")
    if args.opacity < 0:
        raise SystemExit("--opacity must be >= 0")

    try:
        from PIL import Image
    except ModuleNotFoundError:
        raise SystemExit("Missing dependency: Pillow. Install with: python3 -m pip install pillow")

    capture_dir = Path(args.capture_dir).resolve()
    overlay_dir = Path(args.overlay_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_end = args.frame_start + args.frame_count - 1
    opacity = float(args.opacity)

    for frame in range(args.frame_start, frame_end + 1):
        rgb_path = capture_dir / "rgb" / frame_name(frame)
        overlay_path = overlay_dir / frame_name(frame)
        out_path = out_dir / frame_name(frame)

        if not rgb_path.exists():
            raise SystemExit(f"Missing RGB frame: {rgb_path}")
        if not overlay_path.exists():
            raise SystemExit(f"Missing overlay frame: {overlay_path}")

        rgb = Image.open(rgb_path).convert("RGBA")
        overlay = Image.open(overlay_path).convert("RGBA")
        if overlay.size != rgb.size:
            raise SystemExit(f"Size mismatch at frame {frame}: rgb={rgb.size} overlay={overlay.size}")

        if opacity != 1.0:
            r, g, b, a = overlay.split()
            a = a.point(lambda x: max(0, min(255, int(round(x * opacity)))))
            overlay = Image.merge("RGBA", (r, g, b, a))

        out = Image.alpha_composite(rgb, overlay)
        out.save(out_path)
        print(f"Wrote {out_path.name}")


if __name__ == "__main__":
    main()

