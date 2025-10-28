#!/usr/bin/env python3
"""
Generate an overlaid comparison video (libx264 MP4) for a HybridFireModel run directory.

Usage:
    python scripts/make_comparison_video.py --run_dir dataset/run_20251026_193732_658647 [--fps 60] [--output comparison.mp4]

This expects:
  run_dir/rgb/frame_*.png
  run_dir/blender_rgb/frame_*.png
and produces an MP4 where blender_rgb frames are overlaid (50% opacity) on the original rgb frames for quick visual comparison.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Create RGB vs BlenderRGB comparison video")
    parser.add_argument("--run_dir", required=True, help="Path to a run directory")
    parser.add_argument("--fps", type=int, default=60, help="Output video frame rate (default 60)")
    parser.add_argument(
        "--output",
        default="comparison.mp4",
        help="Output MP4 filename (relative to the run directory, default comparison.mp4)",
    )
    parser.add_argument(
        "--ffmpeg",
        default="ffmpeg",
        help="ffmpeg executable to use (default 'ffmpeg' on PATH)",
    )
    return parser.parse_args()


def ensure_directory(dir_path: Path, name: str):
    if not dir_path.exists() or not dir_path.is_dir():
        sys.exit(f"Error: {name} directory '{dir_path}' does not exist")


def check_matching_frames(rgb_dir: Path, blender_dir: Path):
    rgb_frames = sorted(p.name for p in rgb_dir.glob("*.png"))
    blender_frames = sorted(p.name for p in blender_dir.glob("*.png"))
    if not rgb_frames:
        sys.exit(f"Error: no RGB frames found in {rgb_dir}")
    if not blender_frames:
        sys.exit(f"Error: no Blender RGB frames found in {blender_dir}")
    if len(rgb_frames) != len(blender_frames):
        sys.exit(
            f"Error: mismatched frame counts (rgb={len(rgb_frames)}, blender_rgb={len(blender_frames)})"
        )
    if rgb_frames != blender_frames:
        # allow prefix difference (frame_%05d) by verifying sorted names
        mismatches = [f for f, g in zip(rgb_frames, blender_frames) if f != g]
        sys.exit(f"Error: frame name mismatch between rgb and blender_rgb: e.g. {mismatches[:5]}")
    return len(rgb_frames)


def build_ffmpeg_command(ffmpeg_bin: str, run_dir: Path, fps: int, output_name: str):
    rgb_pattern = run_dir / "rgb" / "frame_%05d.png"
    blender_pattern = run_dir / "blender_rgb" / "frame_%05d.png"
    output_path = run_dir / output_name

    filter_expr = "[0:v][1:v]blend=all_mode=normal:all_opacity=0.5"

    cmd = [
        ffmpeg_bin,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(rgb_pattern),
        "-framerate",
        str(fps),
        "-i",
        str(blender_pattern),
        "-filter_complex",
        filter_expr,
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return cmd, output_path


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        sys.exit(f"Error: run directory '{run_dir}' does not exist")

    rgb_dir = run_dir / "rgb"
    blender_dir = run_dir / "blender_rgb"

    ensure_directory(rgb_dir, "RGB frames")
    ensure_directory(blender_dir, "Blender RGB frames")
    frame_count = check_matching_frames(rgb_dir, blender_dir)
    print(f"Found {frame_count} frames in both RGB directories")

    cmd, output_path = build_ffmpeg_command(args.ffmpeg, run_dir, args.fps, args.output)
    print("Running ffmpeg:")
    print(" ".join(str(part) for part in cmd))

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"ffmpeg failed with exit code {exc.returncode}")

    print(f"Comparison video written to {output_path}")


if __name__ == "__main__":
    main()
