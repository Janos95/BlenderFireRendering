#!/usr/bin/env python3
"""
Inspect and compare depth maps for a HybridFireModel run.

For a given frame, the script loads:
  * Simulator depth EXR (OpenGL depth buffer)
  * Blender fire Z-pass EXR

The simulator depth is converted to linear camera-space distance using the
captured near/far clip values. The Blender depth is already in meters.
The script reports statistics and optionally writes visualization PNGs.
"""

import argparse
import os
from pathlib import Path
from typing import Tuple

import numpy as np

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

try:
    import OpenEXR  # type: ignore
    import Imath  # type: ignore
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "OpenEXR python bindings are required. Install with `pip install OpenEXR`."
    ) from exc

import imageio.v3 as iio


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare simulator and Blender depth maps for a frame."
    )
    parser.add_argument("--run_dir", required=True, type=Path, help="Dataset run directory.")
    parser.add_argument(
        "--frame",
        required=True,
        help="Frame index or name (e.g. 0, 12, or frame_00012).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01,
        help="Depth bias (meters) used when evaluating mask coverage (default 0.01).",
    )
    parser.add_argument(
        "--vis_max",
        type=float,
        default=10.0,
        help="Maximum depth (meters) used when normalizing depth visualizations (default 10.0).",
    )
    parser.add_argument(
        "--diff_max",
        type=float,
        default=2.0,
        help="Maximum absolute depth difference (meters) for diff visualization (default 2.0).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        help="Optional directory to write visualization PNGs (default: run_dir/depth_debug).",
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_camera_clips(run_dir: Path) -> Tuple[float, float]:
    near = 0.1
    far = 100.0
    params_path = run_dir / "camera_parameters.txt"
    if not params_path.exists():
        return near, far
    with params_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("near_clip:"):
                try:
                    near = float(line.split(":")[1].strip())
                except ValueError:
                    pass
            elif line.startswith("far_clip:"):
                try:
                    far = float(line.split(":")[1].strip())
                except ValueError:
                    pass
    return near, far


def load_exr_scalar(path: Path) -> np.ndarray:
    exr = OpenEXR.InputFile(str(path))
    header = exr.header()
    data_window = header["dataWindow"]
    width = data_window.max.x - data_window.min.x + 1  # type: ignore[attr-defined]
    height = data_window.max.y - data_window.min.y + 1  # type: ignore[attr-defined]

    channels = list(header["channels"].keys())
    preferred = ["Z", "R", "G", "B", "Y", "A"]
    for candidate in preferred:
        if candidate in channels:
            channel_name = candidate
            break
    else:
        channel_name = channels[0]

    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    buf = exr.channel(channel_name, pixel_type)
    arr = np.frombuffer(buf, dtype=np.float32)
    if arr.size != width * height:
        raise ValueError(f"Unexpected EXR size for {path}: {arr.size} != {width}*{height}")
    return arr.reshape((height, width))


def linearize_opengl_depth(depth_raw: np.ndarray, near: float, far: float) -> np.ndarray:
    z = np.clip(depth_raw, 0.0, 1.0)
    z_ndc = z * 2.0 - 1.0
    denom = far + near - z_ndc * (far - near)
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    linear = (2.0 * near * far) / denom
    return linear


def format_stats(name: str, data: np.ndarray) -> str:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return f"{name}: no finite values"
    q10, q50, q90 = np.percentile(finite, [10, 50, 90])
    return (
        f"{name}: min={finite.min():.4f} max={finite.max():.4f} "
        f"mean={finite.mean():.4f} median={q50:.4f} "
        f"p10={q10:.4f} p90={q90:.4f}"
    )


def save_gray(path: Path, data: np.ndarray, max_value: float) -> None:
    if max_value <= 0.0:
        max_value = float(np.max(data))
        if max_value <= 0.0:
            max_value = 1.0
    norm = np.clip(data / max_value, 0.0, 1.0)
    img = (norm * 255.0 + 0.5).astype(np.uint8)
    iio.imwrite(path, img)


def save_diff(path: Path, diff: np.ndarray, max_abs: float) -> None:
    if max_abs <= 0.0:
        max_abs = float(np.max(np.abs(diff)))
        if max_abs <= 0.0:
            max_abs = 1.0
    norm = np.clip((diff / (2.0 * max_abs)) + 0.5, 0.0, 1.0)
    img = (norm * 255.0 + 0.5).astype(np.uint8)
    iio.imwrite(path, img)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    if not run_dir.exists():
        raise SystemExit(f"Run directory does not exist: {run_dir}")

    if args.frame.startswith("frame_"):
        frame_name = args.frame
    else:
        frame_name = f"frame_{int(args.frame):05d}"

    scene_depth_path = run_dir / "depth" / f"{frame_name}.exr"
    fire_depth_path = run_dir / "blender_fire_depth" / f"{frame_name}.exr"

    if not scene_depth_path.exists():
        raise SystemExit(f"Scene depth file missing: {scene_depth_path}")
    if not fire_depth_path.exists():
        raise SystemExit(f"Fire depth file missing: {fire_depth_path}")

    near, far = load_camera_clips(run_dir)
    print(f"Using near={near:.4f}, far={far:.4f}")

    scene_depth_raw = load_exr_scalar(scene_depth_path)
    scene_depth_linear = linearize_opengl_depth(scene_depth_raw, near, far)

    fire_depth = load_exr_scalar(fire_depth_path)

    diff = scene_depth_linear - fire_depth
    mask = diff >= args.epsilon

    print(format_stats("Scene depth (linear meters)", scene_depth_linear))
    print(format_stats("Fire depth (meters)", fire_depth))
    print(format_stats("Scene minus fire (meters)", diff))
    print(f"Mask coverage (diff >= {args.epsilon:.4f}): {mask.mean():.4%}")

    output_dir = (args.output_dir or (run_dir / "depth_debug")).resolve()
    ensure_dir(output_dir)

    save_gray(output_dir / f"{frame_name}_scene_depth.png", scene_depth_linear, args.vis_max)
    save_gray(output_dir / f"{frame_name}_fire_depth.png", fire_depth, args.vis_max)
    save_diff(output_dir / f"{frame_name}_depth_diff.png", diff, args.diff_max)
    save_gray(output_dir / f"{frame_name}_mask.png", mask.astype(np.float32), 1.0)

    print(f"Wrote visualizations to {output_dir}")


if __name__ == "__main__":
    main()
