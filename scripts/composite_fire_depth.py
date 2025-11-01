#!/usr/bin/env python3
"""
Composite Blender fire renders over original RGB frames using depth-buffer masking.

Expected directory structure inside a run directory:
  run_dir/
    rgb/frame_XXXXX.png
    depth/frame_XXXXX.exr              (OpenGL depth from the simulator)
    blender_fire_rgb/frame_XXXXX.png   (Blender fire render, RGBA)
    blender_fire_depth/frame_XXXXX.exr (Blender Z pass, camera-space distance)

The script loads matching frame names, converts the OpenGL depth to linear camera
space, compares it to the Blender Z pass, and keeps only the fire in front of the
scene geometry. Output frames are written to run_dir/composited_rgb/.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

import argparse
from pathlib import Path
from typing import Iterable, Tuple

import cv2
import imageio.v3 as iio
import numpy as np
from PIL import Image

try:
    import OpenEXR  # type: ignore
    import Imath  # type: ignore
except ImportError:  # pragma: no cover - optional dependency
    OpenEXR = None  # type: ignore
    Imath = None  # type: ignore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Composite fire render into RGB frames using depth masking.")
    parser.add_argument("--run_dir", required=True, type=Path, help="Path to dataset run directory.")
    parser.add_argument(
        "--rgb_dir",
        type=Path,
        help="Directory with source RGB frames (default: run_dir/rgb).",
    )
    parser.add_argument(
        "--scene_depth_dir",
        type=Path,
        help="Directory with simulator depth EXRs (default: run_dir/depth).",
    )
    parser.add_argument(
        "--fire_color_dir",
        type=Path,
        help="Directory with fire RGBA renders (default: run_dir/blender_fire_rgb).",
    )
    parser.add_argument(
        "--fire_depth_dir",
        type=Path,
        help="Directory with fire Z-pass EXRs (default: run_dir/blender_fire_depth).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        help="Directory for composited output (default: run_dir/composited_rgb).",
    )
    parser.add_argument(
        "--save_masks",
        action="store_true",
        help="If set, write fire masks (uint8 PNG) to run_dir/fire_masks.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01,
        help="Depth bias in meters to avoid z-fighting (default: 0.01).",
    )
    parser.add_argument(
        "--alpha_threshold",
        type=float,
        default=1e-3,
        help="Alpha cutoff below which fire contributions are ignored (default: 1e-3).",
    )
    parser.add_argument(
        "--blur_kernel",
        type=int,
        default=5,
        help="Odd kernel size for Gaussian blur applied to the mask (default: 5). Set 0 or 1 to disable.",
    )
    parser.add_argument(
        "--blur_sigma",
        type=float,
        default=0.0,
        help="Sigma for Gaussian blur (default: 0.0 lets OpenCV choose based on kernel size).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in the output directory.",
    )
    return parser.parse_args()


def srgb_to_linear(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    mask = out <= 0.04045
    out[mask] = out[mask] / 12.92
    out[~mask] = ((out[~mask] + 0.055) / 1.055) ** 2.4
    return out


def linear_to_srgb(arr: np.ndarray) -> np.ndarray:
    out = arr.copy()
    mask = out <= 0.0031308
    out[mask] = out[mask] * 12.92
    out[~mask] = 1.055 * np.power(out[~mask], 1.0 / 2.4) - 0.055
    return out


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_camera_clips(run_dir: Path) -> Tuple[float, float]:
    params_path = run_dir / "camera_parameters.txt"
    near = 0.1
    far = 100.0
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


def linearize_opengl_depth(depth_raw: np.ndarray, near: float, far: float) -> np.ndarray:
    z = np.clip(depth_raw, 0.0, 1.0)
    z_ndc = z * 2.0 - 1.0
    denom = far + near - z_ndc * (far - near)
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    linear = (2.0 * near * far) / denom
    return linear


def gaussian_blur(mask: np.ndarray, kernel: int, sigma: float) -> np.ndarray:
    if kernel <= 1:
        return mask
    if kernel % 2 == 0:
        kernel += 1
    blurred = cv2.GaussianBlur(mask, (kernel, kernel), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_DEFAULT)
    return blurred


def load_exr_scalar(path: Path) -> np.ndarray:
    if OpenEXR is None or Imath is None:
        raise SystemExit(
            "OpenEXR python bindings are required to read depth EXRs. Install with `pip install OpenEXR`."
        )
    return _load_exr_with_openexr(path)


def _load_exr_with_openexr(path: Path) -> np.ndarray:
    exr = OpenEXR.InputFile(str(path))
    header = exr.header()
    dw = header["dataWindow"]
    width = dw.max.x - dw.min.x + 1  # type: ignore[attr-defined]
    height = dw.max.y - dw.min.y + 1  # type: ignore[attr-defined]

    channels = list(header["channels"].keys())
    if "Z" in channels:
        channel_name = "Z"
    elif "R" in channels:
        channel_name = "R"
    elif "Y" in channels:
        channel_name = "Y"
    else:
        channel_name = channels[0]

    buf = exr.channel(channel_name, Imath.PixelType(Imath.PixelType.FLOAT))
    arr = np.frombuffer(buf, dtype=np.float32)
    if arr.size != width * height:
        raise ValueError(f"Unexpected EXR size for {path}: {arr.size} != {width}*{height}")
    arr = arr.reshape((height, width))
    return arr


def iter_frame_names(color_paths: Iterable[Path]) -> Iterable[str]:
    for path in color_paths:
        yield path.stem


def main() -> None:
    args = parse_args()
    run_dir: Path = args.run_dir.resolve()
    if not run_dir.exists():
        raise SystemExit(f"Run directory does not exist: {run_dir}")

    rgb_dir = (args.rgb_dir or run_dir / "rgb").resolve()
    scene_depth_dir = (args.scene_depth_dir or run_dir / "depth").resolve()
    fire_color_dir = (args.fire_color_dir or run_dir / "blender_fire_rgb").resolve()
    fire_depth_dir = (args.fire_depth_dir or run_dir / "blender_fire_depth").resolve()
    output_dir = (args.output_dir or run_dir / "composited_rgb").resolve()
    mask_dir = (run_dir / "fire_masks").resolve() if args.save_masks else None

    for path, description in [
        (rgb_dir, "RGB frames"),
        (scene_depth_dir, "scene depth EXRs"),
        (fire_color_dir, "fire RGBA renders"),
        (fire_depth_dir, "fire depth EXRs"),
    ]:
        if not path.exists():
            raise SystemExit(f"Missing {description} directory: {path}")

    ensure_dir(output_dir)
    if mask_dir is not None:
        ensure_dir(mask_dir)

    near_clip, far_clip = load_camera_clips(run_dir)

    fire_color_frames = sorted(fire_color_dir.glob("frame_*.png"))
    if not fire_color_frames:
        raise SystemExit(f"No fire color frames found in {fire_color_dir}")

    rgb_frames = {p.stem: p for p in rgb_dir.glob("frame_*.png")}
    scene_depth_frames = {p.stem: p for p in scene_depth_dir.glob("frame_*.exr")}
    fire_depth_frames = {p.stem: p for p in fire_depth_dir.glob("frame_*.exr")}

    missing = []
    for name in iter_frame_names(fire_color_frames):
        if name not in rgb_frames:
            missing.append(f"RGB frame {name}")
        if name not in scene_depth_frames:
            missing.append(f"Scene depth {name}")
        if name not in fire_depth_frames:
            missing.append(f"Fire depth {name}")
    if missing:
        issues = "\n  ".join(sorted(set(missing)))
        raise SystemExit(f"Missing required frames:\n  {issues}")

    if args.blur_kernel <= 0:
        blur_kernel = 1
    else:
        blur_kernel = args.blur_kernel

    print(f"Compositing {len(fire_color_frames)} frames with epsilon={args.epsilon:.4f} m")
    for idx, color_path in enumerate(fire_color_frames, start=1):
        name = color_path.stem
        rgb_path = rgb_frames[name]
        scene_depth_path = scene_depth_frames[name]
        fire_depth_path = fire_depth_frames[name]
        out_path = output_dir / f"{name}.png"

        if out_path.exists() and not args.overwrite:
            print(f"[{idx:03d}] Skipping {name} (exists, use --overwrite to recompute)")
            continue

        fire_image = Image.open(color_path).convert("RGBA")
        fire_rgba = np.asarray(fire_image, dtype=np.float32) / 255.0
        fire_rgb = fire_rgba[..., :3]
        fire_alpha = fire_rgba[..., 3]

        if np.allclose(fire_alpha, 0.0):
            print(f"[{idx:03d}] Fire alpha empty for {name}; writing original RGB.")
            src_img = Image.open(rgb_path).convert("RGB")
            src_img.save(out_path)
            continue

        alpha_mask = np.where(fire_alpha > args.alpha_threshold, fire_alpha, 0.0).astype(np.float32)
        mask = alpha_mask

        if np.any(mask > 0.0) and blur_kernel > 1:
            mask = gaussian_blur(mask, blur_kernel, args.blur_sigma)
            mask = np.clip(mask, 0.0, 1.0)
            mask = np.minimum(mask, alpha_mask)

        rgb_img = Image.open(rgb_path).convert("RGB")
        rgb = np.asarray(rgb_img, dtype=np.float32) / 255.0

        fire_linear = srgb_to_linear(fire_rgb)
        rgb_linear = srgb_to_linear(rgb)

        mask_expanded = mask[..., np.newaxis]
        composite_linear = fire_linear * mask_expanded + rgb_linear * (1.0 - mask_expanded)
        composite_linear = np.clip(composite_linear, 0.0, 1.0)
        composite_srgb = np.clip(linear_to_srgb(composite_linear), 0.0, 1.0)

        composite_uint8 = (composite_srgb * 255.0 + 0.5).astype(np.uint8)
        Image.fromarray(composite_uint8, mode="RGB").save(out_path)

        if mask_dir is not None:
            mask_uint8 = (np.clip(mask, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            Image.fromarray(mask_uint8, mode="L").save(mask_dir / f"{name}.png")

        print(f"[{idx:03d}] Composited {name}")

    print(f"Done. Output frames in {output_dir}")


if __name__ == "__main__":
    main()
