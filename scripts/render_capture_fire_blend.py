#!/usr/bin/env python3
"""
Render a captured sequence using the existing fire simulation setup in scripts/fire.blend.

This script loads the pre-authored Mantaflow look from fire.blend and then:
  - Animates the 'hat' flow object from part_cframes.txt (Roblox CFrame, row-major 4x4)
  - Animates a Blender camera from views.txt (world->camera view matrix, row-major 4x4)
  - Sets camera FOV from projection.txt (derives vertical FOV from P[1,1])
  - Sets FPS=60 and resolution from the RGB frame size
  - Optionally re-fits the SmokeDomain to the hat swept AABB (recommended)
  - Bakes the sim into a cache directory and renders a transparent PNG overlay sequence

Usage:
  blender -b -P scripts/render_capture_fire_blend.py -- \
    --capture_dir capture_20251212_140038 \
    --frame_start 0 \
    --frame_count 30 \
    --quality final
"""

import argparse
import math
import shutil
import struct
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

FPS = 60
DEFAULT_BLEND = Path(__file__).resolve().parent / "fire.blend"

HAT_NAME = "hat"
DOMAIN_NAME = "SmokeDomain"


def parse_args():
    parser = argparse.ArgumentParser(description="Render captured sequence using scripts/fire.blend")
    parser.add_argument("--capture_dir", required=True, help="Capture directory (contains rgb/, views.txt, etc.)")
    parser.add_argument("--blend", default=str(DEFAULT_BLEND), help="Path to fire.blend (default: scripts/fire.blend)")
    parser.add_argument("--frame_start", type=int, default=0, help="First frame index to process (default 0)")
    parser.add_argument("--frame_count", type=int, default=30, help="How many frames to process (default 30)")
    parser.add_argument("--quality", choices=["draft", "final"], default="final", help="Quality preset")
    parser.add_argument("--samples", type=int, default=None, help="Cycles samples override (default: preset)")
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Output directory for fire overlays (default: capture_dir/fire_overlay_blend/...)",
    )
    parser.add_argument("--composite", type=int, default=0, help="After rendering overlays, composite over RGB in Python (1/0)")
    parser.add_argument(
        "--composite_dir",
        default=None,
        help="Output directory for composited frames (default: capture_dir/fire_composite_py/...)",
    )
    parser.add_argument("--composite_opacity", type=float, default=1.0, help="Overlay opacity multiplier (default 1.0)")
    parser.add_argument(
        "--render",
        type=int,
        default=1,
        help="Render fire overlay frames (1/0). Useful to disable when you just want to preview in Blender UI (default 1).",
    )
    parser.add_argument(
        "--save_blend",
        default=None,
        help="Optional path to save a configured .blend (animated hat+camera, domain fit, cache paths).",
    )
    parser.add_argument("--cache_dir", default=None, help="Mantaflow cache directory (default: capture_dir/fire_cache_blend/...)")
    parser.add_argument(
        "--cache_type",
        choices=["auto", "ALL", "MODULAR"],
        default="auto",
        help="Mantaflow cache type (default: auto -> try MODULAR then ALL)",
    )
    parser.add_argument("--fit_domain", type=int, default=1, help="Auto-fit SmokeDomain to hat motion (1/0)")
    parser.add_argument("--bake_retries", type=int, default=2, help="Bake retries on empty-cache failure (default 2)")
    parser.add_argument("--clean_cache", type=int, default=1, help="Delete cache_dir contents before baking (1/0)")
    parser.add_argument("--skip_bake", action="store_true", help="Skip baking and only render (assumes cache exists)")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    return args


def frame_name(frame: int) -> str:
    return f"frame_{frame:06d}"


def frame_png_name(frame: int) -> str:
    return f"{frame_name(frame)}.png"


def read_png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"Not a PNG: {path}")
        header = f.read(8 + 13)  # length+type + IHDR
        if len(header) != 21:
            raise ValueError(f"Truncated PNG: {path}")
        chunk_type = header[4:8]
        if chunk_type != b"IHDR":
            raise ValueError(f"Unexpected PNG chunk (expected IHDR): {path}")
        width, height = struct.unpack(">II", header[8:16])
        return int(width), int(height)


def parse_frame_matrices_txt(path: Path) -> dict[int, Matrix]:
    matrices: dict[int, Matrix] = {}
    current_frame: int | None = None
    current_rows: list[list[float]] = []

    def commit():
        nonlocal current_frame, current_rows
        if current_frame is None:
            return
        if len(current_rows) != 4 or any(len(r) != 4 for r in current_rows):
            raise ValueError(f"Invalid 4x4 matrix block for frame_{current_frame:06d} in {path}")
        matrices[current_frame] = Matrix(current_rows)
        current_frame = None
        current_rows = []

    with path.open("r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("frame_"):
                commit()
                current_frame = int(line.split("_")[1])
                continue
            current_rows.append([float(x) for x in line.split()])

    commit()
    return matrices


def parse_single_matrix_txt(path: Path) -> Matrix:
    rows: list[list[float]] = []
    with path.open("r") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            rows.append([float(x) for x in line.split()])
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ValueError(f"Expected a single 4x4 matrix in {path}")
    return Matrix(rows)


def clear_animation(obj: bpy.types.Object):
    if obj.animation_data:
        obj.animation_data_clear()


def apply_matrix_keyframes(obj: bpy.types.Object, matrix: Matrix, frame: int):
    loc, rot, scale = matrix.decompose()
    obj.location = loc
    obj.scale = scale
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rot
    obj.keyframe_insert(data_path="location", frame=frame)
    obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    obj.keyframe_insert(data_path="scale", frame=frame)


def select_active(obj: bpy.types.Object):
    for o in bpy.data.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def override_for_object(obj: bpy.types.Object):
    ctx = bpy.context.copy()
    ctx["scene"] = bpy.context.scene
    ctx["view_layer"] = bpy.context.view_layer
    ctx["active_object"] = obj
    ctx["object"] = obj
    ctx["selected_objects"] = [obj]
    ctx["selected_editable_objects"] = [obj]
    return bpy.context.temp_override(**ctx)


def get_domain_object() -> bpy.types.Object:
    dom = bpy.data.objects.get(DOMAIN_NAME)
    if dom is None:
        for obj in bpy.data.objects:
            for mod in obj.modifiers:
                if mod.type == "FLUID" and mod.fluid_type == "DOMAIN":
                    return obj
        raise RuntimeError(f"Domain not found (expected object '{DOMAIN_NAME}' or any FLUID DOMAIN)")
    return dom


def get_domain_settings(domain_obj: bpy.types.Object):
    for mod in domain_obj.modifiers:
        if mod.type == "FLUID" and mod.fluid_type == "DOMAIN":
            return mod.domain_settings
    raise RuntimeError(f"{domain_obj.name} has no FLUID DOMAIN modifier")


def ensure_capture_camera(scene: bpy.types.Scene) -> bpy.types.Object:
    cam = bpy.data.objects.get("CaptureCam")
    if cam and cam.type == "CAMERA":
        scene.camera = cam
        return cam
    cam_data = bpy.data.cameras.new(name="CaptureCam")
    cam_data.type = "PERSP"
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100000.0
    cam_obj = bpy.data.objects.new("CaptureCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    return cam_obj


def compute_swept_aabb(obj: bpy.types.Object, root_world_by_frame: dict[int, Matrix], frame_start: int, frame_end: int):
    corners = [Vector(c) for c in obj.bound_box]
    local = obj.matrix_local.copy()
    local.translation = Vector((0.0, 0.0, 0.0))

    min_v = Vector((float("inf"), float("inf"), float("inf")))
    max_v = Vector((float("-inf"), float("-inf"), float("-inf")))

    for frame in range(frame_start, frame_end + 1):
        world = root_world_by_frame[frame] @ local
        for c in corners:
            w = world @ c
            min_v.x = min(min_v.x, w.x)
            min_v.y = min(min_v.y, w.y)
            min_v.z = min(min_v.z, w.z)
            max_v.x = max(max_v.x, w.x)
            max_v.y = max(max_v.y, w.y)
            max_v.z = max(max_v.z, w.z)

    return min_v, max_v


def clean_dir(path: Path):
    if path.exists():
        for child in path.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()


def cache_has_files(cache_dir: Path) -> bool:
    if not cache_dir.exists():
        return False
    for p in cache_dir.rglob("*"):
        if p.is_file():
            return True
    return False


def bake_domain(
    domain_obj: bpy.types.Object, cache_dir: Path, *, retries: int, cache_types: list[str], clean_cache: bool
):
    """
    Mantaflow baking in background can be flaky. This tries a small sequence of cache types
    and retries if Blender returns without writing any cache files.
    """
    if retries < 1:
        retries = 1

    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        for cache_type in cache_types:
            print(f"bake attempt={attempt}/{retries} cache_type={cache_type}")
            get_domain_settings(domain_obj).cache_type = cache_type
            select_active(domain_obj)
            if clean_cache:
                clean_dir(cache_dir)
            bpy.context.scene.frame_set(bpy.context.scene.frame_start)
            bpy.context.view_layer.update()
            try:
                with override_for_object(domain_obj):
                    bpy.ops.fluid.free_all()
                    bpy.ops.fluid.bake_all()
            except Exception as exc:
                last_exc = exc
                print(f"bake operator failed: {exc!r}")
                continue

            bpy.context.view_layer.update()
            if cache_has_files(cache_dir):
                return

            print("bake produced no files; retrying after short delay")
            time.sleep(0.25)

    raise RuntimeError(f"Mantaflow bake failed (no cache files written). Last error: {last_exc!r}")


def list_cache_entries(cache_dir: Path, limit: int = 20) -> list[str]:
    if not cache_dir.exists():
        return []
    entries = [str(p.relative_to(cache_dir)) for p in cache_dir.glob("**/*") if p.is_file()]
    entries.sort()
    return entries[:limit]


def assert_cache_written(cache_dir: Path):
    if cache_has_files(cache_dir):
        return
    msg = (
        f"No Mantaflow cache written under {cache_dir}.\n"
        f"Found files: {list_cache_entries(cache_dir)}\n"
        "This usually means the domain wasn't active/selected during baking, or the bake failed silently."
    )
    raise RuntimeError(msg)


def render_frames(scene: bpy.types.Scene, output_dir: Path, frame_start: int, frame_end: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(output_dir / frame_name(frame))
        bpy.ops.render.render(write_still=True)
        print(f"Rendered {frame_name(frame)}")


def composite_over_rgb_in_blender(
    *,
    capture_dir: Path,
    overlay_dir: Path,
    composite_dir: Path,
    frame_start: int,
    frame_end: int,
    opacity: float,
):
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise RuntimeError("Blender Python is missing numpy; cannot composite") from exc

    composite_dir.mkdir(parents=True, exist_ok=True)
    opacity = float(opacity)

    for frame in range(frame_start, frame_end + 1):
        rgb_path = capture_dir / "rgb" / frame_png_name(frame)
        overlay_path = overlay_dir / frame_png_name(frame)
        out_path = composite_dir / frame_png_name(frame)

        if not rgb_path.exists():
            raise FileNotFoundError(f"Missing RGB frame: {rgb_path}")
        if not overlay_path.exists():
            raise FileNotFoundError(f"Missing overlay frame: {overlay_path}")

        rgb_img = bpy.data.images.load(filepath=str(rgb_path), check_existing=False)
        overlay_img = bpy.data.images.load(filepath=str(overlay_path), check_existing=False)

        width, height = rgb_img.size
        if tuple(overlay_img.size) != (width, height):
            bpy.data.images.remove(rgb_img)
            bpy.data.images.remove(overlay_img)
            raise RuntimeError(f"Size mismatch at {frame_name(frame)}: rgb={tuple(rgb_img.size)} overlay={tuple(overlay_img.size)}")

        rgb = np.array(rgb_img.pixels[:], dtype=np.float32).reshape((height, width, 4))
        fg = np.array(overlay_img.pixels[:], dtype=np.float32).reshape((height, width, 4))

        a = np.clip(fg[:, :, 3:4] * opacity, 0.0, 1.0)
        out_rgb = fg[:, :, 0:3] * a + rgb[:, :, 0:3] * (1.0 - a)
        out_a = np.ones((height, width, 1), dtype=np.float32)
        out = np.concatenate((out_rgb, out_a), axis=2)

        out_img = bpy.data.images.new(name=f"Composite_{frame_name(frame)}", width=width, height=height, alpha=True)
        out_img.filepath_raw = str(out_path)
        out_img.file_format = "PNG"
        out_img.pixels = out.reshape((-1,))
        out_img.save()

        bpy.data.images.remove(rgb_img)
        bpy.data.images.remove(overlay_img)
        bpy.data.images.remove(out_img)
        print(f"Composited {frame_name(frame)}")


def main():
    args = parse_args()
    if args.frame_count <= 0:
        raise ValueError("--frame_count must be > 0")
    do_render = bool(args.render)

    capture_dir = Path(args.capture_dir).resolve()
    blend_path = Path(args.blend).resolve()
    if not blend_path.exists():
        raise FileNotFoundError(f"Blend not found: {blend_path}")

    views_path = capture_dir / "views.txt"
    proj_path = capture_dir / "projection.txt"
    cframes_path = capture_dir / "part_cframes.txt"
    if not views_path.exists():
        raise FileNotFoundError(f"Missing views.txt: {views_path}")
    if not proj_path.exists():
        raise FileNotFoundError(f"Missing projection.txt: {proj_path}")
    if not cframes_path.exists():
        raise FileNotFoundError(f"Missing part_cframes.txt: {cframes_path}")

    frame_start = int(args.frame_start)
    frame_end = frame_start + int(args.frame_count) - 1
    rgb_path = capture_dir / "rgb" / f"{frame_name(frame_start)}.png"
    if not rgb_path.exists():
        raise FileNotFoundError(f"Missing RGB frame: {rgb_path}")
    width, height = read_png_size(rgb_path)

    view_by_frame = parse_frame_matrices_txt(views_path)
    part_by_frame = parse_frame_matrices_txt(cframes_path)
    proj = parse_single_matrix_txt(proj_path)

    for f in range(frame_start, frame_end + 1):
        if f not in view_by_frame:
            raise KeyError(f"Frame {frame_name(f)} not found in views.txt")
        if f not in part_by_frame:
            raise KeyError(f"Frame {frame_name(f)} not found in part_cframes.txt")

    p11 = float(proj[1][1])
    if abs(p11) < 1e-8:
        raise ValueError(f"Invalid projection matrix (P[1,1] near zero): {proj_path}")
    fov_y = 2.0 * math.atan(1.0 / p11)

    preset = {
        "draft": {"samples": 32, "resolution_max": 96},
        "final": {"samples": 128, "resolution_max": 160},
    }[args.quality]
    samples = int(args.samples) if args.samples is not None else int(preset["samples"])

    run_name = f"{args.quality}_f{frame_start:06d}_to_{frame_end:06d}"
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else (capture_dir / "fire_overlay_blend" / run_name)
    )
    composite_dir = (
        Path(args.composite_dir).resolve()
        if args.composite_dir
        else (capture_dir / "fire_composite_py" / run_name)
    )
    cache_dir = (
        Path(args.cache_dir).resolve()
        if args.cache_dir
        else (capture_dir / "fire_cache_blend" / run_name)
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(
        "settings "
        f"blend={blend_path} frames={frame_start}-{frame_end} fps={FPS} "
        f"res={width}x{height} quality={args.quality} samples={samples} "
        f"output_dir={output_dir} cache_dir={cache_dir} fit_domain={bool(args.fit_domain)} "
        f"render={bool(args.render)} composite={bool(args.composite)} composite_dir={composite_dir} "
        f"composite_opacity={args.composite_opacity} save_blend={args.save_blend}"
    )

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene

    scene.render.fps = FPS
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    if do_render:
        # Render output settings.
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = samples
        scene.render.film_transparent = True
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"
        scene.render.image_settings.color_depth = "8"
        scene.render.image_settings.compression = 15

        if hasattr(scene.view_settings, "view_transform"):
            scene.view_settings.view_transform = "Standard"

    # Camera
    cam_obj = ensure_capture_camera(scene)
    clear_animation(cam_obj)
    cam_obj.data.angle = fov_y

    # Hat + root (compensate any static import rotation in the blend).
    hat_obj = bpy.data.objects.get(HAT_NAME)
    if hat_obj is None:
        raise RuntimeError(f"Object '{HAT_NAME}' not found in {blend_path}")
    clear_animation(hat_obj)

    # Holdout makes the hat invisible but still occlude the volume (for compositing over the original RGB).
    hat_obj.is_holdout = True
    hat_obj.hide_render = False

    root = bpy.data.objects.get("HatRoot")
    if root is None:
        root = bpy.data.objects.new("HatRoot", None)
        root.empty_display_type = "PLAIN_AXES"
        scene.collection.objects.link(root)

    # Parent while preserving current world transform.
    hat_obj.parent = root
    hat_obj.matrix_parent_inverse = root.matrix_world.inverted()

    hat_correction = hat_obj.matrix_local.copy()
    hat_correction.translation = Vector((0.0, 0.0, 0.0))

    clear_animation(root)

    # Collider (separate object: Blender allows only one FLUID modifier per object).
    collider = bpy.data.objects.get("hat_collider")
    if collider is None:
        collider = hat_obj.copy()
        collider.data = hat_obj.data
        collider.name = "hat_collider"
        scene.collection.objects.link(collider)
    collider.parent = root
    collider.matrix_parent_inverse = hat_obj.matrix_parent_inverse.copy()
    collider.matrix_local = hat_obj.matrix_local.copy()
    collider.hide_render = True
    collider.display_type = "WIRE"
    clear_animation(collider)

    if not any(m.type == "FLUID" and m.fluid_type == "EFFECTOR" for m in collider.modifiers):
        for m in list(collider.modifiers):
            if m.type == "FLUID":
                collider.modifiers.remove(m)
        eff = collider.modifiers.new(name="Fluid", type="FLUID")
        eff.fluid_type = "EFFECTOR"
        es = eff.effector_settings
        es.effector_type = "COLLISION"
        es.use_effector = True
        es.subframes = 2

    # Animate camera + root from capture matrices.
    root_world_by_frame: dict[int, Matrix] = {}
    for frame in range(frame_start, frame_end + 1):
        view = view_by_frame[frame]
        cam_world = view.inverted()
        part_world = part_by_frame[frame]
        root_world = part_world @ hat_correction.inverted()

        root_world_by_frame[frame] = root_world
        apply_matrix_keyframes(cam_obj, cam_world, frame)
        apply_matrix_keyframes(root, root_world, frame)

    scene.frame_start = frame_start
    scene.frame_end = frame_end

    # Domain configuration
    domain_obj = get_domain_object()
    domain_settings = get_domain_settings(domain_obj)
    domain_settings.cache_directory = str(cache_dir)
    domain_settings.cache_frame_start = frame_start
    domain_settings.cache_frame_end = frame_end
    domain_settings.resolution_max = int(preset["resolution_max"])
    domain_settings.cache_resumable = False

    if args.cache_type == "auto":
        cache_types = ["MODULAR", "ALL"]
    else:
        cache_types = [args.cache_type]

    # Apply cache type after selecting cache_types.
    domain_settings.cache_type = cache_types[0]
    print(
        "domain_cache "
        f"directory={bpy.path.abspath(domain_settings.cache_directory)} "
        f"cache_type={domain_settings.cache_type} cache_resumable={domain_settings.cache_resumable}"
    )

    # Ensure the domain is large enough for the hat motion.
    if bool(args.fit_domain):
        min_v, max_v = compute_swept_aabb(hat_obj, root_world_by_frame, frame_start, frame_end)
        size = max_v - min_v
        max_dim = max(size.x, size.y, size.z)
        pad = 0.75 * max_dim
        headroom = 1.5 * max_dim

        min_v -= Vector((pad, pad, pad))
        max_v += Vector((pad, pad, pad))
        max_v.y += headroom  # capture appears Y-up; add smoke headroom.

        domain_center = (min_v + max_v) * 0.5
        domain_size = max_v - min_v
        print(
            "domain_fit "
            f"center={tuple(round(v,4) for v in domain_center)} size={tuple(round(v,4) for v in domain_size)}"
        )

        select_active(domain_obj)
        domain_obj.location = domain_center
        domain_obj.rotation_euler = (0.0, 0.0, 0.0)
        domain_obj.dimensions = domain_size
        # Important: do NOT apply transforms on the domain object.
        # Applying scale can invalidate the domain and result in empty bakes.

    if not args.skip_bake:
        print(f"Baking sim cache into {cache_dir} ...")
        bake_domain(
            domain_obj,
            cache_dir,
            retries=int(args.bake_retries),
            cache_types=cache_types,
            clean_cache=bool(args.clean_cache),
        )
        assert_cache_written(cache_dir)
    else:
        print("Skipping bake (--skip_bake).")

    if args.save_blend:
        save_path = Path(args.save_blend).expanduser()
        if not save_path.is_absolute():
            save_path = (capture_dir / save_path).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(save_path), copy=True)
        print(f"Saved configured preview blend to {save_path}")

    if do_render:
        print(f"Rendering overlays to {output_dir} ...")
        render_frames(scene, output_dir, frame_start, frame_end)

        if bool(args.composite):
            composite_dir.mkdir(parents=True, exist_ok=True)
            print(f"Compositing over RGB into {composite_dir} ...")
            composite_over_rgb_in_blender(
                capture_dir=capture_dir,
                overlay_dir=output_dir,
                composite_dir=composite_dir,
                frame_start=frame_start,
                frame_end=frame_end,
                opacity=float(args.composite_opacity),
            )
    else:
        if bool(args.composite):
            raise RuntimeError("--composite 1 requires --render 1 (it composites the rendered overlays)")
    print("Done.")


if __name__ == "__main__":
    main()
