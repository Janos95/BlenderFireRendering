#!/usr/bin/env python3
"""
Render a single frame of the captured hat mesh in Blender.

Usage:
  blender -b -P scripts/render_hat_frame_blender.py -- \
    --capture_dir capture_20251212_140038 \
    --frame 0 \
    --mesh hat/hat.obj

This expects the capture directory to contain:
  - rgb/frame_XXXXXX.png
  - views.txt (row-major 4x4 view matrices, one block per frame)
  - projection.txt (row-major 4x4 projection matrix)
  - part_cframes.txt (row-major 4x4 transforms, one block per frame)

Conventions used (based on the capture evidence):
  - views.txt is a world->camera view matrix (OpenGL-style camera space; -Z forward).
    Blender camera gets camera->world = inverse(view).
  - part_cframes.txt is a part->world transform (Roblox CFrame). It is applied directly.
  - hat.obj is in the same part-local coordinate system; the OBJ import must NOT apply
    Blender's default axis conversion.
"""

import argparse
import math
import struct
import sys
from pathlib import Path

import bpy
from mathutils import Matrix


def parse_args():
    parser = argparse.ArgumentParser(description="Render captured hat mesh for a given frame")
    parser.add_argument("--capture_dir", required=True, help="Capture directory (contains rgb/, views.txt, etc.)")
    parser.add_argument("--frame", type=int, required=True, help="Frame number (e.g. 0)")
    parser.add_argument("--mesh", default="hat/hat.obj", help="Mesh path (OBJ)")
    parser.add_argument("--out", default=None, help="Output PNG path (default: capture_dir/renders/frame_XXXXXX.png)")
    parser.add_argument("--engine", choices=["CYCLES", "EEVEE"], default="EEVEE", help="Render engine")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples (ignored for EEVEE)")
    parser.add_argument("--transparent", type=int, default=1, help="Transparent background (1/0)")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    return args


def frame_name(frame: int) -> str:
    return f"frame_{frame:06d}"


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


def parse_frame_matrices_txt(path: Path) -> dict[str, Matrix]:
    matrices: dict[str, Matrix] = {}
    current_frame = None
    current_rows: list[list[float]] = []

    def commit():
        nonlocal current_frame, current_rows
        if current_frame is None:
            return
        if len(current_rows) != 4 or any(len(r) != 4 for r in current_rows):
            raise ValueError(f"Invalid 4x4 matrix block for {current_frame} in {path}")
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
                current_frame = line
                continue
            row = [float(x) for x in line.split()]
            current_rows.append(row)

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

def ensure_cycles(scene, samples: int):
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = int(samples)


def ensure_eevee(scene):
    # Blender 4 uses BLENDER_EEVEE_NEXT, older uses BLENDER_EEVEE.
    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"


def import_obj(mesh_path: Path):
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "obj_import"):
        # Keep the OBJ vertex coordinates as-authored (Roblox export is Y-up).
        # Blender's defaults would rotate the mesh; we want identity import.
        bpy.ops.wm.obj_import(filepath=str(mesh_path), forward_axis="Y", up_axis="Z")
    else:
        bpy.ops.import_scene.obj(filepath=str(mesh_path), axis_forward="Y", axis_up="Z")
    after = set(bpy.data.objects)
    imported = [obj for obj in (after - before) if obj.type == "MESH"]
    if not imported:
        raise RuntimeError(f"No mesh objects imported from {mesh_path}")
    return imported


def set_flat_material(objs):
    mat = bpy.data.materials.new(name="HatMaterial")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (300, 0)

    emission = nodes.new(type="ShaderNodeEmission")
    emission.location = (0, 0)
    emission.inputs["Color"].default_value = (0.9, 0.9, 0.9, 1.0)
    emission.inputs["Strength"].default_value = 5.0

    links.new(emission.outputs["Emission"], out.inputs["Surface"])

    for obj in objs:
        if obj.data.materials:
            obj.data.materials.clear()
        obj.data.materials.append(mat)


def main():
    args = parse_args()
    capture_dir = Path(args.capture_dir).resolve()
    mesh_path = Path(args.mesh).resolve()

    fn = frame_name(args.frame)
    rgb_path = capture_dir / "rgb" / f"{fn}.png"
    views_path = capture_dir / "views.txt"
    proj_path = capture_dir / "projection.txt"
    cframes_path = capture_dir / "part_cframes.txt"

    if not rgb_path.exists():
        raise FileNotFoundError(f"Missing RGB frame: {rgb_path}")
    if not views_path.exists():
        raise FileNotFoundError(f"Missing views.txt: {views_path}")
    if not proj_path.exists():
        raise FileNotFoundError(f"Missing projection.txt: {proj_path}")
    if not cframes_path.exists():
        raise FileNotFoundError(f"Missing part_cframes.txt: {cframes_path}")
    if not mesh_path.exists():
        raise FileNotFoundError(f"Missing mesh: {mesh_path}")

    width, height = read_png_size(rgb_path)
    view_mats = parse_frame_matrices_txt(views_path)
    part_mats = parse_frame_matrices_txt(cframes_path)
    proj = parse_single_matrix_txt(proj_path)

    if fn not in view_mats:
        raise KeyError(f"Frame not found in views.txt: {fn}")
    if fn not in part_mats:
        raise KeyError(f"Frame not found in part_cframes.txt: {fn}")

    view = view_mats[fn]
    cam_world = view.inverted()
    part_world = part_mats[fn]

    # For a symmetric perspective projection (no principal point shift):
    # P[1,1] ~= 1 / tan(fov_y/2)
    p11 = float(proj[1][1])
    if abs(p11) < 1e-8:
        raise ValueError(f"Invalid projection matrix (P[1,1] near zero): {proj_path}")
    fov_y = 2.0 * math.atan(1.0 / p11)

    out_path = Path(args.out).resolve() if args.out else (capture_dir / "renders" / f"{fn}.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0

    scene.render.film_transparent = bool(args.transparent)
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if args.transparent else "RGB"
    scene.render.filepath = str(out_path)

    if args.engine == "CYCLES":
        ensure_cycles(scene, samples=args.samples)
    else:
        ensure_eevee(scene)

    # Camera
    cam_data = bpy.data.cameras.new(name="CaptureCam")
    cam_data.type = "PERSP"
    cam_data.lens_unit = "FOV"
    cam_data.sensor_fit = "VERTICAL"
    cam_data.angle = fov_y
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100000.0

    cam_obj = bpy.data.objects.new("CaptureCam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    cam_obj.matrix_world = cam_world

    # Light
    light_data = bpy.data.lights.new(name="Sun", type="SUN")
    light_data.energy = 3.0
    light_obj = bpy.data.objects.new(name="Sun", object_data=light_data)
    scene.collection.objects.link(light_obj)
    light_obj.matrix_world = cam_obj.matrix_world.copy()

    # Mesh
    imported = import_obj(mesh_path)
    set_flat_material(imported)

    root = bpy.data.objects.new("HatRoot", None)
    root.empty_display_type = "PLAIN_AXES"
    scene.collection.objects.link(root)
    for obj in imported:
        obj.parent = root
        obj.matrix_parent_inverse = root.matrix_world.inverted()
    root.matrix_world = part_world

    cam_pos = cam_obj.matrix_world.translation
    part_pos = root.matrix_world.translation
    print(f"frame={fn} res={width}x{height} fov_y_deg={math.degrees(fov_y):.3f}")
    print(f"cam_pos={tuple(round(v,6) for v in cam_pos)} part_pos={tuple(round(v,6) for v in part_pos)}")

    bpy.ops.render.render(write_still=True)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
