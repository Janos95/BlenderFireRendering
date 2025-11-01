#!/usr/bin/env python3
"""
Render a HybridFireModel dataset using a pre-configured Blender scene (fire.blend).

The fire.blend file must sit next to this script and contain at least:
  - An object named "FlowCube" configured as a Fluid Flow (Fire + Smoke, Geometry).
  - A fluid domain object named "SmokeDomain" configured as a Gas domain
    with cache type set to Modular (other settings can be adjusted in Blender).
  - A camera named "DatasetCam" (or simply "Camera"; the script will use the active camera).
  - Optional: materials/lighting/ground plane as desired. The FlowCube should be visible
    if you want to see the cube mesh along with the smoke.

Usage:
  blender -b -P scripts/render_dataset_blender.py -- --run_dir dataset/run_xxx [--samples 32]

The script will:
  * Load fire.blend
  * Read blender_intrinsics.json, camera_matrices.txt, cube_poses.txt from the run directory
  * Keyframe the FlowCube and camera to match the dataset poses
  * Bake the smoke/fire simulation into run_dir/pyro_cache
  * Render frames into run_dir/blender_fire_rgb/frame_XXXXX.png
"""

import argparse
import json
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

BASE_BLEND_NAME = "fire.blend"
FLOW_OBJECT_NAME = "FlowCube"
DOMAIN_OBJECT_NAME = "SmokeDomain"
CAMERA_OBJECT_NAME = "DatasetCam"
FLOW_BASE_MESH_NAME = "FlowCube_Base"

MODES = {"rgb", "blender", "overlay", "diff"}


def ensure_directory(path: Path, label: str):
    path.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        sys.exit(f"Failed to create {label}: {path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Render HybridFireModel dataset with fire simulation")
    parser.add_argument("--run_dir", required=True, help="Path to dataset run directory")
    parser.add_argument("--samples", type=int, default=64, help="Render samples (default 64)")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])
    return args


def locate_base_blend() -> Path:
    script_dir = Path(__file__).resolve().parent
    blend_path = script_dir / BASE_BLEND_NAME
    if not blend_path.exists():
        sys.exit(f"fire.blend not found next to the script: {blend_path}")
    return blend_path


def load_base_blend(blend_path: Path):
    bpy.ops.wm.open_mainfile(filepath=str(blend_path))


def load_intrinsics(run_dir: Path):
    intr_path = run_dir / "blender_intrinsics.json"
    if not intr_path.exists():
        sys.exit(f"Missing blender_intrinsics.json in {run_dir}")
    with intr_path.open("r") as f:
        return json.load(f)


def matrix_from_row_major(values):
    vals = [float(v) for v in values]
    return Matrix([vals[0:4], vals[4:8], vals[8:12], vals[12:16]])


def parse_camera_matrices(run_dir: Path):
    path = run_dir / "camera_matrices.txt"
    if not path.exists():
        sys.exit(f"Missing camera_matrices.txt in {run_dir}")
    matrices = {}
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            frame_name = tokens[0]
            T_vals = tokens[4:20]
            matrices[frame_name] = matrix_from_row_major(T_vals)
    return matrices


def parse_cube_poses(run_dir: Path):
    path = run_dir / "cube_poses.txt"
    if not path.exists():
        sys.exit(f"Missing cube_poses.txt in {run_dir}")
    poses = {}
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            frame_name = tokens[0]
            position = (float(tokens[1]), float(tokens[2]), float(tokens[3]))
            quat = (float(tokens[4]), float(tokens[5]), float(tokens[6]), float(tokens[7]))
            T_vals = tokens[8:24]
            poses[frame_name] = {
                "position": position,
                "quaternion": quat,
                "matrix": matrix_from_row_major(T_vals),
            }
    return poses


def setup_compositor(scene, depth_dir: Path):
    ensure_directory(depth_dir, "fire depth directory")
    scene.render.use_compositing = True
    scene.use_nodes = True

    tree = scene.node_tree
    tree.nodes.clear()

    render_layers = tree.nodes.new(type="CompositorNodeRLayers")
    render_layers.location = (0, 300)

    composite = tree.nodes.new(type="CompositorNodeComposite")
    composite.location = (300, 300)
    tree.links.new(render_layers.outputs["Image"], composite.inputs["Image"])

    file_output = tree.nodes.new(type="CompositorNodeOutputFile")
    file_output.name = "FireDepthOutput"
    file_output.label = "FireDepthOutput"
    file_output.location = (300, 0)
    file_output.base_path = str(depth_dir)
    file_output.format.file_format = 'OPEN_EXR'
    file_output.format.color_mode = 'BW'
    file_output.format.color_depth = '32'
    file_output.format.exr_codec = 'ZIP'

    if file_output.file_slots:
        depth_slot = file_output.file_slots[0]
    else:
        depth_slot = file_output.file_slots.new("Depth")
    depth_slot.use_node_format = True
    depth_slot.path = "frame_#####"

    depth_input = file_output.inputs[0]
    tree.links.new(render_layers.outputs["Depth"], depth_input)


def configure_scene(run_dir: Path, intrinsics, samples: int):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    if hasattr(scene, "cycles"):
        scene.cycles.samples = samples
        prefs = bpy.context.preferences.addons.get("cycles")
        if prefs and prefs.preferences.compute_device_type != "NONE":
            scene.cycles.device = "GPU"
        else:
            scene.cycles.device = "CPU"

    scene.render.resolution_x = intrinsics["image_width"]
    scene.render.resolution_y = intrinsics["image_height"]
    scene.render.pixel_aspect_x = intrinsics.get("pixel_aspect", 1.0)
    scene.render.pixel_aspect_y = 1.0

    camera = bpy.data.objects.get(CAMERA_OBJECT_NAME)
    if camera is None:
        camera = scene.camera
    if camera is None:
        sys.exit("No camera found (expected object named DatasetCam or an active scene camera)")

    cam_data = camera.data
    cam_data.lens = intrinsics["lens_mm"]
    cam_data.sensor_width = intrinsics["sensor_width_mm"]
    cam_data.sensor_height = intrinsics["sensor_height_mm"]
    cam_data.clip_start = intrinsics["clip_start"]
    cam_data.clip_end = intrinsics["clip_end"]
    cam_data.shift_x = 0.0
    cam_data.shift_y = 0.0

    flow_cube = bpy.data.objects.get(FLOW_OBJECT_NAME)
    if flow_cube is None:
        sys.exit(f"Object '{FLOW_OBJECT_NAME}' not found in fire.blend")
    flow_mod = None
    for mod in flow_cube.modifiers:
        if mod.type == 'FLUID' and mod.fluid_type == 'FLOW':
            flow_mod = mod
            break
    if flow_mod is None:
        sys.exit(f"{FLOW_OBJECT_NAME} is not configured as a Fluid Flow")
    flow_cube.hide_render = False

    domain = bpy.data.objects.get(DOMAIN_OBJECT_NAME)
    if domain is None:
        sys.exit(f"Object '{DOMAIN_OBJECT_NAME}' not found in fire.blend")

    cache_dir = (run_dir / "pyro_cache").resolve()
    cache_dir.mkdir(exist_ok=True)

    fluid_mod = None
    for mod in domain.modifiers:
        if mod.type == 'FLUID' and mod.fluid_type == 'DOMAIN':
            fluid_mod = mod
            break
    if fluid_mod is None:
        sys.exit(f"{DOMAIN_OBJECT_NAME} is not configured as a Fluid Domain")

    settings = fluid_mod.domain_settings
    settings.cache_directory = str(cache_dir)
    settings.cache_type = 'MODULAR'
    settings.cache_resumable = True

    scene.render.film_transparent = True
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.render.image_settings.compression = 15
    if hasattr(scene.view_settings, "view_transform"):
        scene.view_settings.view_transform = "Standard"

    scene.view_layers[0].use_pass_z = True

    depth_dir = (run_dir / "blender_fire_depth").resolve()
    setup_compositor(scene, depth_dir)

    return scene, camera, flow_cube, domain, settings


def clear_animation(obj):
    if obj.animation_data:
        obj.animation_data_clear()


def apply_matrix_keyframes(obj, matrix: Matrix, frame: int):
    loc, rot, scale = matrix.decompose()
    obj.location = loc
    obj.scale = scale
    obj.rotation_mode = 'QUATERNION'
    obj.rotation_quaternion = rot
    obj.keyframe_insert(data_path="location", frame=frame)
    obj.keyframe_insert(data_path="rotation_quaternion", frame=frame)
    obj.keyframe_insert(data_path="scale", frame=frame)


def bake_simulation(domain_obj, frame_end):
    for obj in bpy.data.objects:
        obj.select_set(False)
    domain_obj.select_set(True)
    bpy.context.view_layer.objects.active = domain_obj

    bpy.ops.fluid.free_all()
    bpy.ops.fluid.bake_all()


def render_frames(scene, output_dir: Path, frame_start: int, frame_end: int):
    output_dir.mkdir(exist_ok=True)
    for frame in range(frame_start, frame_end + 1):
        scene.frame_set(frame)
        scene.render.filepath = str(output_dir / f"frame_{frame - frame_start:05d}")
        bpy.ops.render.render(write_still=True)
        print(f"Rendered frame {frame}")


def main():
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    if not run_dir.exists():
        sys.exit(f"Run directory does not exist: {run_dir}")

    blend_path = locate_base_blend()
    load_base_blend(blend_path)

    intrinsics = load_intrinsics(run_dir)
    cam_mats = parse_camera_matrices(run_dir)
    cube_poses = parse_cube_poses(run_dir)

    frames = sorted(cam_mats.keys())
    if frames != sorted(cube_poses.keys()):
        sys.exit("Camera and cube pose frame sets differ")

    scene, camera, flow_cube, domain, domain_settings = configure_scene(run_dir, intrinsics, args.samples)

    clear_animation(camera)
    clear_animation(flow_cube)

    frame_start = 0
    frame_end = frame_start + len(frames) - 1
    scene.frame_start = frame_start
    scene.frame_end = frame_end

    for idx, frame_name in enumerate(frames):
        frame = frame_start + idx
        scene.frame_set(frame)

        cam_matrix = cam_mats[frame_name]
        apply_matrix_keyframes(camera, cam_matrix, frame)

        cube_matrix = cube_poses[frame_name]["matrix"]
        apply_matrix_keyframes(flow_cube, cube_matrix, frame)

    domain_settings.cache_frame_start = frame_start
    domain_settings.cache_frame_end = frame_end

    bake_simulation(domain, frame_end)

    output_dir = run_dir / "blender_fire_rgb"
    render_frames(scene, output_dir, frame_start, frame_end)

    print(f"All done. Frames written to {output_dir}")


if __name__ == "__main__":
    main()
