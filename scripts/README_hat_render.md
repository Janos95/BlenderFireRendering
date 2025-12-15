# Hat frame render (Blender)

This repo includes a small Blender script to render the `hat/hat.obj` mesh using the per-frame camera + part transforms recorded under a `capture_*` directory.

## Run

```bash
blender -b -P scripts/render_hat_frame_blender.py -- \
  --capture_dir capture_20251212_140038 \
  --frame 0 \
  --mesh hat/hat.obj
```

Output defaults to `capture_.../renders/frame_XXXXXX.png` (PNG, transparent by default).

## Fire overlay (from `fire.blend`)

If you have a Mantaflow fire+smoke setup saved as `scripts/fire.blend` (with objects named `hat` and `SmokeDomain`), you can render a transparent fire overlay sequence for a subset of frames:

```bash
blender -b -P scripts/render_capture_fire_blend.py -- \
  --capture_dir capture_20251212_140038 \
  --frame_start 0 \
  --frame_count 30 \
  --quality draft
```

Outputs:
- Overlay RGBA PNGs: `capture_.../fire_overlay_blend/<quality>_f000000_to_000029/frame_XXXXXX.png`
- Mantaflow cache: `capture_.../fire_cache_blend/<quality>_f000000_to_000029/`

To also write the **final composite** over the original RGB frames (in Python), add `--composite 1`:

```bash
blender -b -P scripts/render_capture_fire_blend.py -- \
  --capture_dir capture_20251212_140038 \
  --frame_start 0 \
  --frame_count 30 \
  --quality draft \
  --composite 1
```

This composites inside Blender using Python (no compositor nodes).

Optional: if you prefer compositing outside Blender, `scripts/composite_fire_over_rgb.py` does the same alpha-over in system Python (requires Pillow):
- `python3 -m pip install pillow`
- `python3 scripts/composite_fire_over_rgb.py --capture_dir capture_... --overlay_dir capture_.../fire_overlay_blend/... --frame_start 0 --frame_count 30 --out_dir capture_.../fire_composite_py/...`

Notes:
- The `hat` object is set to **holdout** so it won’t render, but it will **occlude the volume** (so you can composite the fire over the original RGB cleanly).
- If the bake ever produces an empty cache, re-run once; background Mantaflow baking can be flaky. The script also retries automatically (`--bake_retries`).
- Don’t apply transforms on the domain object (especially scale). It can silently invalidate the domain and result in “empty bakes”.
- Gravity/buoyancy comes from `scripts/fire.blend` (configure it there if the fire rises “sideways”).

## Preview in Blender UI

To inspect the animated hat + camera + sim cache interactively in Blender (viewport play/scrub), generate a configured `.blend` copy:

```bash
/Applications/Blender.app/Contents/MacOS/Blender -b -P scripts/render_capture_fire_blend.py -- \
  --capture_dir capture_20251212_140038 \
  --frame_start 0 \
  --frame_count 30 \
  --quality draft \
  --render 0 \
  --skip_bake \
  --save_blend fire_preview.blend
```

Then open `capture_.../fire_preview.blend` in Blender (not background mode) and:
- View through the camera: Numpad `0`
- Set viewport shading to `Rendered` (Cycles) or `Material Preview`
- Press play / scrub the timeline

## Notes

- `views.txt` is treated as a world→camera view matrix; Blender’s camera gets the inverse (camera→world).
- `part_cframes.txt` is treated as a part→world transform (Roblox `CFrame`) and is applied directly to the imported mesh.
- `projection.txt` is treated as a symmetric perspective projection; the script derives vertical FOV from `P[1,1]`.
- The OBJ import is forced to `forward_axis=Y, up_axis=Z` to avoid Blender’s default axis rotation (which is what caused the “90° rotated” looking outputs earlier).
