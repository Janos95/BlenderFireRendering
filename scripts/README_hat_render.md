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

## Notes

- `views.txt` is treated as a world→camera view matrix; Blender’s camera gets the inverse (camera→world).
- `part_cframes.txt` is treated as a part→world transform (Roblox `CFrame`) and is applied directly to the imported mesh.
- `projection.txt` is treated as a symmetric perspective projection; the script derives vertical FOV from `P[1,1]`.
- The OBJ import is forced to `forward_axis=Y, up_axis=Z` to avoid Blender’s default axis rotation (which is what caused the “90° rotated” looking outputs earlier).
