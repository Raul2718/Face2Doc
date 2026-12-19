# Synthetic corruptions (Stage 2 inputs)

These scripts create the degraded inputs for Stage 2 training from aligned CFD
portraits. There are 17 corruption types, and each ends up in its own
subfolder `<output>/<corruption>/`. `create_corruptions.py` and `create_ai_corruptions.py`
create these subfolders themselves, while `create_live_portraits.py` writes directly
into the folder you pass (for example `<output>/live_portrait`). Run all commands from
the repository root.

| Script | Corruptions |
|---|---|
| `create_corruptions.py` | `defocus`, `motion`, `contrast`, `brightness`, `darkness`, `pixel`, `shot`, `jpeg`, `dynamic_range`, `grayscale` |
| `create_ai_corruptions.py` | `eyewear`, `hats`, `lighting`, `locations`, `occlusions` (FireRed-Image-Edit-1.1) |
| `create_live_portraits.py` | `live_portrait` (pose, gaze, expression) and `live_portrait_minor` (small eye and mouth changes) |

The FireRed-Image-Edit and LivePortrait edits keep only results that pass an AdaFace identity
check against the input.

## Extra requirements

**FireRed-Image-Edit** (`create_ai_corruptions.py`) needs one extra package in the Face2Doc environment:

```bash
pip install cache-dit==1.5.0
```

**LivePortrait** (`create_live_portraits.py`) uses the AdvancedLivePortrait node from
[FLUXSynID](https://github.com/Raul2718/FLUXSynID):

1. Clone FLUXSynID and download its models, as described in its README.
2. Install the node's requirements into the Face2Doc environment:

   ```bash
   pip install -r /path/to/FLUXSynID/ComfyUI/custom_nodes/comfyui-advancedliveportrait/requirements.txt
   ```

3. Pass `--fluxsynid-root /path/to/FLUXSynID` when running the script (see the commands below).

## Commands used for the paper

```bash
IN=data/chicago_face_db; OUT=data/corrupted_cfd

# Traditional corruptions; severity range per corruption
python -m corruptions.create_corruptions --input_dir $IN --output_dir $OUT --severity 2 4 \
  --corruptions motion brightness shot jpeg darkness grayscale
python -m corruptions.create_corruptions --input_dir $IN --output_dir $OUT --severity 3 5 \
  --corruptions defocus pixel dynamic_range
python -m corruptions.create_corruptions --input_dir $IN --output_dir $OUT --severity 1 3 \
  --corruptions contrast

# FireRed-Image-Edit with fixed prompts (40 steps, CFG 4.0)
for C in eyewear hats lighting locations occlusions; do
  python -m corruptions.create_ai_corruptions --input_dir $IN --output_dir $OUT \
    --corruption $C --device cuda:0 --skip-existing
done

# LivePortrait
FLUXSYNID=/path/to/FLUXSynID
python -m corruptions.create_live_portraits --fluxsynid-root $FLUXSYNID \
  --input_path $IN --output_path $OUT/live_portrait
python -m corruptions.create_live_portraits --fluxsynid-root $FLUXSYNID \
  --input_path $IN --output_path $OUT/live_portrait_minor --minor-changes
```
