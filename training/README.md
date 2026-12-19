# Training Face2Doc

Face2Doc trains rank-32 LoRAs on a frozen
[Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) in three
stages. Training uses [ai-toolkit](https://github.com/ostris/ai-toolkit) (in
`ai-toolkit/`), extended with an identity loss and paired-data loading. The configs
are in `configs/`.

| Stage | Input → target | Initialized from | Config |
|---|---|---|---|
| 1 | caption only → 792 CFD portraits | – | `face2doc-stage-1.yaml` |
| 2 | 17 synthetic degradations of each CFD portrait → the clean portrait | Stage 1 | `face2doc-stage-2.yaml` |
| 3 | CelebA-HQ photos → curated document-style targets (9,471 pairs) | Stage 1 | `face2doc-stage-3.yaml` |

The training data are not included. Sections 1–3 explain how to rebuild them, and
Section 4 how to train. Run commands from the repository root unless a step says
otherwise, using the environment from the main README (Setup). The identity loss
needs the AdaFace weights in `models/face_recognition/adaface/checkpoints/` (see the
main README).

The configs expect this layout:

```
data/
├── chicago_face_db/            Stage 1–2 targets (CFD-*-N.png)
├── corrupted_cfd/<corruption>/ Stage 2 inputs, same file names as the targets
└── CelebA-HQ-Stage3/
    ├── input/<identity>/<name>.jpg
    └── target/<identity>/<name>.png
```

## 1. CFD targets (Stages 1–2)

`data/chicago_face_db/` holds 792 neutral-expression portraits (`CFD-*-N.png`) from
the [Chicago Face Database](https://www.chicagofaces.org/), one per identity, at
1024×1024 on a white background. Portraits with visible teeth or headwear are
excluded. [`cfd_targets.txt`](cfd_targets.txt) lists the 792 file names. The CFD must
be requested from its authors. The script below converts the selected originals to sRGB,
center-crops them to a square and resizes them to 1024×1024:

```bash
python training/prepare_cfd.py --cfd-dir <CFD folder with the original JPGs>
```

## 2. Stage 2 inputs

Stage 2 pairs every CFD portrait with 17 synthetic degradations: 10 traditional,
2 LivePortrait and 5 FireRed-Image-Edit edits. See
[`corruptions/README.md`](../corruptions/README.md) for the scripts and the exact
commands.

## 3. Stage 3 data

Stage 3 trains on CelebA-HQ photos paired with document-style targets that are made
with the Stage 2 LoRA and then curated. Use your own Stage 2 LoRA or download the
released one:

```bash
hf download Raul2718/Face2Doc face2doc-stage-2.safetensors --local-dir models/Face2Doc
```

**a) Inputs.** The script below groups the 30,000 CelebA-HQ images into one folder per
CelebA identity (`id_XXXXX/`). It sorts the identities by ID and keeps the first 80%
(4,974 identities, 24,872 images) for training. It needs `CelebA-HQ-img/` and
`CelebA-HQ-to-CelebA-mapping.txt` from
[CelebAMask-HQ](https://github.com/switchablenorms/CelebAMask-HQ), and the identity
labels `identity_CelebA.txt` from [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html).
Then align the images like any other input:

```bash
python training/prepare_celebahq.py --images <CelebAMask-HQ>/CelebA-HQ-img \
  --mapping <CelebAMask-HQ>/CelebA-HQ-to-CelebA-mapping.txt --identities <CelebA>/identity_CelebA.txt
python utils/cfd_align.py apply --src data/CelebA-HQ-IDs/train --dst data/CelebA-HQ-IDs-aligned \
  --template utils/cfd_calibration.json --remove-background --background-color "#808080" \
  --device cuda:0 --batch-size 16
```

**b) Initial restorations** with an identity gate of 0.8 (AdaFace cosine similarity):

```bash
python scripts/restoration/restore.py \
  --input-dir data/CelebA-HQ-IDs-aligned --output-dir data/CelebA-HQ-train-Face2Doc \
  --lora_path models/Face2Doc/face2doc-stage-2.safetensors --lora_scale 1.0 \
  --num_inference_steps 8 --true_cfg_scale 1.0 --seed 42 --min_similarity 0.8 \
  --image_extension png --report_path restore_reports/celeba-train.jsonl \
  --prompt "s7ll2f4h, Restore the input image into a high-quality frontal portrait of the person with the face centered, looking directly at the camera, eyes fully open, mouth closed, with the lips fully sealed, and a neutral expression. Capture the person from the neck up, wearing a grey top. Use a white background and remove any occlusions or accessories from the face and head such as hats or eyeglasses."
```

**c) Automatic checks** with SegFace and three VLM specialists. Start the vLLM server
first, as described in [`vlm_judge/README.md`](../vlm_judge/README.md):

```bash
python -m vlm_judge.judge --config vlm_judge/config.yaml \
  --input-dir data/CelebA-HQ-train-Face2Doc --original-dir data/CelebA-HQ-IDs-aligned --recursive \
  --output vlm_judge/outputs/celeba-train-vlm-decisions.jsonl
```

**d) Image editing** of the flagged restorations, using the edit prompts from step c
and an identity gate of 0.7:

```bash
python scripts/restoration/restore.py \
  --vlm-judge-jsonl vlm_judge/outputs/celeba-train-vlm-decisions.jsonl \
  --output-dir data/CelebA-HQ-train-Face2Doc-VLM \
  --lora_path models/Face2Doc/face2doc-stage-2.safetensors --lora_scale 0.5 \
  --num_inference_steps 8 --true_cfg_scale 1.0 --seed 42 --min_similarity 0.7 \
  --image_extension png --report_path restore_reports/celeba-train-vlm-edits.jsonl
```

**e) Human inspection** in the browser (`http://127.0.0.1:7862`). For each image, accept
the initial restoration, accept the edited one, or reject both. Decisions are saved
after every click, and the tool resumes where it stopped.

```bash
python scripts/evaluation/review.py \
  --jsonl restore_reports/celeba-train.jsonl \
  --vlm-jsonl restore_reports/celeba-train-vlm-edits.jsonl \
  --output restore_reports/human-review.jsonl
```

**f) Paired folder.** Link every accepted pair into `data/CelebA-HQ-Stage3/`:

```bash
python - <<'EOF'
import json
from pathlib import Path

out = Path("data/CelebA-HQ-Stage3")
for line in open("restore_reports/human-review.jsonl"):
    r = json.loads(line)
    if r["decision"] not in ("accepted", "accepted by VLM"):
        continue
    src, tgt = Path(r["input_path"]), Path(r["output_path"])
    rel = Path(src.parent.name) / src.stem
    for kind, path in (("input", src), ("target", tgt)):
        link = out / kind / rel.with_suffix(path.suffix)
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(path)
EOF
```

## 4. Training

Train Stage 1 first: Stages 2 and 3 start from
`ai-toolkit/output/face2doc-stage-1/face2doc-stage-1.safetensors`. Each run writes its
checkpoints to `training/ai-toolkit/output/<config name>/`.

Paths in the configs are relative to `training/ai-toolkit/`, so they work unchanged
with the `data/` layout above. If your data are elsewhere, edit `folder_path`,
`control_path` and the `path` entries of `control_path_alternatives`. If you start
Stage 2 or 3 from a different Stage 1 LoRA, edit `pretrained_lora_path`.

**With the ai-toolkit UI** (needs Node.js > 20):

```bash
source .venv/bin/activate
cd training/ai-toolkit/ui
npm run build_and_start
```

Open `http://localhost:8675`, create a new job, and load a config with **Import Config**.
Activate the environment first: the UI starts jobs with the `python3` on your `PATH`.

**From the command line:**

```bash
cd training/ai-toolkit
python run.py ../configs/face2doc-stage-1.yaml
python run.py ../configs/face2doc-stage-2.yaml
python run.py ../configs/face2doc-stage-3.yaml
```

| | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| Steps | 5,000 | 3,250 | 8,000 |
| Batch size | 4 | 1 × 4 accumulation | 1 × 4 accumulation |
| Learning rate | 1e-4 | 1e-4 | 3e-5 |
| EMA decay | 0.99 | 0.96 | 0.99 |
| Identity loss | – | η = 0.15, g(t) = 1 − t | η = 0.05, g(t) = t |

The released LoRAs are the final checkpoints of these runs. The identity loss ramps
up linearly from step 250 to 1,250 and is off for t ≥ 0.9.

All stages were trained on one NVIDIA RTX PRO 6000 (96 GB) without quantization.
Stages 2 and 3 use almost all of its memory, so full training needs a GPU with at
least as much memory. ai-toolkit can quantize the model to lower memory use (the
`quantize` options in the config or UI), but this differs from the setup used for the
paper.

### Changes to ai-toolkit

- `extensions/id_loss_trainer/`: the `id_loss_trainer` process. It adds an AdaFace
  identity loss on the one-step estimate of the clean image. The `id_loss` block in
  the configs sets η, g(t) and the ramp, and `id_loss_mode` chooses the identity
  reference per dataset or input folder (`target` or `input`).
- `toolkit/` data loading: `control_path_alternatives` (several input folders per
  target, sampled by weight; used in Stage 2), `control_path_mode:
  same_subfolder_filename` and `target_sampling_mode: uniform_subfolder` (identities
  sampled uniformly; used in Stage 3).
