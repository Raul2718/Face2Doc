<div align="center">

# Face2Doc: Identity-Preserving Conversion of Unconstrained Face Images into Document-Style Portraits

**Raul Ismayilov**, **Dzemila Sero**, **Luuk Spreeuwers**<br>
University of Twente

[![arXiv](https://img.shields.io/badge/arXiv-2612.32414-b31b1b.svg)](https://arxiv.org/abs/2612.32414)
[![Hugging Face Demo](https://img.shields.io/badge/Hugging_Face-Demo-FF9D00.svg)](https://huggingface.co/spaces/Raul2718/Face2Doc)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Model-FFD21E.svg)](https://huggingface.co/Raul2718/Face2Doc)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

![Face2Doc examples](assets/examples.gif)<br>
<sub>Unconstrained images from [EasyPortrait](https://github.com/hukenovs/easyportrait) and their Face2Doc
Stage 3 portraits. OFIQ Unified Quality (0–100) is the unified quality score of ISO/IEC 29794-5, computed with
[OFIQ](https://github.com/BSI-OFIQ/OFIQ-Project) on the original images and the Face2Doc outputs. Images are used under the
EasyPortrait [license](https://github.com/hukenovs/easyportrait/blob/main/license/en_us.pdf), cropped and converted
with Face2Doc.</sub>

🚀 **Try Face2Doc without installation in the [Hugging Face Space](https://huggingface.co/spaces/Raul2718/Face2Doc).**

</div>

> **Abstract:** *Many face biometric systems, from border and immigration inspection to differential morphing
> attack detection (D-MAD), assume document-style facial images compliant with ISO/IEC 39794-5, which tools such
> as Open Source Face Image Quality (OFIQ) help assess automatically. Since most in-the-wild photographs are
> non-compliant, these systems are often developed on small-scale controlled datasets and degrade on unconstrained
> inputs with variations in pose, expression, or illumination. Rather than adapting these systems to unconstrained
> data, we present Face2Doc, which converts in-the-wild images into identity-preserving, compliant document-style
> portraits, a process we term documentization. The model is trained progressively on controlled portraits, their
> synthetic degradations, and real-world images with curated synthetic targets. Compared to the evaluated
> baselines, which trade identity preservation against OFIQ-assessed quality, our method achieves both, with the
> highest identity similarity and only marginally increased verification error rates. When applied to D-MAD,
> documentization can improve detection, particularly for strongly non-compliant live captures.*

![Face2Doc overview](assets/pipeline.png)<br>
<sub>Overview of Face2Doc. (a) Stage 1 adapts Qwen-Image-Edit-2511 to document-style portraits, Stage 2 learns
documentization from 17 synthetic degradations of each controlled portrait, and Stage 3 extends it to real-world
images with curated targets. (b) All stages share the same model with a stage-specific LoRA. Due to license
restrictions, portraits from [FRLL](https://doi.org/10.6084/m9.figshare.5047666.v5) (CC BY 4.0), with our
synthetic variations of them, and [EasyPortrait](https://github.com/hukenovs/easyportrait) are shown in place of
the Chicago Face Database and CelebA-HQ images.</sub>

## 📑 Table of Contents

- [Models](#-models)
- [Quick Start with Docker](#-quick-start-with-docker)
- [Local Installation](#-local-installation)
- [Inference without Docker](#-inference-without-docker)
- [Training and Data](#-training-and-data)
- [Third-Party Components](#-third-party-components)
- [Acknowledgments](#-acknowledgments)
- [Citation](#-citation)
- [License](#-license)

## 🧩 Models

The LoRAs are available on [Hugging Face](https://huggingface.co/Raul2718/Face2Doc). Both run with the
4-step [Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Edit-2511-Lightning), at about 3.4 s per
1024 × 1024 image on an NVIDIA RTX PRO 6000.

| Model | Trained on | Use it for |
|---|---|---|
| **Face2Doc Stage 3** (default) | real CelebA-HQ images with curated targets | in-the-wild images with more variation, such as makeup, hair over the face, or strong expressions |
| **Face2Doc Stage 2** | synthetic degradations of controlled portraits | somewhat controlled images, even with poor pose, expression, or lighting. It has slightly higher identity similarity, but since its training inputs are synthetic, it tends to carry over attributes of real images such as makeup |

## 🐳 Quick Start with Docker

The fastest way to get started if you only want to documentize images. To train Face2Doc or work with the code,
follow the [Local Installation](#-local-installation) instead.

Docker aligns your input images, documentizes them with Face2Doc Stage 2 or Stage 3, and optionally adds fine
detail with [PiD](https://github.com/nv-tlabs/PiD).

**Requirements**

- NVIDIA GPU with at least **80 GB** VRAM (about 66 GB peak), or **32 GB** with `--quantization`
  (FP8, about 28 GB peak).
- Linux: [Docker Engine](https://docs.docker.com/engine/install/) and the
  [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  Windows: [Docker Desktop](https://docs.docker.com/desktop/setup/install/windows-install/) with the WSL 2 backend
  and a recent NVIDIA driver.
- About 80 GB of free disk space (image plus model weights).

**Steps**

1. Clone this repository:

   ```bash
   git clone https://github.com/Raul2718/Face2Doc.git
   cd Face2Doc
   ```

2. Download the [AdaFace weights](https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view)
   (`adaface_ir101_webface12m.ckpt`) into `models/face_recognition/adaface/checkpoints/`.
3. Run Face2Doc with the directory of images to documentize as input and a directory for the results as output:

   ```bash
   FACE2DOC_INPUT=/path/to/images FACE2DOC_OUTPUT=/path/to/results docker compose run --rm face2doc
   ```

   Images in subdirectories are included, and the results keep the same structure. The output directory is
   created if it does not exist. Relative paths are resolved from the repository root. On Windows PowerShell, set
   both first with `$env:FACE2DOC_INPUT="C:\path\to\images"; $env:FACE2DOC_OUTPUT="C:\path\to\results"` and
   then run `docker compose run --rm face2doc`.

The first run builds the image and downloads the remaining weights once: Qwen-Image-Edit-2511 (~58 GB), the
Face2Doc LoRA and the DECA/FLAME assets. For the latter it asks you to confirm that you registered and accepted
their licenses at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) and
[emoca.is.tue.mpg.de](https://emoca.is.tue.mpg.de). Everything is kept in Docker volumes, so later runs start
immediately and work offline.

The output directory then contains `aligned/` (aligned images with grey background), `stage3/` (documentized
portraits and a `report.jsonl` with the identity similarity per image), `pid/` (with `--pid`) and `logs/`
(images where face alignment fell back). Running again with the same output directory skips images that are
already documentized, so you can add images and only the new ones go through the documentization step.

**Options** (append to the command, e.g. `... docker compose run --rm face2doc run --stage 2 --pid`)

| Option | Effect |
|---|---|
| `run --stage 2` / `run --stage 3` | Face2Doc stage (default: 3) |
| `--quantization --encode_batch_size 32` | FP8 inference for GPUs with 32 GB. The text encoder and the image model take turns on the GPU, swapping once per 32 images (larger values are faster and only use a little more CPU RAM) |
| `--pid` | Re-render the 1024 px results at 2048 px with finer detail using PiD. This downloads PiD and Gemma-2-2B once |
| `--no-align` | Input images are already aligned (skip alignment and background removal) |
| `--gpu 1` | Run the whole pipeline on one chosen GPU, here GPU 1 (numbering as in `nvidia-smi`, default: GPU 0) |
| `--device cuda:0,cuda:1` | Split the documentization step across GPUs 0 and 1: each loads its own model copy and takes half of the images (~2x faster, but every GPU needs the full memory). Alignment and PiD still use GPU 0. Do not combine with `--gpu` |
| `--min-similarity 0.8`, `--loop-num 3`, `--seed 42` | Identity gate, best-of-N attempts, seed |
| `help` / `check` / `download [--pid]` | Usage / show which weights are present / download everything now |

**More environment variables** (set like `FACE2DOC_INPUT` in step 3)

| Variable | Effect |
|---|---|
| `FACE2DOC_HF_CACHE` | Reuse your Hugging Face cache, e.g. `~/.cache/huggingface`, if it already contains Qwen-Image-Edit-2511 |
| `FACE2DOC_ACCEPT_LICENSES=yes` | Accept the DECA/FLAME licenses without the interactive question (after reading them) |

To uninstall, run `docker compose down --volumes`. This **deletes all downloaded weights**.

## 📦 Local Installation

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 \
  --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install -r requirements.txt
bash setup_emoca.sh
```

`setup_emoca.sh` prepares the portrait alignment in `utils/cfd_align.py`:

- installs `chumpy==0.70`,
- downloads the EMOCA code into `external/emoca`,
- after you confirm registration at [flame.is.tue.mpg.de](https://flame.is.tue.mpg.de) and
  [emoca.is.tue.mpg.de](https://emoca.is.tue.mpg.de), downloads only the DECA and FLAME assets it needs.

[EMOCA](https://emoca.is.tue.mpg.de), [DECA](https://github.com/yfeng95/DECA) and [FLAME](https://flame.is.tue.mpg.de)
are licensed by the Max Planck Institute for non-commercial research only and are therefore not part of this
repository.

Then download the weights. Put the [AdaFace weights](https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view)
(`adaface_ir101_webface12m.ckpt`) into `models/face_recognition/adaface/checkpoints/`, and fetch the LoRAs and
the BiRefNet background removal weights:

```bash
source .venv/bin/activate
hf download Raul2718/Face2Doc face2doc-stage-2.safetensors face2doc-stage-3.safetensors --local-dir models/Face2Doc
hf download lightx2v/Qwen-Image-Edit-2511-Lightning Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors \
  --local-dir models/lightning_loras
wget -P models/BiRefNet \
  https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-portrait-epoch_150.pth
```

Qwen-Image-Edit-2511 (~58 GB) and the face landmark detector used for alignment are downloaded automatically
on first use. The PiD weights are covered in the next section.

## 💻 Inference without Docker

**1. Align** the input images to the median head placement of the training portraits and replace the background with
grey:

```bash
python utils/cfd_align.py apply --src /path/to/images --dst /path/to/aligned --template utils/cfd_calibration.json \
  --remove-background --background-color "#808080" --device cuda:0 --batch-size 8
```

**2. Documentize** with Stage 3 (or `--stage 2`). The stage sets the matching LoRA and Lightning strength:

```bash
python scripts/restoration/restore.py --stage 3 --input-dir /path/to/aligned --output-dir /path/to/results \
  --image_extension png
```

Add `--quantization --encode_batch_size 32` for 32 GB GPUs, or `--device cuda:0,cuda:1` to use several GPUs.
`python scripts/restoration/restore.py --help` lists all options, including the identity gate
(`--min-similarity`) and best-of-N attempts (`--loop-num`).

**3. Optionally enhance detail** with [PiD](https://github.com/nv-tlabs/PiD), which re-renders the 1024 px
portraits at 2048 px:

```bash
hf download nvidia/PiD checkpoints/QwenImage_VAE_2d.pth \
  checkpoints/PiD_v1pt5_res2kto4k_sr4x_official_qwenimage_distill_4step/model_ema_bf16.pth --local-dir external/pid
python scripts/restoration/pid_detail_enhance.py --input-dir /path/to/results --output-dir /path/to/enhanced
```

Its Gemma-2-2B text encoder is downloaded automatically on first use. The
[PiD weights](https://huggingface.co/nvidia/PiD) are licensed by NVIDIA under the NVIDIA Source Code License
(see the model page) and are not part of this repository.

## 🧠 Training and Data

Training data is not part of this repository. The scripts to rebuild the training data and
to train all three stages are:

- [`training/`](training/README.md): data preparation and training of Stages 1–3 with
  [ai-toolkit](https://github.com/ostris/ai-toolkit), including the identity loss.
- [`corruptions/`](corruptions/README.md): the 17 synthetic degradations used as Stage 2 inputs.
- [`vlm_judge/`](vlm_judge/README.md): the SegFace and VLM checks used to curate the Stage 3 targets.

## 🔗 Third-Party Components

| Path | Source | License |
|---|---|---|
| `training/ai-toolkit/` | [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit) at `af59406`, modified (`toolkit/` data loading) and extended (`extensions/id_loss_trainer/`) | MIT |
| `corruptions/create_corruptions.py` | adapted from [hendrycks/robustness](https://github.com/hendrycks/robustness) (ImageNet-C) | Apache-2.0 |
| `external/BiRefNet/` | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | MIT |
| `external/SegFace/` | [Kartik-3004/SegFace](https://github.com/Kartik-3004/SegFace) | MIT |
| `external/pid/` | [nv-tlabs/PiD](https://github.com/nv-tlabs/PiD) `pid/` package at `2c8814c`, unmodified except that its two unit-test files (`*_test.py`) are left out. Weights not included (NVIDIA NSCLv1) | Apache-2.0 |
| `models/mtcnn/`, `.../id_loss_trainer/mtcnn/` | adapted from [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) | MIT |
| `models/face_recognition/adaface/`, `.../id_loss_trainer/adaface/` | adapted from [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace) | MIT |
| `external/emoca/` (not included, fetched by `setup_emoca.sh`) | [radekd91/emoca](https://github.com/radekd91/emoca) | MPI non-commercial |

## 🤝 Acknowledgments

This research was funded by the European Union under the Horizon Europe programme, Grant Agreement
No. 101121280 (EINSTEIN). Views and opinions expressed are however those of the author(s) only and do not
necessarily reflect the views of the EU/Executive Agency. Neither the EU nor the granting authority can be held
responsible for them.

![Funded by the European Union](assets/eu-funding-icon.png)

## 📝 Citation

If you use Face2Doc in your research, please cite:

```bibtex
@article{ismayilov2026face2doc,
  title   = {{Face2Doc}: Identity-Preserving Conversion of Unconstrained Face Images into Document-Style Portraits},
  author  = {Ismayilov, Raul and Sero, Dzemila and Spreeuwers, Luuk},
  journal = {arXiv preprint arXiv:2612.32414},
  year    = {2026}
}
```

## 📄 License

The Face2Doc code is released under the [MIT License](LICENSE). Third-party components keep their own licenses
(table above). The example figure `assets/examples.gif` is shared under the
[EasyPortrait license](https://github.com/hukenovs/easyportrait/blob/main/license/en_us.pdf), like the images it is
based on. The face images in the overview figure `assets/pipeline.png` keep their licenses: FRLL portraits and
their variations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and EasyPortrait images under
the EasyPortrait license.
