#!/usr/bin/env bash
# Face2Doc container entrypoint. `docker compose run --rm face2doc help` shows the usage.
#
# Missing weights are downloaded automatically on first use and then reused (kept in Docker volumes).
# The only manual download is AdaFace (see README).
set -euo pipefail
cd /app

IN=/in
OUT=/out

# Run as the owner of the mounted output (or input) folder, so results are not root-owned
# On Docker Desktop (Windows/macOS) mounts appear as root and nothing changes.
if [ "$(id -u)" = 0 ] && [ -z "${FACE2DOC_AS_USER:-}" ]; then
  owner=""
  for d in "$OUT" "$IN"; do
    if [ -d "$d" ] && [ "$(stat -c %u "$d")" != 0 ]; then owner="$(stat -c %u:%g "$d")"; break; fi
  done
  if [ -n "$owner" ]; then
    # Docker creates a missing output folder as root: hand it to the user while it is still empty
    if [ -d "$OUT" ] && [ "$(stat -c %u "$OUT")" = 0 ] && [ -z "$(ls -A "$OUT")" ]; then chown "$owner" "$OUT"; fi
    mkdir -p /models /tmp/face2doc-home
    # Named volumes start root-owned: hand over files not yet owned by the user.
    hand_over() {
      find "$1" -xdev \( ! -uid "${owner%:*}" -o ! -gid "${owner#*:}" \) -exec chown -h "$owner" {} + 2>/dev/null || true
    }
    hand_over /models
    if [ -d /models/huggingface ] && [ "$(stat -c %u /models/huggingface)" = 0 ]; then hand_over /models/huggingface; fi
    chown "$owner" /tmp/face2doc-home
    export HOME=/tmp/face2doc-home FACE2DOC_AS_USER=1
    exec setpriv --reuid "${owner%:*}" --regid "${owner#*:}" --clear-groups "$0" "$@"
  fi
fi

# Settings
FACE2DOC_REPO="${FACE2DOC_REPO:-Raul2718/Face2Doc}"
QWEN_REPO="Qwen/Qwen-Image-Edit-2511"
GEMMA_REPO="Efficient-Large-Model/gemma-2-2b-it"      # PiD text encoder
ADAFACE=models/face_recognition/adaface/checkpoints/adaface_ir101_webface12m.ckpt
ADAFACE_URL="https://drive.google.com/file/d/1dswnavflETcnAuplZj1IOKKP0eM8ITgT/view"
EMOCA_ASSETS=(
  external/emoca/assets/DECA/data/deca_model.tar
  external/emoca/assets/FLAME/geometry/generic_model.pkl
  external/emoca/assets/FLAME/geometry/landmark_embedding.npy
)
PID_FILES=(
  checkpoints/QwenImage_VAE_2d.pth
  checkpoints/PiD_v1pt5_res2kto4k_sr4x_official_qwenimage_distill_4step/model_ema_bf16.pth
)
MARKERS=/models/.face2doc-complete       # one marker per finished download

die() { printf '\nError: %s\n' "$*" >&2; exit 1; }
step() { printf '\n==> %s\n' "$*"; }

usage() {
  cat <<'EOF'
Face2Doc (inference). Images are read from FACE2DOC_INPUT (default ./input), results are written to
FACE2DOC_OUTPUT (default ./output, created if missing), e.g.
  FACE2DOC_INPUT=~/images FACE2DOC_OUTPUT=~/results docker compose run --rm face2doc

  docker compose run --rm face2doc                      documentize ./input with Stage 3 (default)
  docker compose run --rm face2doc run --stage 2        ... with Stage 2
  docker compose run --rm face2doc run --stage 3 --pid  ... plus PiD detail enhancement (2048 px)

Options for run:
  --stage 2|3             Face2Doc stage (default 3)
  --no-align              input images are already aligned (skip alignment + background removal)
  --pid                   also run PiD: 1024 px results re-rendered at 2048 px with finer detail
  --gpu N                 run every step on GPU N (default: GPU 0)
  any restore.py option, e.g.
    --quantization --encode_batch_size 32    lower VRAM use (FP8, fits 32 GB GPUs)
    --min-similarity 0.8 --loop-num 3        identity gate / best of K attempts
    --seed 42
    --device cuda:0,cuda:1                   documentize on several GPUs (instead of --gpu)

Single steps: align | documentize --stage N [--input DIR] | pid [--input DIR]
Other:        download [--pid]   fetch all weights now instead of on first use
              check              show which weights are present
              help
Weights are downloaded automatically when first needed and reused afterwards.
EOF
}

# Weights: check locally, download only what is missing
done_marker() { [ -f "$MARKERS/$1" ]; }
mark_done() { mkdir -p "$MARKERS"; touch "$MARKERS/$1"; }

ensure_hf() {  # ensure_hf <marker> <hf download args...>; hf skips files that are already cached
  local name="$1"; shift
  done_marker "$name" && return 0
  step "Downloading $name (first use only)"
  HF_HUB_OFFLINE=0 hf download "$@" || die "download of $name failed (check the internet connection and rerun)"
  mark_done "$name"
}

ensure_adaface() {
  [ -f "$ADAFACE" ] && return 0
  die "AdaFace weights not found.
  Download adaface_ir101_webface12m.ckpt from $ADAFACE_URL
  and place it in models/face_recognition/adaface/checkpoints/ next to docker-compose.yml."
}

ensure_emoca() {
  local f missing=0
  for f in "${EMOCA_ASSETS[@]}"; do [ -f "$f" ] || missing=1; done
  [ "$missing" -eq 0 ] && return 0
  mkdir -p /models/emoca_assets
  if [ ! -t 0 ] && [ "${FACE2DOC_ACCEPT_LICENSES:-}" != yes ]; then
    die "DECA/FLAME assets are needed once and require accepting their licenses.
  Run interactively (docker compose run --rm face2doc) or set FACE2DOC_ACCEPT_LICENSES=yes after reading
  https://flame.is.tue.mpg.de and https://emoca.is.tue.mpg.de"
  fi
  step "Downloading DECA/FLAME assets"
  bash setup_emoca.sh --assets-only
}

files_present() { local f; for f in "$@"; do [ -f "$f" ] || return 1; done; }

ensure_for_align()   { ensure_emoca; }
ensure_for_stage()   { ensure_adaface
                       ensure_hf qwen-image-edit-2511 "$QWEN_REPO"
                       # weights already in place are used as they are
                       files_present "models/Face2Doc/face2doc-stage-$1.safetensors" && mark_done "face2doc-stage-$1"
                       ensure_hf "face2doc-stage-$1" "$FACE2DOC_REPO" "face2doc-stage-$1.safetensors" --local-dir /models/Face2Doc; }
ensure_for_pid()     { files_present "${PID_FILES[@]/#checkpoints/external/pid/checkpoints}" && mark_done pid
                       ensure_hf pid nvidia/PiD "${PID_FILES[@]}" --local-dir /models/pid
                       # only the files transformers loads
                       ensure_hf gemma-2-2b-it "$GEMMA_REPO" --include "*.json" --include "model-*.safetensors"; }

# Commands
cmd_check() {
  local f
  printf '%-9s %s\n' "$([ -f "$ADAFACE" ] && echo ok || echo MISSING)" "AdaFace (manual download)"
  for f in qwen-image-edit-2511 face2doc-stage-2 face2doc-stage-3 pid gemma-2-2b-it; do
    printf '%-9s %s\n' "$(done_marker "$f" && echo ok || echo -)" "$f"
  done
  local e=ok; for f in "${EMOCA_ASSETS[@]}"; do [ -f "$f" ] || e=-; done
  printf '%-9s %s\n' "$e" "DECA/FLAME assets"
  echo "(- = downloaded automatically when first needed)"
}

cmd_download() {
  local pid=0; for a in "$@"; do case "$a" in --pid) pid=1 ;; *) die "unknown option $a" ;; esac; done
  ensure_for_align; ensure_for_stage 2; ensure_for_stage 3
  [ "$pid" -eq 1 ] && ensure_for_pid
  cmd_check
}

need_input() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ] || die "no images in $1 (set FACE2DOC_INPUT to the directory of images to documentize)"; }

cmd_align() {
  need_input "$IN"; ensure_for_align
  python utils/cfd_align.py apply --src "$IN" --dst "$OUT/aligned" --template utils/cfd_calibration.json \
    --remove-background --background-color "#808080" --device cuda:0 --batch-size 8 "$@"
}

cmd_documentize() {
  local stage=3 input="$OUT/aligned" rest=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --stage) stage="$2"; shift 2 ;;
      --input) input="$2"; shift 2 ;;
      *) rest+=("$1"); shift ;;
    esac
  done
  case "$stage" in 2) lightning=1.0 ;; 3) lightning=0.5 ;; *) die "--stage must be 2 or 3" ;; esac
  need_input "$input"; ensure_for_stage "$stage"
  local out="$OUT/stage$stage" resume=()
  [ -f "$out/report.jsonl" ] && resume=(--resume)   # continue an earlier run; finished images are skipped
  HF_HUB_OFFLINE=1 python scripts/restoration/restore.py --input-dir "$input" --output-dir "$out" \
    --lora_path "models/Face2Doc/face2doc-stage-${stage}.safetensors" --lightning_lora_scale "$lightning" \
    --image_extension png --report-path "$out/report.jsonl" "${resume[@]}" "${rest[@]}"
}

cmd_pid() {
  local input="" rest=()
  while [ $# -gt 0 ]; do case "$1" in --input) input="$2"; shift 2 ;; *) rest+=("$1"); shift ;; esac; done
  [ -n "$input" ] || input=$(ls -dt "$OUT"/stage[23] 2>/dev/null | head -1) || true
  [ -n "$input" ] || die "nothing to enhance yet; run documentize first or pass --input DIR"
  need_input "$input"; ensure_for_pid
  HF_HUB_OFFLINE=1 python scripts/restoration/pid_detail_enhance.py --input-dir "$input" --output-dir "$OUT/pid" "${rest[@]}"
}

cmd_run() {
  local stage=3 align=1 pid=0 rest=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --stage) stage="$2"; shift 2 ;;
      --no-align) align=0; shift ;;
      --pid) pid=1; shift ;;
      *) rest+=("$1"); shift ;;
    esac
  done
  case "$stage" in 2|3) ;; *) die "--stage must be 2 or 3" ;; esac
  need_input "$IN"
  # Fetch everything this run needs up front, so a long run never stops halfway for a download.
  [ "$align" -eq 1 ] && ensure_for_align
  ensure_for_stage "$stage"
  [ "$pid" -eq 1 ] && ensure_for_pid
  local input="$IN"
  if [ "$align" -eq 1 ]; then step "Align + remove background"; cmd_align; input="$OUT/aligned"; fi
  step "Documentize (Stage $stage)"; cmd_documentize --stage "$stage" --input "$input" "${rest[@]}"
  if [ "$pid" -eq 1 ]; then step "PiD"; cmd_pid --input "$OUT/stage$stage"; fi
  step "Done. Results in ./output"
}

[ -d "$OUT" ] && mkdir -p "$OUT/logs"   # utils/cfd_align.py writes its fallback lists to /app/logs -> /out/logs
cmd="${1:-run}"; shift || true
# --gpu N (any command): use only that GPU for every step (alignment, documentization, PiD)
args=()
while [ $# -gt 0 ]; do
  case "$1" in
    --gpu) [ $# -ge 2 ] || die "--gpu needs a GPU index"; export CUDA_VISIBLE_DEVICES="$2"; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
set -- ${args[@]+"${args[@]}"}
case "$cmd" in
  help|-h|--help) usage ;;
  run)         cmd_run "$@" ;;
  download)    cmd_download "$@" ;;
  check)       cmd_check ;;
  align)       cmd_align "$@" ;;
  documentize) cmd_documentize "$@" ;;
  pid)         cmd_pid "$@" ;;
  *)           exec "$cmd" "$@" ;;
esac
