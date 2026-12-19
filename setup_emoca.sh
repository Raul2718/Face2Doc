#!/usr/bin/env bash
# Set up EMOCA/FLAME for utils/cfd_align.py (face alignment).
#
# Run AFTER installing PyTorch and requirements.txt:
#   bash setup_emoca.sh
#   bash setup_emoca.sh --assets-only    # only step 3 (used by the Docker image)
#
# What it does:
#   1. installs chumpy==0.70
#   2. clones EMOCA into external/emoca
#   3. downloads only the DECA and FLAME assets alignment needs, after you confirm
#      that you registered and accepted the licenses at flame.is.tue.mpg.de and emoca.is.tue.mpg.de
#
# EMOCA, DECA and FLAME are licensed by MPI for non-commercial research only and may not be
# redistributed, which is why they are fetched here
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
EMOCA_DIR="$ROOT/external/emoca"
EMOCA_URL="https://github.com/radekd91/emoca.git"
EMOCA_COMMIT="e0be0dbc2d32629ae384ae10c0b7974948c994fd"   # release/EMOCA_v2
ASSET_URL="https://download.is.tue.mpg.de/emoca/assets"
REQUIRED_ASSETS=(
  "assets/DECA/data/deca_model.tar"
  "assets/FLAME/geometry/generic_model.pkl"
  "assets/FLAME/geometry/landmark_embedding.npy"
)

step() { printf '\n==> %s\n' "$*"; }
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

ASSETS_ONLY=0
case "${1:-}" in
  "") ;;
  --assets-only) ASSETS_ONLY=1 ;;
  *) die "unknown option $1 (only --assets-only is supported)" ;;
esac

if [ "$ASSETS_ONLY" -eq 0 ]; then

# 0. Python environment with PyTorch
[ -x "$PYTHON" ] || die "Python not found at $PYTHON (create the venv first or set PYTHON=...)"
"$PYTHON" -c "import torch" 2>/dev/null || die "PyTorch is not installed in $PYTHON; install it first"
"$PYTHON" -c "import numpy, scipy, face_alignment, skimage" 2>/dev/null \
  || die "Missing packages in $PYTHON; run 'pip install -r requirements.txt' first"

# 1. chumpy
step "chumpy"
if "$PYTHON" -m pip show -q chumpy 2>/dev/null; then
  echo "already installed"
else
  "$PYTHON" -m pip install --no-build-isolation chumpy==0.70
fi

# 2. EMOCA source
step "EMOCA source ($EMOCA_COMMIT)"
if [ -f "$EMOCA_DIR/gdl/models/DecaFLAME.py" ]; then
  echo "already present: $EMOCA_DIR"
else
  mkdir -p "$(dirname "$EMOCA_DIR")"
  git init -q "$EMOCA_DIR"
  git -C "$EMOCA_DIR" remote add origin "$EMOCA_URL"
  if ! git -C "$EMOCA_DIR" fetch -q --depth 1 origin "$EMOCA_COMMIT"; then
    echo "shallow fetch by commit failed; fetching the release branch instead"
    git -C "$EMOCA_DIR" fetch -q origin release/EMOCA_v2
  fi
  git -C "$EMOCA_DIR" checkout -q --detach "$EMOCA_COMMIT"
  echo "checked out $(git -C "$EMOCA_DIR" rev-parse --short HEAD)"
fi

fi

# 3. DECA + FLAME assets
step "DECA and FLAME assets"
missing=0
for f in "${REQUIRED_ASSETS[@]}"; do [ -f "$EMOCA_DIR/$f" ] || missing=1; done
if [ "$missing" -eq 0 ]; then
  echo "already present"
else
  echo "These assets require registration and accepting the license terms at:"
  echo "  https://flame.is.tue.mpg.de   (FLAME)"
  echo "  https://emoca.is.tue.mpg.de   (EMOCA/DECA)"
  if [ "${FACE2DOC_ACCEPT_LICENSES:-}" = yes ]; then
    echo "Licenses accepted via FACE2DOC_ACCEPT_LICENSES=yes."
  else
    for site in flame.is.tue.mpg.de emoca.is.tue.mpg.de; do
      read -r -p "I have registered and agreed to the license terms at https://$site (y/n) " yn
      case "$yn" in [Yy]*) ;; *) die "license not accepted; assets not downloaded" ;; esac
    done
  fi
  command -v unzip >/dev/null || die "unzip is required"
  mkdir -p "$EMOCA_DIR/assets"
  for zip in DECA.zip FLAME.zip; do
    echo "downloading $zip"
    if command -v wget >/dev/null; then
      wget -q --show-progress "$ASSET_URL/$zip" -O "$EMOCA_DIR/assets/$zip"
    else
      curl -fL "$ASSET_URL/$zip" -o "$EMOCA_DIR/assets/$zip"
    fi
    unzip -q -o "$EMOCA_DIR/assets/$zip" -d "$EMOCA_DIR/assets"
    rm -f "$EMOCA_DIR/assets/$zip"
  done
fi
for f in "${REQUIRED_ASSETS[@]}"; do
  [ -f "$EMOCA_DIR/$f" ] || die "missing after download: external/emoca/$f"
done

[ "$ASSETS_ONLY" -eq 1 ] && { echo "DECA/FLAME assets ready."; exit 0; }

# 4. Check that alignment can load everything
step "check"
cd "$ROOT"
"$PYTHON" - <<'EOF'
import utils.cfd_align as cfd
import chumpy, gdl
print("utils/cfd_align.py imports OK; EMOCA from", gdl.__file__.rsplit("/gdl/", 1)[0])
EOF
echo "EMOCA setup complete."
