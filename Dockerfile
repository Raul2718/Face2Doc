# Face2Doc inference image: alignment, documentization (Stage 2 / Stage 3) and optional PiD.
FROM ubuntu:24.04

ARG EMOCA_COMMIT=e0be0dbc2d32629ae384ae10c0b7974948c994fd
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models/huggingface \
    TORCH_HOME=/opt/torch-cache \
    TRITON_CACHE_DIR=/models/triton-cache

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv git wget curl unzip ca-certificates libglib2.0-0 libgomp1 libgl1 \
    gcc python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

# Python environment
RUN python3.12 -m venv /opt/venv
RUN pip install torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && pip install --no-build-isolation chumpy==0.70

# EMOCA code only
RUN git init -q external/emoca \
    && git -C external/emoca remote add origin https://github.com/radekd91/emoca.git \
    && git -C external/emoca fetch -q --depth 1 origin "$EMOCA_COMMIT" \
    && git -C external/emoca checkout -q --detach "$EMOCA_COMMIT" \
    && rm -rf external/emoca/.git

# Weights baked into the image
RUN mkdir -p models/BiRefNet models/lightning_loras \
    && wget -q -O models/BiRefNet/BiRefNet-portrait-epoch_150.pth \
    https://github.com/ZhengPeng7/BiRefNet/releases/download/v1/BiRefNet-portrait-epoch_150.pth \
    && HF_HOME=/tmp/hf hf download lightx2v/Qwen-Image-Edit-2511-Lightning \
    Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors --local-dir models/lightning_loras \
    && rm -rf /tmp/hf models/lightning_loras/.cache
RUN python -c "import face_alignment as fa; fa.FaceAlignment(fa.LandmarksType.TWO_D, device='cpu', face_detector='sfd')"

# Project code
COPY . .

# Weights that live in the persistent /models volume
RUN rm -rf external/emoca/assets external/pid/checkpoints models/Face2Doc logs \
    && ln -s /models/emoca_assets external/emoca/assets \
    && ln -s /models/pid/checkpoints external/pid/checkpoints \
    && ln -s /models/Face2Doc models/Face2Doc \
    && ln -s /out/logs logs \
    && chmod +x docker/entrypoint.sh setup_emoca.sh

# torch.compile (used by --quantization) keeps its compiled kernels in the volume, so they are built only once
ENV TORCHINDUCTOR_CACHE_DIR=/models/inductor-cache

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["run"]
