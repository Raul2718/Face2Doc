"""Apply PiD (https://arxiv.org/abs/2605.23902) detail enhancement to saved images, preserving the folder structure.

Resize to 512px by default, encode with the Qwen VAE, and save PiD's full 4x
output at 2048px. Each image uses the base seed plus its sorted input index.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import chdir
from pathlib import Path

import torch
from PIL import Image
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_ROOT = PROJECT_ROOT / "external"
PID_ROOT = EXTERNAL_ROOT / "pid"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXTERNAL_ROOT))

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EXPERIMENT_NAME = "PiD_v1pt5_res2kto4k_sr4x_official_qwenimage_distill_4step"
DEFAULT_PROMPT = "A sharp, high-quality photograph with fine, natural details."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enhance saved images with Qwen-VAE -> PiD 4x (512px -> 2048px by default)."
    )
    parser.add_argument("--input-dir", "--input_dir", type=Path, required=True, help="Folder containing input images")
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        type=Path,
        required=True,
        help="Destination folder; the input subfolder structure is preserved",
    )
    parser.add_argument(
        "--image-extension",
        "--image_extension",
        choices=("jpg", "png"),
        default=None,
        help="Output image extension (jpg or png); by default, preserve each input extension",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Caption conditioning for PiD; describe the finished image rather than an editing instruction",
    )
    parser.add_argument("--seed", type=int, default=42, help="Base seed, incremented once per image")
    parser.add_argument("--device", default="cuda:0", help="CUDA device for PiD inference")
    parser.add_argument("--pid_steps", type=int, default=4, help="PiD denoising steps")
    parser.add_argument(
        "--pid_input_resolution",
        type=int,
        default=512,
        help=(
            "Resize inputs to this square resolution before VAE encoding and save the full 4x PiD output "
            "(default: 512 produces 2048x2048). Must be a positive multiple of 16."
        ),
    )
    parser.add_argument(
        "--pid_checkpoint_path",
        type=Path,
        default=PID_ROOT / "checkpoints" / EXPERIMENT_NAME / "model_ema_bf16.pth",
    )
    parser.add_argument(
        "--pid_vae_path",
        type=Path,
        default=PID_ROOT / "checkpoints" / "QwenImage_VAE_2d.pth",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Compile PiD for faster repeated inference; the first image will take longer",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace destination images that already exist (otherwise they are skipped)",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    args.input_dir = args.input_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.pid_checkpoint_path = args.pid_checkpoint_path.expanduser().resolve()
    args.pid_vae_path = args.pid_vae_path.expanduser().resolve()

    if not args.input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist: {args.input_dir}")
    if args.output_dir == args.input_dir or args.input_dir in args.output_dir.parents:
        raise ValueError("--output_dir must not be the input directory or a directory inside it")
    if args.pid_steps < 1:
        raise ValueError("--pid_steps must be at least 1")
    if args.pid_input_resolution < 16 or args.pid_input_resolution % 16 != 0:
        raise ValueError("--pid_input_resolution must be a positive multiple of 16")
    if not args.prompt.strip():
        raise ValueError("--prompt must not be empty")
    if not torch.cuda.is_available():
        raise RuntimeError("PiD inference requires a CUDA GPU")
    if torch.device(args.device).type != "cuda":
        raise ValueError("--device must be a CUDA device")
    for asset in (args.pid_checkpoint_path, args.pid_vae_path):
        if not asset.is_file():
            raise FileNotFoundError(f"Required PiD asset not found: {asset}")


def load_pid_model(args: argparse.Namespace):
    torch.cuda.set_device(args.device)
    from pid._src.utils.model_loader import load_model_from_checkpoint

    with chdir(EXTERNAL_ROOT):
        model, _ = load_model_from_checkpoint(
            experiment_name=EXPERIMENT_NAME,
            checkpoint_path=str(args.pid_checkpoint_path),
            config_file="pid/_src/configs/pid/config.py",
            enable_fsdp=False,
            experiment_opts=[f"++model.config.tokenizer.vae_pth={args.pid_vae_path}"],
            strict=False,
        )
    model.eval()
    if args.compile:
        model.enable_compile()
    return model


def tensor_to_pil(sample: torch.Tensor) -> Image.Image:
    """Convert PiD's [C, 1, H, W] or [C, H, W] output in [-1, 1] to RGB."""
    sample = sample.float().cpu().clamp(-1, 1)
    if sample.ndim == 4:
        if sample.shape[1] != 1:
            raise ValueError(f"Expected PiD image time dimension 1, got shape {tuple(sample.shape)}")
        sample = sample.squeeze(1)
    if sample.ndim != 3 or sample.shape[0] != 3:
        raise ValueError(f"Expected PiD output [3, H, W], got shape {tuple(sample.shape)}")
    pixels = ((sample + 1.0) * 127.5).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(pixels, mode="RGB")


def save_image(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    save_options = {}
    if suffix in {".jpg", ".jpeg"}:
        save_options = {"quality": 95, "subsampling": 0}
    temporary_path = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
    image.save(temporary_path, **save_options)
    temporary_path.replace(output_path)


@torch.inference_mode()
def enhance_image(
    model,
    image_path: Path,
    prompt: str,
    steps: int,
    seed: int,
    pid_input_resolution: int = 512,
) -> Image.Image:
    from pid._src.inference.inference_utils import load_input_image

    device = next(model.parameters()).device
    input_tensor = load_input_image(str(image_path))
    input_tensor = torch.nn.functional.interpolate(
        input_tensor,
        size=(pid_input_resolution, pid_input_resolution),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).clamp(-1, 1)
    input_tensor = input_tensor.to(device=device, dtype=torch.bfloat16)
    latent = model.encode_lq_latent(input_tensor).contiguous()

    vae_scale = int(model.vae_encoder.spatial_compression_factor)
    pid_height = int(latent.shape[-2]) * vae_scale * 4
    pid_width = int(latent.shape[-1]) * vae_scale * 4

    batch = {
        model.config.input_caption_key: [prompt],
        "LQ_latent": latent.to(device=device, dtype=torch.bfloat16),
        "degrade_sigma": torch.zeros(1, device=device, dtype=torch.float32),
    }
    sample = model.generate_samples_from_batch(
        batch,
        cfg_scale=1.0,
        num_steps=steps,
        seed=seed,
        shift=None,
        image_size=(pid_height, pid_width),
    )[0]

    return tensor_to_pil(sample)


def main() -> None:
    args = parse_args()
    validate_args(args)

    image_paths = sorted(
        path for path in args.input_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        print(f"No supported images found in {args.input_dir}")
        return

    pending = []
    for image_index, image_path in enumerate(image_paths):
        relative_path = image_path.relative_to(args.input_dir)
        if args.image_extension is not None:
            relative_path = relative_path.with_suffix(f".{args.image_extension}")
        output_path = args.output_dir / relative_path
        if args.overwrite or not output_path.exists():
            pending.append((image_index, image_path, output_path))

    skipped = len(image_paths) - len(pending)
    print(f"Found {len(image_paths)} image(s); pending={len(pending)}, skipped={skipped}")
    if not pending:
        return

    print(f"Loading PiD model and VAE on {args.device} ...")
    model = load_pid_model(args)
    print("PiD ready.")

    progress = tqdm(pending, desc="Enhancing", unit="image", dynamic_ncols=True)
    for image_index, image_path, output_path in progress:
        relative_path = image_path.relative_to(args.input_dir)
        current_seed = args.seed + image_index
        progress.set_postfix_str(relative_path.as_posix(), refresh=False)
        enhanced = enhance_image(
            model, image_path, args.prompt, args.pid_steps, current_seed, args.pid_input_resolution
        )
        save_image(enhanced, output_path)

    print(f"Done. {len(pending)} saved; {skipped} skipped. Output: {args.output_dir}")


if __name__ == "__main__":
    main()
