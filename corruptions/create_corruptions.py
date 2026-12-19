"""Create ImageNet-C style corruptions for a folder of images."""

from __future__ import annotations

import argparse
import random
from io import BytesIO
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as torch_f
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor, to_pil_image

IMAGE_EXTENSIONS = {".png"}

# Most of the corruptions are based on
# https://github.com/hendrycks/robustness/blob/master/ImageNet-C/imagenet_c/imagenet_c/corruptions.py
CORRUPTIONS = (
    "defocus",
    "motion",
    "contrast",
    "brightness",
    "darkness",
    "pixel",
    "shot",
    "jpeg",
    "dynamic_range",
    "grayscale",
)


def tensor_from_image(image: Image.Image) -> torch.Tensor:
    return pil_to_tensor(image.convert("RGB")).float() / 255.0


def image_from_tensor(tensor: torch.Tensor) -> Image.Image:
    return to_pil_image(tensor.clamp(0.0, 1.0))


def apply_rgb_kernel(image: Image.Image, kernel: torch.Tensor) -> Image.Image:
    tensor = tensor_from_image(image).unsqueeze(0)
    kernel = kernel.to(dtype=tensor.dtype, device=tensor.device)
    kernel = kernel.expand(3, 1, kernel.shape[0], kernel.shape[1])
    pad_y = kernel.shape[-2] // 2
    pad_x = kernel.shape[-1] // 2
    tensor = torch_f.pad(tensor, (pad_x, pad_x, pad_y, pad_y), mode="reflect")
    tensor = torch_f.conv2d(tensor, kernel, groups=3)
    return image_from_tensor(tensor.squeeze(0))


def gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        kernel = torch.zeros((size, size), dtype=torch.float32)
        kernel[size // 2, size // 2] = 1.0
        return kernel

    coords = torch.arange(size, dtype=torch.float32) - size // 2
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(x.square() + y.square()) / (2 * sigma * sigma))
    return kernel / kernel.sum()


def disk_kernel(radius: int, alias_blur: float) -> torch.Tensor:
    grid_radius = 8 if radius <= 8 else radius
    coords = torch.arange(-grid_radius, grid_radius + 1, dtype=torch.float32)
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    kernel = ((x.square() + y.square()) <= radius * radius).float()
    kernel = kernel / kernel.sum()

    blur_size = 3 if radius <= 8 else 5
    blur = gaussian_kernel(blur_size, alias_blur)
    padded = torch_f.pad(
        kernel.unsqueeze(0).unsqueeze(0),
        (blur_size // 2, blur_size // 2, blur_size // 2, blur_size // 2),
        mode="reflect",
    )
    kernel = torch_f.conv2d(padded, blur.unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
    return kernel / kernel.sum()


def motion_kernel(radius: int, sigma: int, angle_degrees: float) -> torch.Tensor:
    size = int(max(3, radius * 2 + 1))
    if size % 2 == 0:
        size += 1

    coords = torch.arange(size, dtype=torch.float32) - size // 2
    y, x = torch.meshgrid(coords, coords, indexing="ij")
    angle = torch.tensor(angle_degrees * torch.pi / 180.0)

    along = x * torch.cos(angle) + y * torch.sin(angle)
    across = -x * torch.sin(angle) + y * torch.cos(angle)
    line = torch.exp(-across.square() / (2 * 0.8 * 0.8))
    spread = torch.exp(-along.square() / (2 * float(sigma) * float(sigma)))
    kernel = line * spread * (along.abs() <= radius)
    return kernel / kernel.sum()


def random_tone_curve_lut(severity: int, rng: random.Random) -> torch.Tensor:
    strength = [0.04, 0.08, 0.13, 0.20, 0.28][severity - 1]
    shadow = min(max(0.25 + rng.uniform(-strength, strength), 0.02), 0.48)
    mid = min(max(0.50 + rng.uniform(-strength * 0.7, strength * 0.7), 0.20), 0.80)
    highlight = min(max(0.75 + rng.uniform(-strength, strength), 0.52), 0.98)

    # Keep the curve monotonic so it changes dynamic range without posterizing.
    y_knots = torch.tensor([0.0, *sorted((shadow, mid, highlight)), 1.0])
    x_knots = torch.tensor([0.0, 0.25, 0.50, 0.75, 1.0])
    levels = torch.linspace(0.0, 1.0, 256)
    lut = torch.empty_like(levels)

    for i in range(len(x_knots) - 1):
        start = x_knots[i]
        end = x_knots[i + 1]
        mask = (levels >= start) & (levels <= end)
        fraction = (levels[mask] - start) / (end - start)
        lut[mask] = y_knots[i] + fraction * (y_knots[i + 1] - y_knots[i])

    return lut.clamp(0.0, 1.0)


def apply_lut(tensor: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    indices = (tensor * 255.0).round().long().clamp(0, 255)
    return lut[indices]


def corrupt_defocus(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del rng
    radius, alias_blur = [(3, 0.1), (4, 0.5), (6, 0.5), (8, 0.5), (10, 0.5)][severity - 1]
    return apply_rgb_kernel(image, disk_kernel(radius, alias_blur))


def corrupt_motion(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    radius, sigma = [(10, 3), (15, 5), (15, 8), (15, 12), (20, 15)][severity - 1]
    angle = rng.uniform(-45.0, 45.0)
    return apply_rgb_kernel(image, motion_kernel(radius, sigma, angle))


def corrupt_contrast(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del rng
    factor = [0.4, 0.3, 0.2, 0.1, 0.05][severity - 1]
    tensor = tensor_from_image(image)
    means = tensor.mean(dim=(1, 2), keepdim=True)
    return image_from_tensor((tensor - means) * factor + means)


def corrupt_brightness(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del rng
    increase = [0.1, 0.2, 0.3, 0.4, 0.5][severity - 1]
    tensor = tensor_from_image(image)
    value = tensor.max(dim=0, keepdim=True).values
    new_value = (value + increase).clamp(0.0, 1.0)
    scaled = tensor * (new_value / value.clamp_min(1e-6))
    brightened = torch.where(value > 1e-6, scaled, new_value.expand_as(tensor))
    return image_from_tensor(brightened)


def corrupt_darkness(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del rng
    decrease = [0.1, 0.2, 0.3, 0.4, 0.5][severity - 1]
    tensor = tensor_from_image(image)
    value = tensor.max(dim=0, keepdim=True).values
    new_value = (value - decrease).clamp(0.0, 1.0)
    scaled = tensor * (new_value / value.clamp_min(1e-6))
    darkened = torch.where(value > 1e-6, scaled, new_value.expand_as(tensor))
    return image_from_tensor(darkened)


def corrupt_pixel(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del rng
    scale = [0.6, 0.5, 0.4, 0.3, 0.25][severity - 1]
    width, height = image.size
    small_size = (max(1, int(width * scale)), max(1, int(height * scale)))
    small = image.convert("RGB").resize(small_size, Image.Resampling.BOX)
    return small.resize((width, height), Image.Resampling.BOX)


def corrupt_shot(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del rng
    rate = [60, 25, 12, 5, 3][severity - 1]
    tensor = tensor_from_image(image)
    noisy = torch.poisson(tensor * rate) / float(rate)
    return image_from_tensor(noisy)


def corrupt_jpeg(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del rng
    quality = [25, 18, 15, 10, 7][severity - 1]
    output = BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=quality)
    output.seek(0)
    with Image.open(output) as compressed:
        return compressed.convert("RGB").copy()


def corrupt_dynamic_range(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    gamma_limits = [(0.90, 1.15), (0.80, 1.30), (0.70, 1.55), (0.55, 1.85), (0.45, 2.25)]
    gamma = rng.uniform(*gamma_limits[severity - 1])
    tensor = tensor_from_image(image).pow(gamma)
    tensor = apply_lut(tensor, random_tone_curve_lut(severity, rng))
    return image_from_tensor(tensor)


def corrupt_grayscale(image: Image.Image, severity: int, rng: random.Random) -> Image.Image:
    del severity, rng
    return image.convert("L").convert("RGB")


CORRUPTION_FUNCTIONS: dict[str, Callable[[Image.Image, int, random.Random], Image.Image]] = {
    "defocus": corrupt_defocus,
    "motion": corrupt_motion,
    "contrast": corrupt_contrast,
    "brightness": corrupt_brightness,
    "darkness": corrupt_darkness,
    "pixel": corrupt_pixel,
    "shot": corrupt_shot,
    "jpeg": corrupt_jpeg,
    "dynamic_range": corrupt_dynamic_range,
    "grayscale": corrupt_grayscale,
}


def iter_image_paths(input_dir: Path, recursive: bool) -> list[Path]:
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    paths = [path for path in iterator if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(paths)


def save_png(image: Image.Image, output_path: Path, icc_profile: bytes | None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, format="PNG", icc_profile=icc_profile)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create corrupted PNG copies of a PNG image folder.")
    parser.add_argument("--input_dir", type=Path, help="Folder containing source PNG images.")
    parser.add_argument("--output_dir", type=Path, help="Folder where PNG corruption subfolders are written.")
    parser.add_argument(
        "--severity",
        nargs=2,
        type=int,
        metavar=("MIN", "MAX"),
        default=(1, 5),
        help="Inclusive severity range to sample from for each image. Default: 1 5.",
    )
    parser.add_argument(
        "--corruptions",
        nargs="+",
        choices=CORRUPTIONS,
        default=list(CORRUPTIONS),
        help="Corruptions to generate. Default: all requested corruptions.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Read images recursively and preserve relative subfolders inside each corruption folder.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducible severities/noise.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    min_severity, max_severity = args.severity

    if not input_dir.is_dir():
        raise SystemExit(f"Input path is not a directory: {input_dir}")
    if not (1 <= min_severity <= max_severity <= 5):
        raise SystemExit("--severity must be an inclusive range between 1 and 5, e.g. --severity 2 5")

    rng = random.Random(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    image_paths = iter_image_paths(input_dir, recursive=args.recursive)
    if not image_paths:
        raise SystemExit(f"No supported images found in {input_dir}")

    print(f"Found {len(image_paths)} images.")
    for corruption in args.corruptions:
        corrupt = CORRUPTION_FUNCTIONS[corruption]
        print(f"Generating {corruption}...")
        for image_path in image_paths:
            relative_path = image_path.relative_to(input_dir)
            output_path = output_dir / corruption / relative_path.with_suffix(".png")
            severity = rng.randint(min_severity, max_severity)
            with Image.open(image_path) as image:
                icc_profile = image.info.get("icc_profile")
                corrupted = corrupt(image.convert("RGB"), severity, rng)
            save_png(corrupted, output_path, icc_profile)

    print(f"Done. Wrote outputs to {output_dir}")


if __name__ == "__main__":
    main()
