"""Generate identity-filtered LivePortrait expression edits from images.

This is much smaller than the FLUXSynID generation script:
it calls only the AdvancedLivePortrait ExpressionEditor node and skips
ComfyUI server setup, PuLID, FLUX, prompts, samplers, and VAE work.
"""

from __future__ import annotations

import argparse
import importlib.util
import random
import sys
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torchvision.transforms.functional import pil_to_tensor, to_pil_image

IMAGE_EXTENSIONS = {".png"}
DEFAULT_SIMILARITY_THRESHOLD = 0.85
CROP_FACTOR = 2.0
SRC_RATIO = 1.0

# Default sampling range per control; these are the full ranges of the ExpressionEditor node.
PARAMETER_RANGES = {
    "rotate_pitch": (-20.0, 20.0),
    "rotate_yaw": (-20.0, 20.0),
    "rotate_roll": (-20.0, 20.0),
    "blink": (-20.0, 5.0),
    "eyebrow": (-10.0, 15.0),
    "wink": (0.0, 25.0),
    "pupil_x": (-15.0, 15.0),
    "pupil_y": (-15.0, 15.0),
    "aaa": (-30.0, 120.0),
    "eee": (-20.0, 15.0),
    "woo": (-20.0, 15.0),
    "smile": (-0.3, 1.3),
}

MINOR_CHANGE_RANGES = {
    "blink": (-15.0, -7.0),
    "aaa": (10.0, 50.0),
    "eee": (5.0, 15.0),
    "woo": (10.0, 15.0),
    "smile": (0.5, 1.3),
}


def validate_range(name: str, value: tuple[float, float]) -> None:
    low, high = value
    if low > high:
        raise SystemExit(f"--{name.replace('_', '-')} LOW must be <= HIGH")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate random LivePortrait expression edits.")
    parser.add_argument("--input_path", type=Path, required=True, help="Directory of input PNG images.")
    parser.add_argument("--output_path", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--minor-changes",
        action="store_true",
        help="Use the restricted minor-change controls. Each output randomly uses exactly one or two of: blink, aaa, eee, woo, and smile.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip an output when its destination file already exists.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional seed for reproducible sampled controls.")
    parser.add_argument("--recursive", action="store_true", help="Read input directories recursively.")
    parser.add_argument(
        "--fluxsynid-root",
        type=Path,
        required=True,
        help="Path to the FLUXSynID repo containing ComfyUI and AdvancedLivePortrait.",
    )
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=DEFAULT_SIMILARITY_THRESHOLD,
        help=(
            "Minimum AdaFace cosine similarity required to save an edit. "
            f"Failed attempts are discarded and resampled; this threshold never relaxes. "
            f"Default: {DEFAULT_SIMILARITY_THRESHOLD}."
        ),
    )
    parser.add_argument("--device", default="cuda:0", help="Device for AdaFace identity scoring. Default: cuda:0.")

    for name, default in PARAMETER_RANGES.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            nargs=2,
            type=float,
            default=default,
            metavar=("LOW", "HIGH"),
            help=f"Random range for {name} (ignored with --minor-changes). Default: {default[0]} {default[1]}.",
        )

    return parser.parse_args()


def import_advanced_liveportrait(fluxsynid_root: Path):
    comfyui_dir = fluxsynid_root / "ComfyUI"
    custom_node_dir = comfyui_dir / "custom_nodes" / "comfyui-advancedliveportrait"
    nodes_path = custom_node_dir / "nodes.py"

    if not comfyui_dir.is_dir():
        raise SystemExit(f"Could not find ComfyUI directory: {comfyui_dir}")
    if not nodes_path.is_file():
        raise SystemExit(f"Could not find AdvancedLivePortrait nodes.py: {nodes_path}")

    sys.path.insert(0, str(comfyui_dir))
    original_argv = sys.argv[:]
    sys.argv = [sys.argv[0], "--base-directory", str(comfyui_dir)]
    try:
        try:
            import folder_paths
        except ImportError as exc:
            raise SystemExit(
                "Could not import ComfyUI's folder_paths module. Check --fluxsynid-root and install the "
                "AdvancedLivePortrait requirements (see corruptions/README.md)."
            ) from exc
    finally:
        sys.argv = original_argv

    # The node writes a preview image to the temp directory on every call.
    temp_dir = comfyui_dir / "temp"
    output_dir = comfyui_dir / "output"
    temp_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    folder_paths.set_temp_directory(str(temp_dir))
    folder_paths.set_output_directory(str(output_dir))
    folder_paths.add_model_folder_path("liveportrait", str(fluxsynid_root / "models" / "ComfyUI" / "liveportrait"))
    folder_paths.add_model_folder_path("ultralytics", str(fluxsynid_root / "models" / "ComfyUI" / "ultralytics"))

    spec = importlib.util.spec_from_file_location(
        "comfyui_advancedliveportrait",
        nodes_path,
        submodule_search_locations=[str(custom_node_dir)],
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load AdvancedLivePortrait module from {nodes_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except ModuleNotFoundError as exc:
        missing = exc.name or "a required package"
        raise SystemExit(
            f"Missing dependency while importing AdvancedLivePortrait: {missing}. "
            "Install the AdvancedLivePortrait requirements (see corruptions/README.md)."
        ) from exc

    return module


def image_to_comfy_tensor(image_path: Path) -> torch.Tensor:
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return (pil_to_tensor(image).permute(1, 2, 0).float() / 255.0).unsqueeze(0)


def comfy_tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.squeeze(0).permute(2, 0, 1).clamp(0.0, 1.0)
    return to_pil_image(tensor)


def iter_image_paths(input_dir: Path, recursive: bool) -> list[Path]:
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    return sorted(path for path in iterator if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def choose_minor_controls(rng: random.Random) -> tuple[str, ...]:
    """Choose exactly one or two minor controls with equal probability."""

    number_of_controls = 1 if rng.random() < 0.5 else 2
    return tuple(
        rng.sample(
            list(MINOR_CHANGE_RANGES),
            k=number_of_controls,
        )
    )


def sampled_controls(
    args: argparse.Namespace,
    rng: random.Random,
    minor_control_names: tuple[str, ...] | None,
) -> dict[str, float]:
    if minor_control_names is None:
        controls = {}

        for name in PARAMETER_RANGES:
            low, high = getattr(args, name)
            controls[name] = rng.uniform(low, high)

        return controls

    # In minor mode, every control starts disabled.
    controls = {name: 0.0 for name in PARAMETER_RANGES}

    # Only the selected one or two controls receive nonzero values.
    for name in minor_control_names:
        low, high = MINOR_CHANGE_RANGES[name]
        controls[name] = rng.uniform(low, high)

    return controls


def save_png(image: Image.Image, output_path: Path, icc_profile: bytes | None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, format="PNG", icc_profile=icc_profile)


def load_rgb_image(image_path: Path) -> tuple[Image.Image, bytes | None]:
    with Image.open(image_path) as image:
        icc_profile = image.info.get("icc_profile")
        return ImageOps.exif_transpose(image).convert("RGB"), icc_profile


def import_project_face_cropper():
    """Load this project's FaceCropper despite ComfyUI's top-level `utils` module.

    AdvancedLivePortrait imports ComfyUI first, which places a non-package named
    `utils` in `sys.modules`. Temporarily hide it while importing the local
    `utils.crop_faces` module, then restore it for ComfyUI.
    """

    project_root = Path(__file__).resolve().parents[1]
    comfy_utils = sys.modules.pop("utils", None)
    sys.path.insert(0, str(project_root))
    try:
        from utils.crop_faces import FaceCropper
    finally:
        sys.path.pop(0)
        if comfy_utils is not None:
            sys.modules["utils"] = comfy_utils

    return FaceCropper


class IdentitySimilarity:
    def __init__(self, device: torch.device):
        import torchvision.transforms as transforms

        from models.face_recognition.adaface.model import AdaFace

        FaceCropper = import_project_face_cropper()

        self.device = device
        self.transform = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
        self.face_cropper = FaceCropper(device=device, crop_type="mtcnn_aligned_crop", crop_size=112)
        self.frs = AdaFace(device=device)

    def image_to_tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)

    def similarity(self, source: Image.Image, generated: Image.Image) -> float:
        import torch.nn.functional as torch_f

        source_tensor = self.image_to_tensor(source)
        generated_tensor = self.image_to_tensor(generated)

        with torch.no_grad():
            source_crop = self.face_cropper.crop(source_tensor)
            generated_crop = self.face_cropper.crop(generated_tensor)
            source_features = self.frs(source_crop)
            generated_features = self.frs(generated_crop)

        return torch_f.cosine_similarity(source_features, generated_features, dim=1).item()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    if args.seed is not None:
        torch.manual_seed(args.seed)

    input_dir = args.input_path.expanduser().resolve()
    output_dir = args.output_path.expanduser().resolve()
    fluxsynid_root = args.fluxsynid_root.expanduser().resolve()

    for name in PARAMETER_RANGES:
        validate_range(name, getattr(args, name))

    if not input_dir.is_dir():
        raise SystemExit(f"--input_path must be a directory: {input_dir}")
    image_paths = iter_image_paths(input_dir, args.recursive)
    if not image_paths:
        raise SystemExit(f"No supported input images found: {input_dir}")
    if not 0.0 < args.similarity_threshold <= 1.0:
        raise SystemExit("--similarity-threshold must be in the interval (0, 1]")

    liveportrait = import_advanced_liveportrait(fluxsynid_root)
    expression_editor = liveportrait.ExpressionEditor()
    scorer = IdentitySimilarity(device=torch.device(args.device))

    print(
        f"Generating {len(image_paths)} LivePortrait image(s) with fixed identity threshold "
        f"{args.similarity_threshold:.4f}."
    )
    with torch.inference_mode():
        for image_path in image_paths:
            src_image = image_to_comfy_tensor(image_path)
            source_image, icc_profile = load_rgb_image(image_path)
            final_path = output_dir / image_path.relative_to(input_dir).with_suffix(".png")
            if args.skip_existing and final_path.is_file():
                print(f"{image_path.name}: output already exists, skipping: {final_path}")
                continue

            attempt = 0

            minor_control_names = choose_minor_controls(rng) if args.minor_changes else None

            if minor_control_names is not None:
                print(f"{image_path.name}: minor controls: {', '.join(minor_control_names)}")

            while True:
                attempt += 1
                controls = sampled_controls(args, rng, minor_control_names)
                # sample_ratio and sample_parts only apply with a sample_image, which is not used here.
                result = expression_editor.run(
                    **controls,
                    src_ratio=SRC_RATIO,
                    sample_ratio=1.0,
                    sample_parts="OnlyExpression",
                    crop_factor=CROP_FACTOR,
                    src_image=src_image,
                )
                image = comfy_tensor_to_image(result["result"][0])
                if image.size != source_image.size:
                    raise RuntimeError(
                        f"LivePortrait output dimensions {image.size} do not match "
                        f"source dimensions {source_image.size} for {image_path}"
                    )
                similarity = scorer.similarity(source_image, image)
                print(
                    f"{image_path.name}: attempt {attempt}, "
                    f"similarity {similarity:.4f} / {args.similarity_threshold:.4f}"
                )

                if similarity >= args.similarity_threshold:
                    save_png(image, final_path, icc_profile)
                    print(f"Wrote {final_path}")
                    break

                if attempt % 5 == 0:
                    print(
                        f"{image_path.name}: still resampling controls after {attempt} failed attempts; "
                        "the identity threshold remains unchanged."
                    )


if __name__ == "__main__":
    main()
