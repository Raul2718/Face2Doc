"""Documentize a folder of images, optionally keeping only identity-safe results."""

from __future__ import annotations
import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.nn.functional as functional
import torch.multiprocessing as multiprocessing
import torchvision.transforms as transforms
from PIL import Image
from tqdm.auto import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models.face_recognition.adaface.model import AdaFace
from utils.crop_faces import FaceCropper
from utils.restoration_pipeline import (
    add_restoration_arguments,
    iter_restoration_jobs,
    load_restoration_pipeline,
    restore_image,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
COMPLETED_STATUSES = {"saved", "rejected"}
RestorationJob = tuple[int, Path, Path, Path, str | None]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Batch image restoration with optional identity filtering")
    parser.add_argument(
        "--stage",
        type=int,
        choices=(2, 3),
        help="Use the Face2Doc Stage 2 or 3 LoRA with its Lightning LoRA scale (1.0 or 0.5); "
        "--lora_path and --lightning_lora_scale override these",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", "--input_dir", dest="input_dir", type=Path)
    source.add_argument(
        "--vlm-judge-jsonl",
        "--vlm_judge_jsonl",
        dest="vlm_judge_jsonl",
        type=Path,
        help="Use image paths and per-image edit prompts from VLM judge output",
    )
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=Path, required=True)
    parser.add_argument(
        "--quantization",
        action="store_true",
        help="Use TorchAO FP8 for both transformer and encoder",
    )
    parser.add_argument(
        "--encode_batch_size",
        type=int,
        default=None,
        help="Encode this many images before swapping the encoder for the generation model",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from --report-path, preserving completed records and skipping saved and rejected inputs",
    )
    parser.add_argument(
        "--image-extension",
        "--image_extension",
        choices=("jpg", "png"),
        default=None,
        help="Output image extension (jpg or png); by default, preserve each input extension",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report-path",
        "--report_path",
        dest="report_path",
        type=Path,
        default=None,
        help="JSONL report path recording prompts, seeds, and identity scores; "
        "always written (default: <output-dir>/report.jsonl)",
    )
    parser.add_argument(
        "--loop-num",
        "--loop_num",
        type=int,
        default=1,
        help="Number of candidates to generate per input; keep the best by AdaFace similarity (default: 1)",
    )
    parser.add_argument(
        "--min-similarity",
        "--min_similarity",
        type=float,
        default=None,
        help="Minimum AdaFace similarity required to save a result; omit to accept all results",
    )
    add_restoration_arguments(
        parser,
        model_path="Qwen/Qwen-Image-Edit-2511",
        lora_path=None,
        prompt=(
            "s7ll2f4h, Restore the input image into a high-quality frontal portrait of the person with the face "
            "centered, looking directly at the camera, eyes fully open, mouth closed, with the lips fully sealed, "
            "and a neutral expression. Render a shine-free natural skin tone under neutral white lighting with no "
            "color casts. Hair must not cover the face, eyes or eyebrows. Remove all makeup. Capture the person "
            "from the neck up, wearing a grey top. Use a white background and remove any occlusions or accessories "
            "from the face and head such as hats or eyeglasses."
        ),
        negative_prompt="",
    )
    parser.set_defaults(
        lightning_lora_scale=None,  # set in main() from --stage, else 1.0
        lightning_lora_path=str(
            Path(__file__).resolve().parents[2]
            / "models/lightning_loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors"
        ),
    )
    return parser


def discover_images(input_dir: Path) -> list[RestorationJob]:
    """Return restoration jobs in stable path order."""
    paths = sorted(path for path in input_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    return [(index, path, path, path.relative_to(input_dir), None) for index, path in enumerate(paths)]


def load_vlm_judge_jobs(jsonl_path: Path) -> tuple[Path | None, list[RestorationJob], int]:
    """Load editable VLM judgments and infer their shared source directory."""
    source_root = None
    editable: list[tuple[Path, Path, Path, str]] = []
    skipped = 0
    image_ids: set[Path] = set()

    with jsonl_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            image_path = Path(record["image_path"]).expanduser().resolve()
            original_path = Path(record["original_path"]).expanduser().resolve()
            image_id = Path(record["image_id"])
            if image_id.is_absolute() or image_id == Path(".") or ".." in image_id.parts:
                raise ValueError(f"image_id must be a relative image path: {image_id}")
            if image_id in image_ids:
                raise ValueError(f"duplicate image_id: {image_id}")
            image_ids.add(image_id)

            if source_root is None:
                source_root = image_path.parents[len(image_id.parts) - 1]
            if source_root / image_id != image_path:
                raise ValueError(f"image_path does not match the source directory and image_id: {image_path}")

            edit_prompt = record["edit_prompt"]
            if edit_prompt is None:
                skipped += 1
                continue
            if not image_path.is_file():
                raise FileNotFoundError(image_path)
            if not original_path.is_file():
                raise FileNotFoundError(original_path)
            editable.append((image_path, original_path, image_id, edit_prompt))

    editable.sort(key=lambda item: item[2].as_posix())
    jobs = [
        (index, path, reference, relative, prompt) for index, (path, reference, relative, prompt) in enumerate(editable)
    ]
    return source_root, jobs, skipped


@torch.inference_mode()
def encode_image(image: Image.Image, frs: AdaFace, cropper: FaceCropper, device: torch.device) -> torch.Tensor:
    """Encode one image with the AdaFace preprocessing."""
    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    batch = transform(image).unsqueeze(0).to(device)
    return frs(cropper.crop(batch)).cpu()[0]


def candidate_similarity(feature: torch.Tensor, reference: torch.Tensor) -> float:
    return functional.cosine_similarity(feature.unsqueeze(0), reference.unsqueeze(0), dim=1).item()


def get_output_path(output_dir: Path, relative_path: Path, image_extension: str | None) -> Path:
    """Build a mirrored output path, optionally replacing the image extension."""
    if image_extension is not None:
        relative_path = relative_path.with_suffix(f".{image_extension}")
    return output_dir / relative_path


def restore_images(
    worker_index: int,
    args: argparse.Namespace,
    jobs: list[RestorationJob],
    device_names: list[str],
    report_path: Path,
    report_lock=None,
) -> None:
    device = torch.device(device_names[worker_index])
    assigned_jobs = jobs[worker_index :: len(device_names)]
    if not assigned_jobs:
        return

    if len(device_names) > 1:
        print(f"Worker {worker_index + 1}/{len(device_names)} using {device}: {len(assigned_jobs)} images.")
    print(f"Loading restoration pipeline on {device} ...")
    pipeline = load_restoration_pipeline(args, device)
    pipeline.set_progress_bar_config(disable=True)

    cropper = FaceCropper(device=device, crop_type="mtcnn_aligned_crop", crop_size=112)
    frs = AdaFace(device=device)
    print(f"Pipeline ready on {device}.")

    for job, encoded in tqdm(
        iter_restoration_jobs(pipeline, assigned_jobs, args, device),
        total=len(assigned_jobs),
        desc=f"Restoring ({device})" if len(device_names) > 1 else "Restoring",
        unit="image",
        dynamic_ncols=True,
        position=worker_index,
    ):
        image_index, image_path, reference_path, relative_path, edit_prompt = job
        if encoded is not None:
            encoded = {name: value.to(device) for name, value in encoded.items()}
        if edit_prompt is not None:
            args.prompt = edit_prompt
        current_prompt = args.prompt
        with Image.open(image_path) as image:
            source = image.convert("RGB")

        with Image.open(reference_path) as image:
            reference = encode_image(image.convert("RGB"), frs, cropper, device)

        best = None
        attempt_seeds = []
        attempt_scores = []
        for attempt_index in range(args.loop_num):
            attempt_seed = args.seed + image_index * args.loop_num + attempt_index
            generator = torch.Generator(device=device).manual_seed(attempt_seed)
            restored = restore_image(
                pipeline,
                source,
                args,
                generator,
                prompt_embeddings=encoded,
            )
            feature = encode_image(restored, frs, cropper, device)
            score = candidate_similarity(feature, reference)
            attempt_seeds.append(attempt_seed)
            attempt_scores.append(score)
            print(
                f"{relative_path} attempt {attempt_index + 1}/{args.loop_num}, "
                f"seed={attempt_seed}: similarity={score:.6f}"
            )
            if best is None or score > best[0]:
                best = (score, attempt_index, attempt_seed, restored)

        best_score, best_index, best_seed, restored = best
        accepted = args.min_similarity is None or best_score >= args.min_similarity
        output_path = get_output_path(args.output_dir, relative_path, args.image_extension)
        if accepted:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            restored.save(output_path)
        report_row = {
            "input_path": str(image_path),
            "reference_path": str(reference_path),
            "output_path": str(output_path),
            "prompt": current_prompt,
            "attempt_seeds": attempt_seeds,
            "attempt_scores": [round(score, 8) for score in attempt_scores],
            "best_attempt": best_index + 1,
            "best_seed": best_seed,
            "best_similarity": round(best_score, 8),
            "min_similarity": args.min_similarity,
            "status": "saved" if accepted else "rejected",
        }
        append_report_row(report_path, report_row, report_lock)


def append_report_row(report_path: Path, row: dict, lock=None) -> None:
    """Append one complete JSONL record, serializing writes from multiple workers."""

    with lock if lock is not None else nullcontext():
        with report_path.open("a", encoding="utf-8") as report_file:
            report_file.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_resume_report(report_path: Path) -> list[dict]:
    """Load completed checkpoints and discard only a partial final JSONL record."""
    if not report_path.is_file():
        raise ValueError(f"resume report does not exist: {report_path}")

    rows = []
    seen_inputs: set[Path] = set()
    truncate_at = None
    offset = 0
    with report_path.open("rb") as report_file:
        lines = report_file.readlines()

    last_nonempty = max((index for index, line in enumerate(lines) if line.strip()), default=-1)
    for index, line in enumerate(lines):
        line_offset = offset
        offset += len(line)
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            if index != last_nonempty:
                raise ValueError(f"invalid JSON in resume report on line {index + 1}: {error}") from error
            truncate_at = line_offset
            print(f"Discarding incomplete final record from {report_path}.")
            break
        if not isinstance(row, dict):
            raise ValueError(f"resume report line {index + 1} must contain a JSON object")
        input_path = row.get("input_path")
        status = row.get("status")
        if not isinstance(input_path, str) or not input_path:
            raise ValueError(f"resume report line {index + 1} has no valid input_path")
        if status not in COMPLETED_STATUSES:
            raise ValueError(
                f"resume report line {index + 1} has unsupported status {status!r}; "
                f"expected one of {sorted(COMPLETED_STATUSES)}"
            )
        input_key = Path(input_path).expanduser().resolve()
        if input_key in seen_inputs:
            raise ValueError(f"duplicate input_path in resume report on line {index + 1}: {input_path}")
        seen_inputs.add(input_key)
        rows.append(row)

    if truncate_at is not None:
        with report_path.open("rb+") as report_file:
            report_file.truncate(truncate_at)
    elif lines and not lines[-1].endswith(b"\n"):
        with report_path.open("ab") as report_file:
            report_file.write(b"\n")
    return rows


def pending_resume_jobs(
    jobs: list[RestorationJob], report_rows: list[dict], args: argparse.Namespace
) -> list[RestorationJob]:
    """Validate report checkpoints against this run and return unfinished jobs."""
    jobs_by_input = {job[1].expanduser().resolve(): job for job in jobs}
    completed_inputs = set()
    for row in report_rows:
        input_path = Path(row["input_path"]).expanduser().resolve()
        job = jobs_by_input.get(input_path)
        if job is None:
            raise ValueError(f"resume report input is not part of this run: {row['input_path']}")

        _, _, _, relative_path, _ = job
        expected_output = get_output_path(args.output_dir, relative_path, args.image_extension).expanduser().resolve()
        output_path_value = row.get("output_path")
        if not isinstance(output_path_value, str) or Path(output_path_value).expanduser().resolve() != expected_output:
            raise ValueError(f"resume report output does not match this run for: {row['input_path']}")
        if row["status"] == "saved" and not expected_output.is_file():
            raise ValueError(f"resume report marks an output as saved, but the file is missing: {expected_output}")
        completed_inputs.add(input_path)

    return [job for job in jobs if job[1].expanduser().resolve() not in completed_inputs]


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.stage is not None and args.lora_path is None:
        args.lora_path = str(
            Path(__file__).resolve().parents[2] / f"models/Face2Doc/face2doc-stage-{args.stage}.safetensors"
        )
    if args.lightning_lora_scale is None:
        args.lightning_lora_scale = 0.5 if args.stage == 3 else 1.0
    if args.lora_path is None:
        parser.error("pass --stage or --lora_path")
    if args.encode_batch_size is not None and args.encode_batch_size < 1:
        parser.error("--encode_batch_size must be at least 1")
    if args.loop_num < 1:
        parser.error("--loop-num must be at least 1")
    if args.min_similarity is not None and not -1.0 <= args.min_similarity <= 1.0:
        parser.error("--min-similarity must be between -1 and 1")

    device_names = [name.strip() for name in args.device.split(",")]
    try:
        devices = [torch.device(name) for name in device_names]
    except RuntimeError as error:
        parser.error(str(error))
    if len(devices) > 1 and any(device.type != "cuda" for device in devices):
        parser.error("multiple --device values must all be CUDA devices")
    if (args.quantization or args.encode_batch_size is not None) and any(device.type != "cuda" for device in devices):
        parser.error("--quantization and --encode_batch_size require CUDA devices")

    skipped_null = 0
    if args.input_dir is not None:
        if not args.input_dir.is_dir():
            parser.error(f"--input-dir is not a directory: {args.input_dir}")
        jobs = discover_images(args.input_dir)
        source_description = str(args.input_dir)
        if not jobs:
            print(f"No images found in {args.input_dir}")
            return
    else:
        if not args.vlm_judge_jsonl.is_file():
            parser.error(f"--vlm-judge-jsonl is not a file: {args.vlm_judge_jsonl}")
        try:
            source_root, jobs, skipped_null = load_vlm_judge_jobs(args.vlm_judge_jsonl)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        source_description = str(source_root or args.vlm_judge_jsonl)
        if not jobs:
            print(f"No non-null edit prompts found in {args.vlm_judge_jsonl}")
            return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.report_path or args.output_dir / "report.jsonl"
    if args.resume:
        try:
            report_rows = load_resume_report(report_path)
            jobs = pending_resume_jobs(jobs, report_rows, args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        resumed_count = len(report_rows)
    else:
        resumed_count = 0
        if report_path.is_file() and report_path.stat().st_size:
            parser.error(
                f"report already contains checkpoints: {report_path}; "
                "use --resume to continue or remove the report to start over"
            )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.touch()

    print(f"Found {len(jobs) + resumed_count} editable images in {source_description}")
    if skipped_null:
        print(f"Skipping {skipped_null} records with null edit prompts.")
    if resumed_count:
        print(f"Resuming after {resumed_count} completed images; {len(jobs)} remain.")

    if jobs:
        if len(device_names) == 1:
            restore_images(0, args, jobs, device_names, report_path)
        else:
            report_lock = multiprocessing.get_context("spawn").Lock()
            multiprocessing.spawn(
                restore_images,
                args=(args, jobs, device_names, report_path, report_lock),
                nprocs=len(device_names),
                join=True,
            )

    report_rows = load_resume_report(report_path)
    saved_count = sum(row["status"] == "saved" for row in report_rows)
    rejected_count = sum(row["status"] == "rejected" for row in report_rows)
    print(
        f"\nDone. {saved_count} saved; {rejected_count} rejected; " f"{len(report_rows)} total. Report: {report_path}"
    )


if __name__ == "__main__":
    main()
