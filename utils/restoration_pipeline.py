"""Shared Qwen/FireRed restoration pipeline setup and inference."""

import argparse
from pathlib import Path
import torch
from diffusers import QwenImageEditPlusPipeline
from PIL import Image


def _load_lora(pipeline, path, adapter_name: str) -> None:
    file = Path(path)
    if file.is_file():
        pipeline.load_lora_weights(str(file.parent), weight_name=file.name, adapter_name=adapter_name)
    else:
        pipeline.load_lora_weights(str(path), adapter_name=adapter_name)


def add_restoration_arguments(
    parser: argparse.ArgumentParser,
    *,
    model_path: str | None,
    lora_path: str | None = None,
    prompt: str,
    negative_prompt: str,
    device: str | None = "cuda:0",
) -> None:
    """Add the model, adapter, and generation arguments."""
    model_options = {
        "dest": "model_path",
        "help": "Hugging Face model ID or local Diffusers model path",
    }
    if model_path is None:
        model_options["required"] = True
    else:
        model_options["default"] = model_path

    parser.add_argument("--model_path", "--model_id", **model_options)
    parser.add_argument("--lora_path", default=lora_path, help="Restoration LoRA path")
    parser.add_argument("--lora_scale", type=float, default=1.0)
    parser.add_argument(
        "--lightning_lora_path", default=None, help="Lightning LoRA path; pass an empty string to disable"
    )
    parser.add_argument("--lightning_lora_scale", type=float, default=1.0)
    parser.add_argument("--device", default=device)
    parser.add_argument("--fuse_lora", action="store_true", help="Merge all loaded LoRAs into the base model")
    parser.add_argument("--prompt", default=prompt)
    parser.add_argument("--negative_prompt", default=negative_prompt)
    parser.add_argument("--num_inference_steps", type=int, default=4)
    parser.add_argument("--true_cfg_scale", type=float, default=1.0)


@torch.no_grad()
def _quantize_fp8(model, device):
    """Quantize linears on GPU one at a time, leaving the model on CPU."""
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8WeightOnlyConfig,
        quantize_,
    )
    from torchao.quantization.granularity import PerRow

    config = Float8DynamicActivationFloat8WeightConfig(granularity=PerRow())
    for name, layer in model.named_modules():
        if not isinstance(layer, torch.nn.Linear) or name == "lm_head" or ".lora_" in name:
            continue
        # Modulation has very few tokens; retain BF16 computation with FP8 weights
        modulation = ".img_mod." in name or ".txt_mod." in name
        layer.to(device)
        quantize_(layer, Float8WeightOnlyConfig() if modulation else config)
        layer.to("cpu")
    torch.cuda.empty_cache()


@torch.no_grad()
def iter_restoration_jobs(pipeline, jobs, args, device):
    """Encode each chunk on GPU, then swap the encoder for the transformer."""
    batch_size = getattr(args, "encode_batch_size", None)
    if batch_size is None:
        yield from ((job, None) for job in jobs)
        return

    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, calculate_dimensions

    encoder, prompt = pipeline.text_encoder, args.prompt
    try:
        for start in range(0, len(jobs), batch_size):
            pipeline.transformer.to("cpu")
            pipeline.vae.to("cpu")
            torch.cuda.empty_cache()
            pipeline.text_encoder = encoder.to(device)
            chunk = jobs[start : start + batch_size]
            print(f"Encoding {len(chunk)} images on {device} ...")
            encoded = []
            for job in chunk:
                if job[4] is not None:
                    prompt = job[4]
                with Image.open(job[1]) as image:
                    width, height = calculate_dimensions(CONDITION_IMAGE_SIZE, image.width / image.height)
                    condition = pipeline.image_processor.resize(image.convert("RGB"), height, width)
                prompts = {"prompt": prompt}
                if args.true_cfg_scale > 1 and args.negative_prompt is not None:
                    prompts["negative_prompt"] = args.negative_prompt
                embeddings = {}
                for name, text in prompts.items():
                    values, mask = pipeline.encode_prompt(prompt=text, image=[condition], device=device)
                    if mask is None:
                        mask = torch.ones(values.shape[:2], dtype=torch.long, device=device)
                    embeddings[f"{name}_embeds"] = values.cpu()
                    embeddings[f"{name}_embeds_mask"] = mask.cpu()
                encoded.append((job, embeddings))
            encoder.to("cpu")
            pipeline.text_encoder = None  # Let Diffusers infer the execution device from the transformer.
            torch.cuda.empty_cache()
            pipeline.transformer.to(device)
            pipeline.vae.to(device)
            print(f"Generating {len(chunk)} images on {device} ...")
            yield from encoded
    finally:
        pipeline.text_encoder = encoder


def load_restoration_pipeline(
    args: argparse.Namespace,
    device: torch.device,
) -> QwenImageEditPlusPipeline:
    """Load the base model and any requested standard and Lightning LoRAs."""
    if args.num_inference_steps < 1:
        raise ValueError("--num_inference_steps must be at least 1")
    use_fp8 = getattr(args, "quantization", False)
    batch_size = getattr(args, "encode_batch_size", None)
    if (use_fp8 or batch_size is not None) and device.type != "cuda":
        raise ValueError("Quantization and chunked encoding require CUDA")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    pipeline = QwenImageEditPlusPipeline.from_pretrained(str(args.model_path), torch_dtype=torch.bfloat16)
    adapter_names = []
    adapter_weights = []

    if args.lora_path:
        _load_lora(pipeline, args.lora_path, "restoration")
        adapter_names.append("restoration")
        adapter_weights.append(args.lora_scale)
    if args.lightning_lora_path:
        _load_lora(pipeline, args.lightning_lora_path, "lightning")
        adapter_names.append("lightning")
        adapter_weights.append(args.lightning_lora_scale)
    if adapter_names:
        pipeline.set_adapters(adapter_names, adapter_weights=adapter_weights)

    if args.fuse_lora and adapter_names:
        pipeline.fuse_lora(adapter_names=adapter_names, lora_scale=1.0)
        pipeline.unload_lora_weights()
        print("LoRAs fused and unloaded.")

    if use_fp8:
        _quantize_fp8(pipeline.transformer.transformer_blocks, device)
        _quantize_fp8(pipeline.text_encoder, device)
        pipeline.transformer.compile_repeated_blocks(fullgraph=True)
        print("TorchAO FP8 enabled; first generation includes compilation.")
    if batch_size is None:
        pipeline.to(device)
    else:
        pipeline.text_encoder.to(device)
    pipeline.set_progress_bar_config(disable=None)

    return pipeline


@torch.inference_mode()
def restore_image(
    pipeline: QwenImageEditPlusPipeline,
    image: Image.Image,
    args: argparse.Namespace,
    generator: torch.Generator,
    *,
    prompt_embeddings: dict[str, torch.Tensor] | None = None,
) -> Image.Image:
    """Restore one image using the model's standard VAE decode."""
    inputs = {
        "image": [image],
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt if args.true_cfg_scale > 1 else None,
        "generator": generator,
        "true_cfg_scale": args.true_cfg_scale,
        "num_inference_steps": args.num_inference_steps,
        "num_images_per_prompt": 1,
        "height": 1024,
        "width": 1024,
    }
    if prompt_embeddings is not None:
        inputs.update(prompt=None, negative_prompt=None, **prompt_embeddings)

    output = pipeline(**inputs)
    return output.images[0].convert("RGB")
