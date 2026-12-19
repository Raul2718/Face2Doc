# SegFace + VLM portrait judge

This folder contains a portrait quality judge used in Face2Doc. SegFace checks
hair over the face, visible inner mouth, glasses, and hats. Three VLM specialists
check gaze and expression, appearance, and artifacts and background. The checks
are combined into one `ACCEPT` or `REJECT` decision and, where possible, an edit
prompt.

The VLM is [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8).
Each specialist uses its own prompt and calibration examples, but all three call
the same model.

## Configuration

The settings are in `vlm_judge/config.yaml`. The supplied values are those used
for these experiments.

| Setting | What it controls |
| --- | --- |
| `server.base_url`, `server.model` | Address of the OpenAI-compatible vLLM server and the exact model ID it serves. The Docker command below matches the supplied values. |
| `server.timeout_seconds` | Time allowed for each VLM request. The current value is 600 seconds. |
| `generation.reasoning_effort`, `reasoning_budget_tokens`, `final_answer_budget_tokens` | Thinking level and token budgets. The supplied values are `xhigh`, 8192, and 768. |
| `generation.temperature`, `top_p`, `top_k`, `seed`, `enable_thinking` | Sampling and thinking settings used for every specialist request. |
| `segface.weights`, `segface.device` | Checkpoint path (relative to `config.yaml`) and device for SegFace and face landmarks. Download the supplied checkpoint with `hf download kartiknarayan/SegFace convnext_celeba_512/model_299.pt --local-dir models/SegFace` (from the repository root). The supplied device is `cuda:0`; `cpu` is also possible. |
| `segface.hair_above_tol`, `hair_below_tol`, `label_tol` | Minimum mask coverage used to flag hair, inner mouth, glasses, and hats. |
| `batch.concurrency` | Maximum number of simultaneous VLM requests across all images and specialists; currently 32. SegFace scans run one at a time. |
| `batch.log_every`, `save_model_reasoning` | Progress-report interval and whether to include model reasoning in the saved specialist results. |

The `judges` section assigns questions to specialists and points to their
system prompts in `prompts/` and calibration labels in `examples/`. The labels
refer to images in `example_images/`. Change these files to change the rubric or
examples. The calibration images are not included in this repository. They can be
requested from raul.ismayilov@utwente.nl (see [`example_images/README.md`](example_images/README.md)).

## Start the VLM server

Pull the vLLM image:

```bash
docker pull vllm/vllm-openai:qwen38
```

The following command serves the model on GPU 0:

```bash
docker run --rm \
  --name qwen38-face2doc \
  --gpus device=0 \
  --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v vllm-cache:/root/.cache/vllm \
  vllm/vllm-openai:qwen38 \
  Qwen/Qwen3.8-27B-FP8 \
  --host 0.0.0.0 \
  --port 8000 \
  --data-parallel-size 1 \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.90 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --enable-prefix-caching \
  --max-num-seqs 256 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

On the first start, vLLM downloads Qwen3.8-27B-FP8 (about 31 GB) into your Hugging Face cache
(`~/.cache/huggingface`, mounted above) and reuses it afterwards.

For more GPUs, expose them with `--gpus all` (or select specific devices) and
set `--data-parallel-size` to the number of GPUs used by vLLM. Each GPU holds a
complete model replica, increasing throughput. The supplied `segface.device`
is `cuda:0`, so SegFace shares GPU 0 with vLLM; use another GPU or `cpu` if
memory is tight.

On the two RTX PRO 6000 Blackwell GPUs used for the experiments (96 GB each),
vLLM loaded about 29 GiB of model weights per replica. With the same model and
memory settings, it used roughly 85–87 GiB per GPU, mostly for the cache.
This is not a minimum VRAM requirement as smaller GPUs may need a shorter
`--max-model-len` and lower `--gpu-memory-utilization`.

## Run the judge

From the Face2Doc project root, with the vLLM server running:

```bash
python -m vlm_judge.judge \
  --config vlm_judge/config.yaml \
  --input-dir /path/to/stage2_restorations \
  --original-dir /path/to/unconstrained_images \
  --output /path/to/judgments.jsonl
```

- `--input-dir` holds the images to judge: the initial Stage 2 restorations.
- `--original-dir` holds the unconstrained images they were restored from (after alignment). It must have the
  same relative paths as the input directory. A different image extension is fine, for example `.jpg`
  originals for `.png` restorations.
- Add `--recursive` if the input directory contains subdirectories.

Only the restorations are judged. The path of each original is recorded in the output, so that the targeted
second edit (`restore.py --vlm-judge-jsonl`, see the [training README](../training/README.md)) can check the
identity of the edited image against it.

## Results

The output is JSONL, with one record per image. It includes the final decision,
reason and edit prompt, plus SegFace findings and each specialist's checks. An
image is rejected if any check fails. Images that cannot be assessed receive no
final edit prompt.

Rerunning the command skips completed images. If the configuration, prompts or
calibration examples change, use a new output file.
