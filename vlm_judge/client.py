"""vLLM chat client for the VLM part of the combined judge."""

import asyncio
import base64
import hashlib
import json
import mimetypes
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import httpx
from .config import ExampleConfig, JudgeConfig, PromptConfig
from .checks import judgment_schema, validate_checks, summarize_checks, merge_judges

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}

# Retry each specialist before passing an error back to judge.py.
VLM_MAX_ATTEMPTS = 10
RETRY_BASE_DELAY_SECONDS = 1.0
RETRY_MAX_DELAY_SECONDS = 8.0


@dataclass(frozen=True)
class Candidate:
    """One candidate image and the path to its matching original."""

    image_id: str
    path: Path
    original_path: Path | None


def image_part(path: Path) -> dict[str, Any]:
    """Encode an image for the request."""
    data = path.read_bytes()
    mime_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    digest = hashlib.sha256(data).hexdigest()
    encoded = base64.b64encode(data).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
        # UUID lets vLLM reuse cached processing for example images.
        "uuid": f"sha256-{digest}",
    }


def example_answer(example: ExampleConfig) -> str:
    """Turn a calibration label into an assistant JSON message."""
    return json.dumps(
        {"checks": example.checks},
        ensure_ascii=False,
        separators=(",", ":"),
    )


class SpecialistJudge:
    """One specialist's prompt, examples, and VLM request handling."""

    def __init__(self, config: JudgeConfig, prompt: PromptConfig) -> None:
        self.config = config
        self.prompt = prompt
        self.base_messages = self._build_base_messages()

    def _build_base_messages(self) -> list[dict[str, Any]]:
        """Prepare the system and example turns reused for every candidate."""
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.prompt.system_prompt}]
        for index, example in enumerate(self.prompt.examples, start=1):
            messages.extend(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Calibration example {index}. Assess only your assigned questions: {', '.join(self.prompt.question_ids)}.",
                            },
                            image_part(example.image),
                        ],
                    },
                    {"role": "assistant", "content": example_answer(example)},
                ]
            )
        return messages

    def build_payload(self, candidate_path: Path) -> dict[str, Any]:
        """Add the candidate turn and generation settings to the request."""
        candidate_message = {
            "role": "user",
            "content": [
                {"type": "text", "text": self.prompt.candidate_instruction},
                image_part(candidate_path),
            ],
        }
        return {
            "model": self.config.server.model,
            "messages": [*self.base_messages, candidate_message],
            "temperature": self.config.generation.temperature,
            "top_p": self.config.generation.top_p,
            "top_k": self.config.generation.top_k,
            "seed": self.config.generation.seed,
            "reasoning_effort": self.config.generation.reasoning_effort,
            "thinking_token_budget": self.config.generation.reasoning_budget_tokens,
            "max_tokens": (
                self.config.generation.reasoning_budget_tokens + self.config.generation.final_answer_budget_tokens
            ),
            "chat_template_kwargs": {"enable_thinking": self.config.generation.enable_thinking},
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": f"{self.prompt.judge_id}_checks",
                    "strict": True,
                    "schema": judgment_schema(self.prompt.question_ids),
                },
            },
        }

    async def judge(
        self, client: httpx.AsyncClient, candidate: Candidate, semaphore: asyncio.Semaphore
    ) -> dict[str, Any]:
        """Request one judgment, retrying failed calls or invalid replies."""
        started = time.perf_counter()
        error: Exception | None = None

        for attempt in range(VLM_MAX_ATTEMPTS):
            try:
                payload = self.build_payload(candidate.path)
                # All images and specialists share the same HTTP request limit.
                async with semaphore:
                    response = await client.post("/chat/completions", json=payload)
                response.raise_for_status()
                body = response.json()
                choice = body["choices"][0]
                message = choice["message"]
                finish_reason = choice.get("finish_reason")
                if finish_reason == "length":
                    raise ValueError("model ran out of output tokens")
                # The API reply is JSON; the model's content is another JSON string.
                judgment = json.loads(message["content"])
                checks = validate_checks(judgment, self.prompt.question_ids)
                usage = body.get("usage", {})
                record: dict[str, Any] = {
                    "status": "ok",
                    **summarize_checks(checks),
                    "checks": checks,
                    "latency_seconds": round(time.perf_counter() - started, 6),
                    "attempts": attempt + 1,
                    "finish_reason": finish_reason,
                    "request_id": body.get("id"),
                    "usage": {
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "total_tokens": usage.get("total_tokens"),
                    },
                }
                if self.config.batch.save_model_reasoning:
                    record["model_reasoning"] = message.get("reasoning") or message.get("reasoning_content")
                return record
            except Exception as exc:
                error = exc
                if attempt >= VLM_MAX_ATTEMPTS - 1:
                    break
                await asyncio.sleep(min(RETRY_MAX_DELAY_SECONDS, RETRY_BASE_DELAY_SECONDS * (2**attempt)))

        return {
            "status": "error",
            "decision": None,
            "reason": None,
            "edit_prompt": None,
            "latency_seconds": round(time.perf_counter() - started, 6),
            "attempts": attempt + 1,
            "error": f"{type(error).__name__}: {error}",
        }


class VLLMJudge:
    """Three independent judgments, with a global request limit."""

    def __init__(self, config: JudgeConfig) -> None:
        self.specialists = [SpecialistJudge(config, prompt) for prompt in config.judges]

    async def judge(self, client, candidate, semaphore):
        """Run the three specialists and merge their results for one image."""
        started = time.perf_counter()
        results = await asyncio.gather(*(judge.judge(client, candidate, semaphore) for judge in self.specialists))
        judges = {judge.prompt.judge_id: result for judge, result in zip(self.specialists, results)}
        return merge_judges(judges, time.perf_counter() - started)


def find_original(original_root: Path, relative_path: Path) -> Path:
    """Find the matching original, allowing a different image extension."""
    original_path = original_root / relative_path
    if original_path.is_file():
        return original_path
    matches = [
        original_root / relative_path.with_suffix(extension)
        for extension in sorted(IMAGE_EXTENSIONS)
        if (original_root / relative_path.with_suffix(extension)).is_file()
    ]
    if len(matches) != 1:
        detail = "does not exist" if not matches else "is ambiguous"
        raise ValueError(f"Original image {detail}: {original_path}")
    return matches[0]


def find_images(input_dir: Path, original_dir: Path | None, recursive: bool) -> list[Candidate]:
    """List candidate images with IDs relative to the input directory."""
    root = input_dir.expanduser().resolve()
    original_root = original_dir.expanduser().resolve() if original_dir else None
    iterator = root.rglob("*") if recursive else root.iterdir()
    candidates = []
    for path in sorted(iterator):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative_path = path.relative_to(root)
        original_path = find_original(original_root, relative_path) if original_root is not None else None
        candidates.append(Candidate(relative_path.as_posix(), path.resolve(), original_path))
    return candidates


def completed_image_ids(output: Path, fingerprint: str | None = None) -> set[str]:
    """Read completed IDs from an output file with matching judge settings."""
    completed: set[str] = set()
    if not output.is_file():
        return completed
    with output.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("status") == "ok":
                if fingerprint is not None and record.get("config_fingerprint") != fingerprint:
                    raise ValueError("Output settings differ from the current configuration; use a new output path")
                completed.add(record["image_id"])
    return completed
