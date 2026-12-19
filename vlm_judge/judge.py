"""SegFace parsing checks + three independent specialist VLM judgments."""

import argparse
import asyncio
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
import httpx
from .client import (
    Candidate,
    VLLMJudge,
    completed_image_ids,
    find_images,
)
from .checks import EDIT_PROMPT_PREFIX
from .config import JudgeConfig, load_config
from .segface import SegfaceRunner, segface_issues, segface_reason, segface_sentences

# Consecutive image-level VLM failures (no success in between) after which
# the batch is aborted as a likely vLLM outage.
VLM_FAILURE_LIMIT = 10


def now_utc() -> str:
    """Timestamp a result in UTC."""
    return datetime.now(timezone.utc).isoformat()


def base_record(candidate: Candidate) -> dict:
    """Add image identity and paths to every result."""
    return {
        "timestamp_utc": now_utc(),
        "image_id": candidate.image_id,
        "image_path": str(candidate.path),
        "original_path": str(candidate.original_path) if candidate.original_path else None,
    }


def scan_error_record(candidate: Candidate, error: Exception) -> dict:
    """Record an image that SegFace could not scan."""
    # A broken image fails the scan deterministically, so it gets a terminal
    # verdict instead of an error record: rejected, not editable.
    return {
        **base_record(candidate),
        "status": "ok",
        "segface": None,
        "segface_issues": None,
        "segface_sentences": None,
        "vlm_decision": None,
        "vlm_reason": None,
        "vlm_edit_prompt": None,
        "vlm_judges": {},
        "decision": "REJECT",
        "reason": f"SegFace scan failed: {type(error).__name__}: {error}",
        "edit_prompt": None,
        "error": f"{type(error).__name__}: {error}",
    }


def judge_record(candidate: Candidate, scan: dict, vlm: dict) -> dict:
    """Combine SegFace and VLM results into one image verdict."""
    issues = segface_issues(scan)
    sentences = segface_sentences(issues)
    vlm_ok = vlm["status"] == "ok"
    if not vlm_ok:
        # SegFace results are kept. The image gets a terminal REJECT: unjudgeable,
        # not editable, handle manually.
        return {
            **base_record(candidate),
            "status": "ok",
            "segface": scan,
            "segface_issues": issues,
            "segface_sentences": sentences,
            "vlm_decision": None,
            "vlm_reason": vlm["reason"],
            "vlm_edit_prompt": vlm["edit_prompt"],
            "vlm_judges": vlm["vlm_judges"],
            "vlm_latency_seconds": vlm["latency_seconds"],
            "usage": vlm["usage"],
            "decision": "REJECT",
            "reason": f"VLM assessment incomplete: {vlm['error']}",
            "edit_prompt": None,
            "attempts": vlm["attempts"],
            "error": vlm["error"],
        }

    decision = "REJECT" if issues or vlm["decision"] == "REJECT" else "ACCEPT"
    reason_parts = []
    if issues:
        reason_parts.append(segface_reason(issues))
    if vlm["reason"]:
        reason_parts.append(f"VLM: {vlm['reason']}")
    reason = " ".join(reason_parts) or None

    if "no_face" in issues:
        # No face detected: not fixable by editing, so no edit prompt is issued
        # even if the VLM suggested one.
        edit_prompt = None
    else:
        prompts = list(sentences)
        if vlm["edit_prompt"]:
            prompts.append(vlm["edit_prompt"])
        commands = " ".join(prompts)
        edit_prompt = f"{EDIT_PROMPT_PREFIX}{commands}" if commands else None

    record = {
        **base_record(candidate),
        "status": "ok",
        "segface": scan,
        "segface_issues": issues,
        "segface_sentences": sentences,
        "vlm_decision": vlm["decision"],
        "vlm_reason": vlm["reason"],
        "vlm_edit_prompt": vlm["edit_prompt"],
        "decision": decision,
        "reason": reason,
        "edit_prompt": edit_prompt,
        "vlm_latency_seconds": vlm["latency_seconds"],
        "attempts": vlm["attempts"],
        "finish_reason": vlm["finish_reason"],
        "request_id": vlm["request_id"],
        "usage": vlm["usage"],
        "vlm_judges": vlm["vlm_judges"],
    }
    return record


async def run_batch(
    config: JudgeConfig,
    candidates: list[Candidate],
    output: Path,
    concurrency: int,
) -> None:
    """Run both judges for pending images and append their JSONL results."""
    fingerprint = config.fingerprint
    completed_image_ids(output, fingerprint)
    trust_env = urlparse(config.server.base_url).hostname not in {"localhost", "127.0.0.1", "::1"}
    # Check the endpoint before loading SegFace or writing terminal failures.
    async with httpx.AsyncClient(base_url=config.server.base_url, timeout=10, trust_env=trust_env) as client:
        response = await client.get("/models")
        response.raise_for_status()
        models = {model["id"] for model in response.json()["data"]}
        if config.server.model not in models:
            raise ValueError(f"Configured model {config.server.model!r} is not served; available: {sorted(models)}")
    judge = VLLMJudge(config)
    runner = SegfaceRunner(config.segface)
    await runner.ensure_scanner_async()

    semaphore = asyncio.Semaphore(concurrency)
    counts: Counter = Counter()
    started = time.perf_counter()
    abort = asyncio.Event()
    vlm_failure_streak = 0
    failed_ids: list[str] = []

    output.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(
        base_url=config.server.base_url,
        timeout=config.server.timeout_seconds,
        limits=httpx.Limits(max_connections=concurrency),
        trust_env=trust_env,
    ) as client:
        # Append so a resumed run keeps the records already written.
        with output.open("a", encoding="utf-8", buffering=1) as handle:

            async def process(candidate: Candidate) -> None:
                """Scan, judge, and save one image."""
                nonlocal vlm_failure_streak
                if abort.is_set():
                    return
                try:
                    scan = await runner.scan(candidate.path)
                except Exception as error:  # a broken image must not stop the batch
                    record = scan_error_record(candidate, error)
                else:
                    if abort.is_set():
                        return
                    vlm = await judge.judge(client, candidate, semaphore)
                    record = judge_record(candidate, scan, vlm)
                    if record.get("error") is not None:
                        # terminal VLM failure; a batch-wide outage trips the limit
                        vlm_failure_streak += 1
                        failed_ids.append(candidate.image_id)
                        print(
                            f"VLM failed for {candidate.image_id} after {record['attempts']} "
                            f"attempts ({vlm_failure_streak}/{VLM_FAILURE_LIMIT} consecutive): "
                            f"{record['error']}",
                            flush=True,
                        )
                        if vlm_failure_streak >= VLM_FAILURE_LIMIT:
                            abort.set()
                    else:
                        vlm_failure_streak = 0
                record["config_fingerprint"] = fingerprint
                # Each image is one JSON object on its own line.
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

                result = record["decision"] if record["status"] == "ok" else "ERROR"
                counts[result] += 1
                done = sum(counts.values())
                if done % config.batch.log_every == 0 or done == len(candidates):
                    rate = done / (time.perf_counter() - started)
                    print(
                        f"[{done}/{len(candidates)}] accept={counts['ACCEPT']} "
                        f"reject={counts['REJECT']} errors={counts['ERROR']} "
                        f"rate={rate:.2f} images/s",
                        flush=True,
                    )

            # Bound active images as well as HTTP requests. An outage must not
            # leave the entire dataset already queued inside specialist calls.
            pending = iter(candidates)

            async def worker():
                """Take the next image after finishing the current one."""
                while not abort.is_set():
                    candidate = next(pending, None)
                    if candidate is None:
                        return
                    await process(candidate)

            await asyncio.gather(*(worker() for _ in range(min(concurrency, len(candidates)))))

    if abort.is_set():
        raise SystemExit(
            f"Aborting: {VLM_FAILURE_LIMIT} images failed the VLM with no success in between — "
            f"the vLLM endpoint ({config.server.base_url}) is likely down. Failed images: "
            f"{', '.join(failed_ids)}. Completed judgments are saved; rerun the same command to resume."
        )


def parse_args() -> argparse.Namespace:
    """Read the batch paths and runtime options from the CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML judge configuration")
    parser.add_argument("--input-dir", type=Path, required=True, help="Judge all supported images in a directory")
    parser.add_argument(
        "--original-dir",
        "--original_dir",
        type=Path,
        required=True,
        help="Original-image root with the same relative paths as the judged images",
    )
    parser.add_argument("--recursive", action="store_true", help="Recurse below --input-dir")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--concurrency", type=int, help="Maximum active specialist HTTP requests across all images")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip successful IDs in existing JSONL")
    return parser.parse_args()


def main() -> None:
    """Find pending images, then start the async batch."""
    args = parse_args()
    config = load_config(args.config)

    output = args.output.expanduser().resolve()
    concurrency = args.concurrency if args.concurrency is not None else config.batch.concurrency
    if concurrency < 1:
        raise SystemExit("--concurrency must be positive")
    original_dir = args.original_dir.expanduser().resolve()
    if not original_dir.is_dir():
        raise SystemExit(f"Original directory does not exist: {original_dir}")

    input_dir = args.input_dir.expanduser().resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    try:
        candidates = find_images(input_dir, original_dir, args.recursive)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    total_found = len(candidates)
    skipped = 0
    if not args.no_resume:
        try:
            completed = completed_image_ids(output, config.fingerprint)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        candidates = [candidate for candidate in candidates if candidate.image_id not in completed]
        skipped = total_found - len(candidates)
    if args.no_resume and output.is_file() and output.stat().st_size:
        raise SystemExit("--no-resume requires a fresh output path to avoid duplicate image IDs")

    print(
        f"Found {total_found} image(s); skipped {skipped} completed; "
        f"processing {len(candidates)} with vlm_concurrency={concurrency}."
    )
    print(f"Results: {output}")
    if not candidates:
        print("Nothing to process.")
        return
    try:
        asyncio.run(run_batch(config, candidates, output, concurrency))
    except httpx.HTTPError as exc:
        raise SystemExit(f"VLM preflight failed at {config.server.base_url}: {type(exc).__name__}: {exc}") from None


if __name__ == "__main__":
    main()
