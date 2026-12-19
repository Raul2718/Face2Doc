from dataclasses import dataclass
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import yaml


@dataclass
class ServerConfig:
    base_url: str
    model: str
    timeout_seconds: float


@dataclass
class GenerationConfig:
    reasoning_budget_tokens: int
    final_answer_budget_tokens: int
    reasoning_effort: str
    temperature: float
    top_p: float
    top_k: int
    seed: int
    enable_thinking: bool


@dataclass
class ExampleConfig:
    image: Path
    checks: dict


@dataclass
class PromptConfig:
    judge_id: str
    question_ids: tuple[str, ...]
    system_prompt: str
    candidate_instruction: str
    examples: list[ExampleConfig]


@dataclass
class SegfaceConfig:
    weights: Path
    device: str | None
    hair_below_tol: float
    hair_above_tol: float
    label_tol: float


@dataclass
class BatchConfig:
    concurrency: int
    log_every: int
    save_model_reasoning: bool


@dataclass
class JudgeConfig:
    """Loaded settings shared by the batch runner and VLM client."""

    server: ServerConfig
    generation: GenerationConfig
    judges: list[PromptConfig]
    segface: SegfaceConfig
    batch: BatchConfig

    @property
    def fingerprint(self) -> str:
        """Identify the judge setup so resumed output cannot mix versions."""
        snapshot = asdict(self)
        snapshot["example_hashes"] = [
            hashlib.sha256(example.image.read_bytes()).hexdigest()
            for judge in self.judges
            for example in judge.examples
        ]
        return hashlib.sha256(json.dumps(snapshot, sort_keys=True, default=str).encode()).hexdigest()


def _resolve(config_dir: Path, value: str) -> Path:
    """Resolve YAML paths relative to the config file's directory."""
    path = Path(value).expanduser()
    return (config_dir / path).resolve() if not path.is_absolute() else path.resolve()


def load_config(path: Path) -> JudgeConfig:
    """Load and validate settings, prompts, and calibration examples."""
    config_path = path.expanduser().resolve()
    root = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config_dir = config_path.parent

    server = root.get("server", {})
    generation = root.get("generation", {})
    segface = root.get("segface", {})
    batch = root.get("batch", {})

    server_config = ServerConfig(
        base_url=server["base_url"].rstrip("/"),
        model=server["model"],
        timeout_seconds=float(server.get("timeout_seconds", 600)),
    )

    reasoning_effort = str(generation.get("reasoning_effort", "medium")).lower()
    if reasoning_effort not in {"low", "medium", "xhigh"}:
        raise ValueError("generation.reasoning_effort must be one of: low, medium, xhigh")

    generation_config = GenerationConfig(
        reasoning_budget_tokens=int(generation.get("reasoning_budget_tokens", 8192)),
        final_answer_budget_tokens=int(generation.get("final_answer_budget_tokens", 768)),
        reasoning_effort=reasoning_effort,
        temperature=float(generation.get("temperature", 0.3)),
        top_p=float(generation.get("top_p", 0.95)),
        top_k=int(generation.get("top_k", 20)),
        seed=int(generation.get("seed", 0)),
        enable_thinking=bool(generation.get("enable_thinking", True)),
    )

    # Apply the same format checks to calibration labels and live model replies.
    from .checks import validate_checks

    judges = []
    for prompt in root["judges"]:
        questions = tuple(prompt["question_ids"])
        examples = []
        example_path = _resolve(config_dir, prompt["examples_file"])
        for item in yaml.safe_load(example_path.read_text())["examples"]:
            image = _resolve(config_dir, item["image"])
            if not image.is_file():
                raise ValueError(f"Calibration image not found: {image}")
            checks = validate_checks({"checks": item["checks"]}, questions)
            examples.append(ExampleConfig(image=image, checks=checks))
        if len(examples) < 6 or sum(all(c["passes"] for c in e.checks.values()) for e in examples) != 3:
            raise ValueError("Each specialist must have three accept and at least three reject examples")
        judges.append(
            PromptConfig(
                judge_id=prompt["id"],
                question_ids=questions,
                system_prompt=_resolve(config_dir, prompt["system_prompt_file"]).read_text().strip(),
                candidate_instruction=prompt["candidate_instruction"],
                examples=examples,
            )
        )
    assigned = [q for judge in judges for q in judge.question_ids]
    if (
        len(judges) != 3
        or len({j.judge_id for j in judges}) != 3
        or len(assigned) != 11
        or set(assigned) != {f"Q{i}" for i in range(1, 12)}
    ):
        raise ValueError("Three distinct judges must own Q1–Q11 exactly once")

    segface_config = SegfaceConfig(
        weights=_resolve(
            config_dir,
            segface.get("weights", "../models/SegFace/convnext_celeba_512/model_299.pt"),
        ),
        device=segface.get("device") or None,
        hair_below_tol=float(segface.get("hair_below_tol", 0.05)),
        hair_above_tol=float(segface.get("hair_above_tol", 0.01)),
        label_tol=float(segface.get("label_tol", 0.0001)),
    )
    if not segface_config.weights.is_file():
        raise ValueError(f"SegFace weights not found: {segface_config.weights}")

    batch_config = BatchConfig(
        concurrency=int(batch.get("concurrency", 16)),
        log_every=int(batch.get("log_every", 10)),
        save_model_reasoning=bool(batch.get("save_model_reasoning", False)),
    )
    if batch_config.concurrency < 1 or batch_config.log_every < 1:
        raise ValueError("batch.concurrency and batch.log_every must be positive")

    return JudgeConfig(
        server=server_config,
        generation=generation_config,
        judges=judges,
        segface=segface_config,
        batch=batch_config,
    )
