"""Explicit check validation and result merging."""

EDIT_PROMPT_PREFIX = "s7ll2f4h, "
QUESTION_NAMES = {
    "Q1": "Gaze",
    "Q2": "Eyes",
    "Q3": "Expression",
    "Q4": "Foreign occlusion",
    "Q5": "Makeup",
    "Q6": "Skin color and illumination",
    "Q7": "Overall color",
    "Q8": "Facial shine",
    "Q9": "Anatomy and artifacts",
    "Q10": "Background",
    "Q11": "Other clear defects",
}


def judgment_schema(question_ids):
    """JSON fields expected from one specialist."""
    check = {
        "type": "object",
        "properties": {
            "passes": {"type": "boolean"},
            "evidence": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "edit_prompt": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": ["passes", "evidence", "edit_prompt"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "checks": {
                "type": "object",
                "properties": {q: check for q in question_ids},
                "required": list(question_ids),
                "additionalProperties": False,
            }
        },
        "required": ["checks"],
        "additionalProperties": False,
    }


def validate_checks(answer, question_ids):
    """Reject malformed checks and trim failed-check text."""
    if not isinstance(answer, dict) or set(answer) != {"checks"}:
        raise ValueError("Answer must contain exactly the checks object")
    checks = answer["checks"]
    if not isinstance(checks, dict) or set(checks) != set(question_ids):
        raise ValueError(f"Answer must cover exactly {list(question_ids)}")
    cleaned = {}
    for q in question_ids:
        c = checks[q]
        if not isinstance(c, dict) or set(c) != {"passes", "evidence", "edit_prompt"} or type(c["passes"]) is not bool:
            raise ValueError(f"{q}: invalid check fields")
        if c["passes"]:
            if c["evidence"] is not None or c["edit_prompt"] is not None:
                raise ValueError(f"{q}: passing checks must have null evidence and edit_prompt")
            cleaned[q] = dict(c)
        else:
            if any(not isinstance(c[k], str) or not c[k].strip() for k in ("evidence", "edit_prompt")):
                raise ValueError(f"{q}: failed checks require evidence and a repair command")
            cleaned[q] = {**c, "evidence": c["evidence"].strip(), "edit_prompt": c["edit_prompt"].strip()}
    return cleaned


def summarize_checks(checks):
    """Turn checks into a decision, reason, and combined repair prompt."""
    failed = [(q, c) for q, c in sorted(checks.items(), key=lambda item: int(item[0][1:])) if not c["passes"]]
    return {
        "decision": "REJECT" if failed else "ACCEPT",
        "reason": (
            "; ".join(f"{q}: {c['evidence']}" for q, c in failed) if failed else "All assigned requirements pass."
        ),
        "edit_prompt": " ".join(c["edit_prompt"] for _, c in failed) or None,
    }


def merge_judges(judges, latency_seconds):
    """Merge specialists, retaining completed checks if one failed."""
    checks = {}
    for judge in judges.values():
        if judge["status"] == "ok":
            if set(checks) & set(judge["checks"]):
                raise ValueError("Specialist question ownership overlaps")
            checks.update(judge["checks"])
    errors = [
        f"{name} failed after {r['attempts']} attempts: {r['error']}"
        for name, r in judges.items()
        if r["status"] != "ok"
    ]
    usage = {
        key: sum(r.get("usage", {}).get(key) or 0 for r in judges.values())
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    summary = summarize_checks(checks)
    return {
        **summary,
        **(
            {"decision": None, "reason": f"Completed specialists: {summary['reason']} Assessment incomplete."}
            if errors
            else {}
        ),
        "status": "error" if errors else "ok",
        "checks": checks,
        "vlm_judges": judges,
        "latency_seconds": round(latency_seconds, 6),
        "attempts": max(r["attempts"] for r in judges.values()),
        "usage": usage,
        "finish_reason": None,
        "request_id": None,
        **({"error": "; ".join(errors)} if errors else {}),
    }
