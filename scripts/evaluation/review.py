"""Human inspection for Stage 3 target curation.

Shows each input next to its initial Stage 2 restoration and, if available, its edited
candidate, and saves accept / accept-edit / reject decisions as JSONL.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gradio as gr
from PIL import Image, ImageOps

DECISIONS = {"accept", "reject", "accept_vlm"}
OUTPUT_DECISIONS = {"rejected by ID sim", "rejected", "accepted", "accepted by VLM"}
DECISION_NAMES = {
    "accept": "accepted",
    "reject": "rejected",
    "accept_vlm": "accepted by VLM",
}


@dataclass(frozen=True)
class ReviewItem:
    image_id: str
    original_path: Path
    restored_path: Path
    base_similarity: float | None
    edited_path: Path | None = None
    edited_similarity: float | None = None
    edit_prompt: str | None = None

    @property
    def has_edit(self) -> bool:
        return self.edited_path is not None


def _optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review restoration reports in a browser.")
    parser.add_argument("--jsonl", required=True, type=Path, help="Base restoration report")
    parser.add_argument("--vlm-jsonl", "--vlm_jsonl", dest="vlm_jsonl", type=Path)
    parser.add_argument("--output", type=Path, help="Decision JSONL")
    parser.add_argument("--no-resume", "--no_resume", dest="no_resume", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument("--no-browser", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if not args.jsonl.is_file():
        raise SystemExit(f"Base report does not exist: {args.jsonl}")
    if args.vlm_jsonl is not None and not args.vlm_jsonl.is_file():
        raise SystemExit(f"VLM report does not exist: {args.vlm_jsonl}")
    return args


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def decided_input_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return {
        str(_path(record["input_path"]))
        for record in load_records(path)
        if record.get("decision") in OUTPUT_DECISIONS and record.get("input_path")
    }


def _valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (OSError, SyntaxError):
        return False


def _decision_row(
    decision: str,
    input_path: Path,
    output_path: Path | None,
    similarity: float | None,
) -> dict[str, Any]:
    return {
        "decision": decision,
        "input_path": str(input_path),
        "output_path": str(output_path) if output_path is not None else None,
        "similarity": similarity,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def prepare(args: argparse.Namespace) -> tuple[argparse.Namespace, list[ReviewItem], list[dict[str, Any]]]:
    args.jsonl = args.jsonl.expanduser().resolve()
    args.vlm_jsonl = args.vlm_jsonl.expanduser().resolve() if args.vlm_jsonl else None
    args.output = (
        args.output.expanduser().resolve() if args.output else args.jsonl.with_name(args.jsonl.stem + ".review.jsonl")
    )

    if args.output in (args.jsonl, args.vlm_jsonl):
        raise ValueError("The decision output cannot overwrite an input report")

    base_records = load_records(args.jsonl)
    vlm_records = load_records(args.vlm_jsonl) if args.vlm_jsonl else []
    decided = set() if args.no_resume else decided_input_ids(args.output)

    vlm_lookup = {str(_path(record["input_path"])): record for record in vlm_records if record.get("input_path")}
    output_paths = [_path(record["output_path"]) for record in base_records if record.get("output_path")]
    output_root = Path(os.path.commonpath([str(path) for path in output_paths])) if output_paths else None

    items: list[ReviewItem] = []
    automatic: list[dict[str, Any]] = []
    skipped = 0

    for record in base_records:
        if not record.get("input_path"):
            continue
        original = _path(record["input_path"])
        if str(original) in decided:
            continue

        similarity = _optional_float(record.get("best_similarity"))
        if record.get("status") == "rejected":
            automatic.append(_decision_row("rejected by ID sim", original, None, similarity))
            continue

        if not record.get("output_path"):
            skipped += 1
            continue
        restored = _path(record["output_path"])
        if not _valid_image(original) or not _valid_image(restored):
            skipped += 1
            continue

        vlm_record = vlm_lookup.get(str(restored))
        edited: Path | None = None
        if vlm_record and vlm_record.get("output_path"):
            candidate = _path(vlm_record["output_path"])
            if candidate != restored and _valid_image(candidate):
                edited = candidate

        raw_id = record.get("image_id")
        if raw_id:
            image_id = str(raw_id)
        elif output_root:
            try:
                image_id = restored.relative_to(output_root).as_posix()
            except ValueError:
                image_id = str(restored)
        else:
            image_id = str(restored)

        prompt = None
        if edited and vlm_record and isinstance(vlm_record.get("prompt"), str):
            prompt = vlm_record["prompt"].strip() or None

        items.append(
            ReviewItem(
                image_id=image_id,
                original_path=original,
                restored_path=restored,
                base_similarity=similarity,
                edited_path=edited,
                edited_similarity=_optional_float(vlm_record.get("best_similarity")) if edited else None,
                edit_prompt=prompt,
            )
        )

    if not items and not automatic:
        raise ValueError("No images remain to review")

    mode = "VLM" if args.vlm_jsonl else "standard"
    print(f"Loaded {len(base_records)} base records ({mode} mode).")
    if args.vlm_jsonl:
        print(f"Found {sum(item.has_edit for item in items)} usable VLM edits.")
    if skipped:
        print(f"Skipped {skipped} rows with missing or unreadable images.")
    if automatic:
        print(f"Recording {len(automatic)} ID-sim rejections without showing them.")
    print(f"Reviewing {len(items)} images; writing decisions to {args.output}")
    return args, items, automatic


class ReviewState:
    def __init__(self, args: argparse.Namespace, items: list[ReviewItem]) -> None:
        self.args = args
        self.items = items
        self.output_path = args.output
        self.index = 0
        self.item_version = 1
        self.accepted = 0
        self.rejected = 0
        self.vlm_accepted = 0
        self.id_sim_rejected = 0
        self.history: list[tuple[int, str, int]] = []
        self.status = "Ready."

    @property
    def current(self) -> ReviewItem | None:
        return self.items[self.index] if self.index < len(self.items) else None

    def snapshot(self) -> dict[str, Any]:
        item = self.current
        return {
            "vlm_mode": self.args.vlm_jsonl is not None,
            "has_current": item is not None,
            "has_edit": item.has_edit if item else False,
            "identity": item.image_id if item else "Review complete",
            "counter": f"{min(self.index + 1, len(self.items))} / {len(self.items)}",
            "accepted": self.accepted,
            "rejected": self.rejected,
            "vlm_accepted": self.vlm_accepted,
            "id_sim_rejected": self.id_sim_rejected,
            "can_go_back": bool(self.history),
            "base_similarity": item.base_similarity if item else None,
            "edited_similarity": item.edited_similarity if item else None,
            "edit_prompt": item.edit_prompt if item else None,
            "item_version": self.item_version,
            "status": self.status,
        }

    def _append_row(self, row: dict[str, Any]) -> int:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("a+b") as handle:
            handle.seek(0, os.SEEK_END)
            offset = handle.tell()
            if offset:
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) not in {b"\n", b"\r"}:
                    handle.write(b"\n")
            handle.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        return offset

    def record_automatic_decisions(self, decisions: list[dict[str, Any]]) -> None:
        for row in decisions:
            self._append_row(row)
            self.id_sim_rejected += 1

    def _check_version(self, expected_version: int | None) -> None:
        if expected_version is not None and expected_version != self.item_version:
            raise ValueError("The displayed image changed; choose again")

    def decide(self, decision: str, expected_version: int | None = None) -> None:
        self._check_version(expected_version)
        item = self.current
        if item is None:
            return
        if decision not in DECISIONS:
            raise ValueError(f"Unknown decision: {decision}")
        if decision == "accept_vlm" and not item.has_edit:
            raise ValueError("This image has no VLM edit")

        if decision == "accept_vlm":
            row = _decision_row(
                "accepted by VLM",
                item.original_path,
                item.edited_path,
                item.edited_similarity,
            )
        else:
            row = _decision_row(
                DECISION_NAMES[decision],
                item.original_path,
                item.restored_path if decision == "accept" else None,
                item.base_similarity,
            )

        offset = self._append_row(row)
        self.history.append((self.index, decision, offset))
        if decision == "accept":
            self.accepted += 1
        elif decision == "reject":
            self.rejected += 1
        else:
            self.vlm_accepted += 1
        self.index += 1
        self.item_version += 1
        self.status = "Review complete." if self.current is None else "Ready."

    def go_back(self, expected_version: int | None = None) -> None:
        self._check_version(expected_version)
        if not self.history:
            raise ValueError("There is no decision from this session to undo")

        item_index, decision, offset = self.history.pop()
        with self.output_path.open("r+b") as handle:
            handle.truncate(offset)
        self.index = item_index
        if decision == "accept":
            self.accepted -= 1
        elif decision == "reject":
            self.rejected -= 1
        else:
            self.vlm_accepted -= 1
        self.item_version += 1
        self.status = "Previous decision removed. Review this image again."

    @staticmethod
    def _open_image(path: Path) -> Image.Image:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB").copy()

    def view(self) -> tuple[dict[str, Any], Image.Image | None, Image.Image | None, Image.Image | None]:
        snapshot = self.snapshot()
        item = self.current
        if item is None:
            return snapshot, None, None, None
        return (
            snapshot,
            self._open_image(item.original_path),
            self._open_image(item.restored_path),
            self._open_image(item.edited_path) if item.edited_path else None,
        )


UI_CSS = """
.id-score { color: #22c55e; font-size: 1.5rem; font-weight: 900; }
.review-image img { object-fit: contain; }
"""

KEYBOARD_JS = """
(() => {
if (window.__face2docReviewKeyHandler) {
    window.removeEventListener("keydown", window.__face2docReviewKeyHandler, true);
}
if (window.__face2docReviewMouseHandler) {
    for (const type of ["mousedown", "mouseup", "click", "auxclick", "contextmenu"]) {
        window.removeEventListener(type, window.__face2docReviewMouseHandler, true);
    }
}
window.__face2docReviewMouseMode ??= false;
const showInputMode = () => {
    const label = document.getElementById("face2doc-review-input-mode");
    if (label) {
        label.textContent = window.__face2docReviewMouseMode
            ? "Mouse mode: left click accept · right click VLM edit · forward reject · back undo · T keyboard mode"
            : "Keyboard mode: A accept · R reject · V VLM edit · B undo · T mouse mode";
    }
};
window.__face2docReviewKeyHandler = (event) => {
    const shortcuts = { a: "accept", r: "reject", v: "accept_vlm", b: "back" };
    if (event.repeat || event.ctrlKey || event.metaKey) return;
    const key = event.key.toLowerCase();
    const code = event.code?.toLowerCase();
    if (window.__face2docReviewMouseMode) {
        const back = key === "browserback" || code === "browserback" ||
            (event.altKey && key === "arrowleft");
        const forward = key === "browserforward" || code === "browserforward" ||
            (event.altKey && key === "arrowright");
        if (back || forward) {
            event.preventDefault();
            event.stopImmediatePropagation();
            trigger("click", {action: back ? "back" : "reject"});
            return;
        }
    }
    if (event.altKey) return;
    const target = event.composedPath()[0];
    if (target instanceof HTMLElement &&
        (target.isContentEditable || target.closest("input, textarea, select, [contenteditable='true']"))) return;
    if (key === "t") {
        event.preventDefault();
        window.__face2docReviewMouseMode = !window.__face2docReviewMouseMode;
        showInputMode();
        return;
    }
    if (window.__face2docReviewMouseMode) return;
    const action = shortcuts[key];
    if (!action) return;
    event.preventDefault();
    trigger("click", {action});
};
window.addEventListener("keydown", window.__face2docReviewKeyHandler, true);
window.__face2docReviewMouseHandler = (event) => {
    if (!window.__face2docReviewMouseMode) return;
    const actions = { 0: "accept", 2: "accept_vlm", 3: "back", 4: "reject" };
    const action = actions[event.button];
    if (!action) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (event.type === "mousedown") trigger("click", {action});
};
for (const type of ["mousedown", "mouseup", "click", "auxclick", "contextmenu"]) {
    window.addEventListener(type, window.__face2docReviewMouseHandler, true);
}
showInputMode();
})();
"""


def _score_text(value: float | None) -> str:
    return "ID sim —" if value is None else f"ID sim {value:.4f}"


def _view_values(state: ReviewState) -> tuple[Any, ...]:
    snapshot, original, restored, edited = state.view()
    mode = "VLM comparison" if snapshot["vlm_mode"] else "Standard review"
    heading = f"### {snapshot['identity']}  ·  {snapshot['counter']}  ·  {mode}"
    status = f"{snapshot['status']}  Accepted: {snapshot['accepted']} · Rejected: {snapshot['rejected']}"
    if snapshot["vlm_mode"]:
        status += f" · VLM edits: {snapshot['vlm_accepted']}"
    if snapshot["id_sim_rejected"]:
        status += f" · ID-sim rejected: {snapshot['id_sim_rejected']}"

    return (
        heading,
        original,
        restored,
        _score_text(snapshot["base_similarity"]),
        edited,
        _score_text(snapshot["edited_similarity"] if snapshot["has_edit"] else None),
        gr.update(value=snapshot["edit_prompt"] or "Prompt unavailable.", visible=snapshot["has_edit"]),
        status,
        gr.update(interactive=snapshot["can_go_back"]),
        gr.update(interactive=snapshot["has_current"]),
        gr.update(interactive=snapshot["has_current"] and snapshot["has_edit"]),
        gr.update(interactive=snapshot["has_current"]),
        snapshot["item_version"],
    )


def build_app(state: ReviewState) -> gr.Blocks:
    vlm_mode = state.args.vlm_jsonl is not None
    with gr.Blocks(title="Restoration Review", fill_width=True) as app:
        gr.Markdown("# Restoration Review")
        heading = gr.Markdown()
        with gr.Row(equal_height=True):
            with gr.Column():
                original = gr.Image(
                    label="Original input", interactive=False, height="65vh", elem_classes="review-image", format="png"
                )
            with gr.Column():
                restored = gr.Image(
                    label="Base restored image" if vlm_mode else "Restored image",
                    interactive=False,
                    height="65vh",
                    elem_classes="review-image",
                    format="png",
                )
                restored_score = gr.Markdown(elem_classes="id-score")
            if vlm_mode:
                with gr.Column():
                    edited = gr.Image(
                        label="VLM-edited image",
                        interactive=False,
                        height="65vh",
                        elem_classes="review-image",
                        format="png",
                    )
                    edited_score = gr.Markdown(elem_classes="id-score")
            else:
                edited = gr.Image(visible=False, format="png")
                edited_score = gr.Markdown(visible=False)

        edit_prompt = gr.Textbox(label="VLM edit prompt", interactive=False, visible=False, lines=3)
        with gr.Row():
            back = gr.Button("← Back (B)", interactive=False)
            reject = gr.Button("Reject (R)", variant="stop", interactive=False)
            accept_vlm = gr.Button("Accept VLM Edit (V)", visible=vlm_mode, interactive=False)
            accept = gr.Button("Accept (A)", variant="primary", interactive=False)
        gr.Markdown(
            "Keyboard mode: A accept · R reject · V VLM edit · B undo · T mouse mode",
            elem_id="face2doc-review-input-mode",
        )
        status = gr.Markdown()
        item_version = gr.State(1)
        keyboard = gr.HTML(
            html_template='<span aria-hidden="true"></span>',
            js_on_load=KEYBOARD_JS,
            visible="hidden",
        )

        outputs = [
            heading,
            original,
            restored,
            restored_score,
            edited,
            edited_score,
            edit_prompt,
            status,
            back,
            reject,
            accept_vlm,
            accept,
            item_version,
        ]

        def refresh() -> tuple[Any, ...]:
            return _view_values(state)

        def choose(decision: str, version: int) -> tuple[Any, ...]:
            try:
                state.decide(decision, version)
            except (OSError, ValueError) as error:
                raise gr.Error(str(error)) from error
            return refresh()

        def undo(version: int) -> tuple[Any, ...]:
            try:
                state.go_back(version)
            except (OSError, ValueError) as error:
                raise gr.Error(str(error)) from error
            return refresh()

        def shortcut(version: int, event: gr.EventData) -> tuple[Any, ...]:
            action = event.action
            if action == "back":
                return undo(version) if state.history else refresh()
            if action == "accept_vlm" and not (state.current and state.current.has_edit):
                return refresh()
            return choose(action, version)

        event_options = {"outputs": outputs, "concurrency_id": "review", "concurrency_limit": 1}
        app.load(refresh, outputs=outputs, queue=False)
        back.click(undo, inputs=item_version, **event_options)
        reject.click(lambda version: choose("reject", version), inputs=item_version, **event_options)
        accept_vlm.click(lambda version: choose("accept_vlm", version), inputs=item_version, **event_options)
        accept.click(lambda version: choose("accept", version), inputs=item_version, **event_options)
        keyboard.click(shortcut, inputs=item_version, **event_options)
    return app


def main() -> None:
    args, items, automatic = prepare(parse_args())
    state = ReviewState(args, items)
    state.record_automatic_decisions(automatic)
    if not items:
        print("No images require interactive review.")
        return

    build_app(state).launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=not args.no_browser,
        show_error=True,
        css=UI_CSS,
        footer_links=[],
    )


if __name__ == "__main__":
    main()
