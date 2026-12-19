"""SegFace half of the combined judge."""

import asyncio
import sys
import time
from pathlib import Path
import face_alignment
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_segface_external = str(PROJECT_ROOT / "external" / "SegFace")
if _segface_external not in sys.path:
    sys.path.insert(0, _segface_external)

from network import get_model
from .config import SegfaceConfig

# Channel ids of the checked classes.
HAIR, MOUTH, EYE_G, HAT = 14, 11, 15, 16

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Face region outline, connected in this order:
# jaw 5..13, cheek segment to brow 27, brow outline 27..23, bridge 23->22,
# brow outline 22..18, cheek segment back to jaw 5.
JAW_ROWS = list(range(4, 13))
BROW_ROWS = list(range(26, 16, -1))
REGION_ROWS = JAW_ROWS + BROW_ROWS

# Hair below the line through jaw points 2 and 16.
LINE_POINTS = (1, 15)

DEFAULT_WEIGHTS = PROJECT_ROOT / "models" / "SegFace" / "convnext_celeba_512" / "model_299.pt"


class FaceIssueScanner:
    def __init__(
        self,
        device=None,
        weights=DEFAULT_WEIGHTS,
        *,
        hair_below_tol: float,
        hair_above_tol: float,
        label_tol: float,
    ):
        state = torch.load(weights, map_location="cpu", weights_only=True)["state_dict_backbone"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.resolution = 512  # Fixed inference size for the 512px checkpoint.
        self.hair_below_tol = hair_below_tol
        self.hair_above_tol = hair_above_tol
        self.label_tol = label_tol
        self.segface = get_model("segface_celeb", self.resolution, "convnext_base")
        self.segface.load_state_dict(state, strict=True)
        self.segface.to(self.device).eval()
        self.detector = face_alignment.FaceAlignment(
            face_alignment.LandmarksType.TWO_D, face_detector="sfd", device=str(self.device)
        )

    def scan(self, image_path):
        """Detect the face issues for one image, returns a dict record."""
        image = read_image(image_path)
        label = self.parse_label(image)
        n_pixels = image.width * image.height
        return {
            "image": str(image_path),
            "hair": self.hair_issues(image, label),
            "inner_mouth": covers(label == MOUTH, n_pixels, self.label_tol),
            "glasses": covers(label == EYE_G, n_pixels, self.label_tol),
            "hat": covers(label == HAT, n_pixels, self.label_tol),
        }

    def hair_issues(self, image, label):
        landmarks = self.get_landmarks(image)
        if landmarks is None:
            return "no_face"

        region = rasterize_region(landmarks[REGION_ROWS], image.size)
        ys, xs = np.nonzero((label == HAIR) & region)
        below = below_line(xs, ys, landmarks[LINE_POINTS[0]], landmarks[LINE_POINTS[1]])

        region_area = max(region.sum(), 1)
        hair_below = below.sum() / region_area
        hair_above = (~below).sum() / region_area

        hair = "none"
        if hair_above >= self.hair_above_tol:
            hair = "above"
        if hair_below >= self.hair_below_tol:
            hair = "both" if hair == "above" else "below"
        return {"side": hair, "above": float(hair_above), "below": float(hair_below)}

    def get_landmarks(self, image):
        sets, _, boxes = self.detector.get_landmarks_from_image(np.asarray(image), return_bboxes=True)
        if not sets:
            return None
        if len(sets) > 1:  # several faces, keep the dominant one (not needed if images are already aligned)
            sets = [sets[int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))]]
        return np.asarray(sets[0], dtype=np.float64)

    def parse_label(self, image):
        resized = TF.resize(image, [self.resolution] * 2, interpolation=InterpolationMode.BICUBIC)
        tensor = TF.normalize(TF.to_tensor(resized), IMAGENET_MEAN, IMAGENET_STD)
        with torch.inference_mode():
            logits = self.segface(tensor.unsqueeze(0).to(self.device), None, None)
        label = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        return np.asarray(Image.fromarray(label).resize(image.size, Image.NEAREST), dtype=np.uint8)


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def rasterize_region(polygon, size):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon([tuple(np.round(p).astype(int).tolist()) for p in polygon], fill=1)
    return np.asarray(mask, dtype=bool)


def below_line(xs, ys, line_a, line_b):
    # unit normal flipped downwards in image coords, so positive = below the line
    d = line_b - line_a
    normal = np.array([d[1], -d[0]], dtype=np.float64)
    if normal[1] < 0:
        normal = -normal
    norm = np.linalg.norm(normal)
    if norm == 0:
        return np.zeros(len(xs), dtype=bool)
    normal /= norm
    return normal[0] * (xs - line_a[0]) + normal[1] * (ys - line_a[1]) > 0


def covers(mask, n_pixels, tol: float):
    return bool(mask.sum() / n_pixels >= tol)


# Repair sentences appended to the final edit prompt:
HAIR_BOTH_SENTENCE = "Push the hair back so the face is fully visible."
HAIR_ABOVE_SENTENCE = "Push the hair back so the face is fully visible."
HAIR_BELOW_SENTENCE = "Push the hair back so the face is fully visible."
INNER_MOUTH_SENTENCE = "Close the lips fully."
GLASSES_SENTENCE = "Remove the glasses."
HAT_SENTENCE = "Remove the hat."

ISSUE_LABELS = {
    "no_face": "no face detected",
    "hair_above": "hair over the eyes or forehead",
    "hair_below": "hair over the mouth or chin",
    "inner_mouth": "inner mouth visible",
    "glasses": "glasses present",
    "hat": "headwear present",
}


def normalize_scan(raw: dict) -> dict:
    """Turn a FaceIssueScanner.scan record into the flat scan dict used here."""
    hair = raw.get("hair")
    if isinstance(hair, str):  # "no_face"
        return {
            "hair_side": hair,
            "hair_above": None,
            "hair_below": None,
            "inner_mouth": bool(raw.get("inner_mouth")),
            "glasses": bool(raw.get("glasses")),
            "hat": bool(raw.get("hat")),
        }
    return {
        "hair_side": hair.get("side", "none"),
        "hair_above": float(hair.get("above", 0.0)),
        "hair_below": float(hair.get("below", 0.0)),
        "inner_mouth": bool(raw.get("inner_mouth")),
        "glasses": bool(raw.get("glasses")),
        "hat": bool(raw.get("hat")),
    }


def segface_issues(scan: dict) -> list[str]:
    issues: list[str] = []
    side = scan["hair_side"]
    if side == "no_face":
        issues.append("no_face")
    if side in ("above", "both"):
        issues.append("hair_above")
    if side in ("below", "both"):
        issues.append("hair_below")
    if scan["inner_mouth"]:
        issues.append("inner_mouth")
    if scan["glasses"]:
        issues.append("glasses")
    if scan["hat"]:
        issues.append("hat")
    return issues


def segface_sentences(issues: list[str]) -> list[str]:
    sentences: list[str] = []
    if "hair_above" in issues and "hair_below" in issues:
        sentences.append(HAIR_BOTH_SENTENCE)
    elif "hair_above" in issues:
        sentences.append(HAIR_ABOVE_SENTENCE)
    elif "hair_below" in issues:
        sentences.append(HAIR_BELOW_SENTENCE)
    if "inner_mouth" in issues:
        sentences.append(INNER_MOUTH_SENTENCE)
    if "glasses" in issues:
        sentences.append(GLASSES_SENTENCE)
    if "hat" in issues:
        sentences.append(HAT_SENTENCE)
    return sentences


def segface_reason(issues: list[str]) -> str:
    return "SegFace: " + "; ".join(ISSUE_LABELS[issue] for issue in issues) + "."


class SegfaceRunner:
    """Scans images serially off the event loop."""

    def __init__(self, config: SegfaceConfig) -> None:
        self.config = config
        self._scan_lock = asyncio.Lock()
        self._scanner = None

    def ensure_scanner(self) -> None:
        """Load the SegFace model once; call before the batch starts."""
        if self._scanner is None:
            self._scanner = FaceIssueScanner(
                device=self.config.device,
                weights=self.config.weights,
                hair_below_tol=self.config.hair_below_tol,
                hair_above_tol=self.config.hair_above_tol,
                label_tol=self.config.label_tol,
            )

    async def ensure_scanner_async(self) -> None:
        await asyncio.to_thread(self.ensure_scanner)

    def _scan_sync(self, path: Path) -> dict:
        return normalize_scan(self._scanner.scan(str(path)))

    async def scan(self, path: Path) -> dict:
        # SegFace stores intermediate features on the shared model instance,
        # so overlapping forward passes corrupt each other's state. Keep the
        # scan off the event loop, but serialize all access to the scanner.
        async with self._scan_lock:
            started = time.perf_counter()
            scan = await asyncio.to_thread(self._scan_sync, path)
        scan["latency_seconds"] = round(time.perf_counter() - started, 6)
        return scan
