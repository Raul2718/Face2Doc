"""Generate FireRed-edited face-image corruptions with identity filtering."""

from __future__ import annotations

import argparse
import csv
import math
import random
import secrets
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.nn.functional as torch_f
from diffusers import QwenImageEditPlusPipeline
import cache_dit
from cache_dit import DBCacheConfig, TaylorSeerCalibratorConfig
from PIL import Image, ImageOps
import torchvision.transforms as transforms
from models.face_recognition.adaface.model import AdaFace
from utils.crop_faces import FaceCropper

IMAGE_EXTENSIONS = {".png"}
CORRUPTIONS = ("eyewear", "hats", "locations", "occlusions", "lighting")
MODEL_ID = "FireRedTeam/FireRed-Image-Edit-1.1"

DEFAULT_THRESHOLDS = {
    "eyewear": 0.75,
    "hats": 0.75,
    "occlusions": 0.60,
    "lighting": 0.65,
    "locations": 0.60,
}

NEGATIVE_PROMPT = (
    "different person, changed identity, extra person, duplicate face, distorted face, deformed eyes, "
    "closed eyes, changed camera angle, changed crop, zoomed out, reframed scene, changed background, "
    "bad anatomy, bad quality, low resolution, entire image blurry or out of focus, text, watermark, logo"
)

LOCATION_NEGATIVE_PROMPT = (
    "different person, changed identity, extra person, duplicate face, distorted face, deformed eyes, "
    "closed eyes, changed camera angle, changed crop, zoomed out, zoomed in, reframed scene, wide shot, "
    "medium shot, long shot, environmental portrait, person far from camera, small face, upper body, "
    "full body, torso, waist, legs, more body visible, bad anatomy, bad quality, low resolution, entire "
    "image blurry or out of focus, text, watermark, logo"
)

LOCATION_MIN_FACE_SIZE_RATIO = 0.67
LOCATION_MAX_FACE_SIZE_RATIO = 1.2
LOCATION_MAX_CENTER_SHIFT = 0.1
LOCATION_MAX_SECONDARY_FACE_RATIO = 0.2

OCCLUSION_VARIATIONS = {
    "scarf": [
        (
            "scarf_chin",
            "wearing a realistic scarf wrapped around the neck and pulled up over the chin only; "
            "the mouth and nose remain visible",
        ),
        (
            "scarf_mouth",
            "wearing a realistic scarf wrapped around the neck and pulled up over the chin and mouth; "
            "the nose and both eyes remain visible",
        ),
        (
            "scarf_nose",
            "wearing a realistic scarf wrapped around the neck and pulled up over the lower face, including "
            "the mouth and lower part of the nose; both eyes, eyebrows, and forehead remain visible",
        ),
    ],
    "mask": [
        (
            "face_mask",
            "wearing one realistic, well-fitting surgical or plain cloth face mask covering the nose, mouth, "
            "and chin; both eyes, eyebrows, and forehead remain visible",
        ),
    ],
    "hand": [
        (
            "hand_cheek",
            "with their own hand resting naturally against one cheek, covering only part of that cheek and jaw; "
            "both eyes, nose, and mouth remain visible",
        ),
        (
            "hand_lower_face",
            "with their own hand lightly covering part of one cheek and a small part of the lower face; "
            "both eyes and most of the nose remain visible",
        ),
    ],
    "plant": [
        (
            "plant_foreground",
            "a few realistic leafy plant leaves very close to the camera and softly out of focus, naturally "
            "crossing a small part of the face",
        ),
        (
            "plant_held",
            "a small leafy plant held close to one side of the face, with only a few leaves and, if needed, part "
            "of the hand entering the existing crop; the plant naturally covers a small part of the face",
        ),
    ],
    "object": [
        (
            "object_book",
            "the corner of a small book held close to the face and entering from the edge of the existing crop, "
            "naturally covering a small part of the face",
        ),
        (
            "object_phone",
            "the edge of a smartphone held close to the face and entering from the edge of the existing crop, "
            "naturally covering a small part of the face",
        ),
        (
            "object_cup",
            "the rim or edge of a small cup held close to the face and entering from the edge of the existing "
            "crop, naturally covering a small part of the face",
        ),
    ],
}


LIGHTING_VARIATIONS = [
    ("low_light", "dim indoor lighting, leaving the face noticeably underexposed"),
    ("deep_side_shadow", "deep shadow over one side of the face from side lighting"),
    ("narrow_side_light", "a narrow, hard side light that illuminates only part of the face"),
    ("hard_top_light", "harsh overhead lighting that casts shadows beneath the eyes, nose, and chin"),
    ("hard_underlight", "an unnatural hard light from below, casting upward facial shadows"),
    ("backlit", "backlighting, with a bright rim around the hair and a poorly illuminated face"),
    ("uneven_window_light", "uneven daylight from one side, leaving the other half of the face much darker"),
    ("harsh_sunlight", "harsh direct sunlight with high-contrast facial shadows"),
    ("dappled_light", "dappled sunlight creating irregular bright and dark patches across the face"),
    ("candlelight", "warm, low, flickering candle-like illumination from one side"),
    ("screen_light", "cool, uneven light from a nearby screen, with the rest of the face in shadow"),
    ("side_glare", "a bright glare from one side that washes out part of the face"),
    ("blown_highlights", "bright lighting with blown highlights on the forehead, nose, and cheeks"),
    ("spotlight", "a small, intense spotlight falling on only one area of the face, with surrounding areas darker"),
    ("light_ray", "a narrow beam of light crossing only part of the face, with the rest more dimly lit"),
    ("reflected_light", "patchy reflected light producing uneven bright areas across the face"),
    ("sodium_vapor", "orange-yellow sodium-vapor-style lighting with an unnatural warm colour cast"),
    ("cool_fluorescent", "harsh cool fluorescent lighting with an unnatural blue-green colour cast"),
    ("mixed_colour", "mixed warm and cool light from opposite sides of the face, creating conflicting colour casts"),
    ("red_blue", "coloured red and blue lighting from opposite sides of the face"),
    ("low_contrast_haze", "flat, weak, hazy lighting that leaves the face poorly and unevenly defined"),
]


SCENARIO_VARIATIONS = [
    (
        "cafe_coffee",
        "in a warm cafe interior",
        "a casual knit sweater",
        "head slightly turned with a relaxed half-smile",
        "soft warm window light",
    ),
    (
        "cafe_window",
        "inside a cafe beside a window",
        "a light casual jacket",
        "head gently tilted with a thoughtful expression",
        "soft daylight from one side",
    ),
    (
        "pedestrian_bridge",
        "with a pedestrian bridge softly visible behind them",
        "a lightweight outdoor jacket",
        "head turned slightly to one side with a confident expression",
        "clear midday daylight",
    ),
    (
        "city_sidewalk",
        "with a busy city sidewalk softly blurred behind them",
        "a modern streetwear jacket",
        "head angled slightly toward the camera with an alert expression",
        "natural urban daylight",
    ),
    (
        "park_bench",
        "in a leafy park",
        "a casual cardigan",
        "head gently tilted with a warm smile",
        "soft natural daylight",
    ),
    (
        "library",
        "inside a library with bookshelves softly visible behind them",
        "a smart sweater over a collared shirt",
        "head slightly lowered with a calm attentive expression",
        "soft neutral indoor light",
    ),
    (
        "bookstore",
        "inside a small bookstore",
        "a casual button-up shirt",
        "head turned slightly with a curious expression",
        "warm indoor lighting",
    ),
    (
        "museum",
        "inside a museum gallery with artwork softly visible behind them",
        "a refined dark jacket",
        "head slightly tilted with a composed expression",
        "soft gallery lighting",
    ),
    (
        "art_gallery",
        "inside a contemporary art gallery",
        "a minimalist high-neck top",
        "head turned slightly away with a contemplative expression",
        "clean diffused gallery light",
    ),
    (
        "train_platform",
        "with a train platform softly visible behind them",
        "a practical travel jacket",
        "head turned slightly as if noticing something nearby",
        "natural overcast daylight",
    ),
    (
        "train_window",
        "inside a train beside a window",
        "a comfortable travel sweater",
        "head gently turned toward the window with a reflective expression",
        "soft side daylight",
    ),
    (
        "bus_stop",
        "at a city bus stop with the street softly blurred behind them",
        "a weather-appropriate coat",
        "head upright with a neutral waiting expression",
        "natural city daylight",
    ),
    (
        "airport",
        "inside an airport terminal",
        "a neat travel jacket",
        "head slightly turned with a focused expression",
        "bright diffused terminal lighting",
    ),
    (
        "office_desk",
        "inside a modern office",
        "a professional shirt or blazer",
        "head slightly angled with a focused expression",
        "clean neutral office lighting",
    ),
    (
        "office_hallway",
        "inside a modern office hallway",
        "a professional blazer",
        "head turned slightly with a confident expression",
        "bright architectural lighting",
    ),
    (
        "university_campus",
        "with a university campus softly visible behind them",
        "a casual campus jacket",
        "head gently tilted with an engaged expression",
        "clear natural daylight",
    ),
    (
        "classroom",
        "inside a classroom",
        "a casual sweater over a shirt",
        "head slightly lowered with an attentive expression",
        "soft classroom lighting",
    ),
    (
        "campus_courtyard",
        "in a university courtyard",
        "a casual light jacket",
        "head turned slightly with a friendly smile",
        "soft outdoor daylight",
    ),
    (
        "kitchen",
        "inside a bright home kitchen",
        "a relaxed casual top",
        "head gently tilted with a natural smile",
        "warm domestic lighting",
    ),
    (
        "dining_table",
        "in a warm dining-room setting",
        "a smart casual shirt",
        "head slightly turned with a conversational expression",
        "warm evening light",
    ),
    (
        "balcony",
        "on a balcony with a street softly visible behind them",
        "a light outdoor sweater",
        "head turned slightly toward the view with a relaxed expression",
        "soft late-afternoon daylight",
    ),
    (
        "rooftop",
        "on a rooftop terrace with the skyline softly visible behind them",
        "a modern lightweight jacket",
        "head slightly raised with a confident expression",
        "bright midday daylight",
    ),
    (
        "garden",
        "in a leafy garden",
        "a light casual blouse or shirt",
        "head gently tilted with a soft smile",
        "diffused natural daylight",
    ),
    (
        "greenhouse",
        "inside a greenhouse surrounded by softly blurred plants",
        "a light linen shirt",
        "head turned slightly with a curious expression",
        "filtered green-tinted daylight",
    ),
    (
        "flower_market",
        "at a flower market with colourful flowers softly visible behind them",
        "a casual outdoor jacket",
        "head slightly tilted with a cheerful expression",
        "bright natural daylight",
    ),
    (
        "farmers_market",
        "at an outdoor farmers market",
        "a casual denim or canvas jacket",
        "head turned slightly with an interested expression",
        "warm morning daylight",
    ),
    (
        "grocery_store",
        "inside a grocery store aisle",
        "a simple casual jacket",
        "head angled slightly with a neutral focused expression",
        "bright supermarket lighting",
    ),
    (
        "street_market",
        "at a lively outdoor street market",
        "a practical casual jacket",
        "head turned slightly with an alert expression",
        "mixed natural market lighting",
    ),
    (
        "beach_boardwalk",
        "on a beach boardwalk with the coast softly visible behind them",
        "a light summer shirt",
        "head gently tilted with a relaxed smile",
        "bright coastal daylight",
    ),
    (
        "seaside_pier",
        "on a seaside pier with the water softly visible behind them",
        "a light windbreaker",
        "head turned slightly into the breeze with a calm expression",
        "cool coastal daylight",
    ),
    (
        "lakeside",
        "beside a lake with the water softly blurred behind them",
        "a casual outdoor sweater",
        "head gently tilted with a peaceful expression",
        "soft natural daylight",
    ),
    (
        "botanical_garden",
        "inside a botanical garden with foliage softly visible behind them",
        "a light neutral shirt",
        "head slightly turned with a relaxed expression",
        "soft filtered daylight",
    ),
    (
        "town_square",
        "in a town square with architecture softly visible behind them",
        "a smart casual coat",
        "head upright with a confident expression",
        "clear outdoor daylight",
    ),
    (
        "historic_street",
        "on a quiet historic street",
        "a classic wool coat",
        "head turned slightly with a thoughtful expression",
        "soft overcast daylight",
    ),
    (
        "parking_garage",
        "inside a covered parking garage",
        "a dark urban jacket",
        "head angled slightly with a serious expression",
        "cool directional lighting",
    ),
    (
        "hotel_lobby",
        "inside an elegant hotel lobby",
        "a polished blazer or formal top",
        "head gently tilted with a composed expression",
        "warm refined interior lighting",
    ),
    (
        "restaurant",
        "inside a softly lit restaurant",
        "a smart evening shirt or blouse",
        "head slightly turned with a conversational smile",
        "warm ambient lighting",
    ),
    (
        "bakery",
        "inside a bakery with the counter softly visible behind them",
        "a casual warm-toned sweater",
        "head gently tilted with a pleasant expression",
        "warm morning light",
    ),
    (
        "barber_shop",
        "inside a barber shop or salon",
        "a clean casual shirt",
        "head slightly turned with a relaxed expression",
        "bright flattering interior lighting",
    ),
    (
        "gym",
        "inside a modern gym",
        "a fitted athletic top",
        "head upright with an energetic focused expression",
        "bright directional gym lighting",
    ),
    (
        "sports_court",
        "beside an outdoor sports court",
        "an athletic jacket or sports top",
        "head slightly raised with a determined expression",
        "strong outdoor daylight",
    ),
    (
        "community_event",
        "at a small outdoor community event",
        "a friendly casual jacket",
        "head turned slightly with an open cheerful expression",
        "soft daytime event lighting",
    ),
    (
        "concert_foyer",
        "inside the foyer of a concert venue",
        "a stylish evening jacket",
        "head slightly tilted with an excited expression",
        "warm dramatic venue lighting",
    ),
    (
        "cinema_lobby",
        "inside a cinema lobby",
        "a casual evening jacket",
        "head turned slightly with an upbeat expression",
        "colourful ambient lobby lighting",
    ),
    (
        "rainy_street",
        "on a rainy city street with wet lights softly blurred behind them",
        "a raincoat with a raised collar",
        "head slightly lowered and turned with a calm expression",
        "cool diffused rainy-day lighting",
    ),
]


PROMPT_VARIATIONS = {
    "glasses": [
        "rectangular eyeglasses with clear lenses",
        "round eyeglasses with clear lenses",
        "prescription glasses",
        "transparent eyeglasses",
    ],
    "sunglasses": [
        "rectangular sunglasses",
        "round sunglasses",
    ],
    "hats": [
        "a beanie",
        "a baseball cap",
        "a bucket hat",
        "a wool cap",
        "a flat cap",
        "a hoodie with the hood pulled up over the head",
    ],
}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def parse_threshold_overrides(overrides: list[list[str]]) -> dict[str, float]:
    thresholds = {}
    for name, raw_threshold in overrides:
        name = name.strip()
        if name not in CORRUPTIONS:
            raise SystemExit(f"Unknown corruption in threshold override: {name}")

        try:
            threshold = float(raw_threshold)
        except ValueError as exc:
            raise SystemExit(f"Invalid threshold value for {name}: {raw_threshold}") from exc
        if threshold <= 0.0:
            raise SystemExit(f"Threshold for {name} must be > 0")

        thresholds[name] = threshold
    return thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate AI image corruptions with identity-similarity filtering.")
    parser.add_argument("--input_dir", type=Path, help="Folder containing source PNG images.")
    parser.add_argument("--output_dir", type=Path, help="Folder where PNG corruption subfolders are written.")
    parser.add_argument("--corruption", choices=CORRUPTIONS, required=True, help="AI corruption to generate.")
    parser.add_argument("--recursive", action="store_true", help="Read input images recursively.")
    parser.add_argument("--device", default="cuda:0", help="Torch device. Default: cuda:0.")
    parser.add_argument("--num-inference-steps", type=positive_int, default=40, help="Diffusion steps. Default: 40.")
    parser.add_argument("--true-cfg-scale", type=float, default=4.0, help="True CFG scale. Default: 4.0.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip images whose output already exists.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional seed for reproducible prompt and generation-seed sampling.",
    )
    parser.add_argument(
        "--threshold",
        action="append",
        nargs=2,
        default=[],
        metavar=("CORRUPTION", "VALUE"),
        help="Override an identity threshold, e.g. --threshold eyewear 0.93. Can be repeated.",
    )
    return parser.parse_args()


def _apply_cache(pipeline) -> None:
    cache_dit.enable_cache(
        pipeline,
        cache_config=DBCacheConfig(
            Fn_compute_blocks=8,
            Bn_compute_blocks=0,
            residual_diff_threshold=0.15,
            max_warmup_steps=3,
        ),
        calibrator_config=TaylorSeerCalibratorConfig(taylorseer_order=1),
    )


def load_pipeline(device: str):
    print(f"Loading {MODEL_ID}...")
    pipeline = QwenImageEditPlusPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    pipeline.to(device)
    pipeline.set_progress_bar_config(disable=None)
    print("Enabling DBCache...")
    _apply_cache(pipeline)
    print("Pipeline ready.")
    return pipeline


def iter_image_paths(input_dir: Path, recursive: bool) -> list[Path]:
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    return sorted(path for path in iterator if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def load_rgb_image(path: Path) -> tuple[Image.Image, bytes | None]:
    with Image.open(path) as image:
        icc_profile = image.info.get("icc_profile")
        return ImageOps.exif_transpose(image).convert("RGB"), icc_profile


def build_output_path(input_path: Path, input_dir: Path, output_dir: Path, corruption: str) -> Path:
    relative_path = input_path.relative_to(input_dir)
    return output_dir / corruption / relative_path.with_suffix(".png")


def save_png(image: Image.Image, output_path: Path, icc_profile: bytes | None) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output_path, format="PNG", icc_profile=icc_profile)


def build_negative_prompt(corruption: str) -> str:
    if corruption == "locations":
        return LOCATION_NEGATIVE_PROMPT
    return NEGATIVE_PROMPT


def build_prompt(corruption: str, rng: random.Random) -> tuple[str, str]:
    subtype = ""
    if corruption == "eyewear":
        subtype = "glasses" if rng.random() < 0.80 else "sunglasses"
        variation = rng.choice(PROMPT_VARIATIONS[subtype])
        prompt = (
            "Edit this portrait while preserving the person's identity, facial structure, pose, expression, "
            f"and image style. Add realistic {variation}."
        )
        return prompt, subtype

    if corruption == "occlusions":
        family = rng.choice(tuple(OCCLUSION_VARIATIONS))
        subtype, variation = rng.choice(OCCLUSION_VARIATIONS[family])
        prompt = (
            "Make one localized edit to this existing neck-up portrait only. Keep the original image crop, "
            "camera distance, camera angle, head position, pose, expression, lighting, background, and image "
            "style exactly the same; do not zoom out, reframe, or reveal more of the person or scene. Preserve "
            "the same identifiable person, facial identity, facial geometry, skin, hairstyle, and all unoccluded "
            "facial features. Do not repaint or alter anything except the occluding object. "
            f"Add this realistic partial occlusion within the current crop: {variation}. It may cover a limited "
            "part of the eyes, nose, mouth, cheek, or jaw, but must never hide the whole face or make the person "
            "barely recognizable."
        )
        return prompt, subtype

    if corruption == "lighting":
        subtype, variation = rng.choice(LIGHTING_VARIATIONS)
        prompt = (
            "Edit this portrait while preserving the person's identity, facial structure, pose, and expression. "
            f"Change the lighting to {variation}."
        )
        return prompt, subtype

    if corruption == "locations":
        subtype, setting, clothing, pose_expression, lighting = rng.choice(SCENARIO_VARIATIONS)

        prompt = (
            "A new tight neck-up portrait of the same person from the input image, "
            "with the face large in frame at the same scale. "
            f"{setting}, wearing {clothing}, {pose_expression}, under {lighting}. "
            "Preserve identity and facial geometry."
        )
        return prompt, subtype

    variation = rng.choice(PROMPT_VARIATIONS[corruption])
    if corruption == "hats":
        prompt = (
            "Edit this portrait while preserving the person's identity, facial structure, pose, expression, "
            f"and image style. Add {variation}, keeping the eyes and face visible."
        )
    else:
        raise ValueError(f"unsupported corruption: {corruption}")

    return prompt, subtype


def make_generation_seed(rng: random.Random | None) -> int:
    if rng is None:
        return secrets.randbits(32)
    return rng.randrange(0, 2**32)


def make_torch_generator(device: str, seed: int) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except RuntimeError:
        generator = torch.Generator()
    return generator.manual_seed(seed)


@dataclass(frozen=True)
class FaceFrame:
    face_size: float
    center_x: float
    center_y: float
    num_faces: int
    face_sizes: tuple[float, ...]


@dataclass(frozen=True)
class FramingCheck:
    ok: bool
    reason: str
    face_size_ratio: float | None = None
    center_shift: float | None = None
    num_faces: int | None = None


class IdentitySimilarity:
    def __init__(self, device: torch.device):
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

    def face_frame(self, image: Image.Image) -> FaceFrame | None:
        mtcnn = self.face_cropper.mtcnn
        original_select_largest = mtcnn.select_largest
        try:
            mtcnn.select_largest = False
            image_tensor = self.image_to_tensor(image)[0]
            boxes, probs = mtcnn.detect((image_tensor + 1.0) * 127.5)
        finally:
            mtcnn.select_largest = original_select_largest

        if boxes is None:
            return None

        valid_boxes = [box for box, prob in zip(boxes, probs) if box is not None and prob is not None and prob >= 0.95]

        if not valid_boxes:
            return None

        width, height = image.size

        face_measurements = []
        for box in valid_boxes:
            x1, y1, x2, y2 = (float(value) for value in box[:4])

            face_width = max(0.0, x2 - x1) / width
            face_height = max(0.0, y2 - y1) / height
            face_size = math.sqrt(face_width * face_height)

            face_measurements.append(
                (
                    face_size,
                    ((x1 + x2) / 2.0) / width,
                    ((y1 + y2) / 2.0) / height,
                )
            )

        # Largest detected face is treated as the portrait subject.
        face_measurements.sort(key=lambda item: item[0], reverse=True)
        largest_size, largest_center_x, largest_center_y = face_measurements[0]

        return FaceFrame(
            face_size=largest_size,
            center_x=largest_center_x,
            center_y=largest_center_y,
            num_faces=len(face_measurements),
            face_sizes=tuple(item[0] for item in face_measurements),
        )

    def similarity(self, source: Image.Image, generated: Image.Image) -> float:

        source_tensor = self.image_to_tensor(source)
        generated_tensor = self.image_to_tensor(generated)

        with torch.no_grad():
            source_crop = self.face_cropper.crop(source_tensor)
            generated_crop = self.face_cropper.crop(generated_tensor)
            source_features = self.frs(source_crop)
            generated_features = self.frs(generated_crop)

        return torch_f.cosine_similarity(source_features, generated_features, dim=1).item()


def check_location_framing(source_frame: FaceFrame, generated_frame: FaceFrame | None) -> FramingCheck:
    if generated_frame is None:
        return FramingCheck(ok=False, reason="no generated face detected")
    if generated_frame.num_faces > 1:
        primary_face_size = generated_frame.face_sizes[0]
        largest_secondary_size = generated_frame.face_sizes[1]

        if primary_face_size <= 0.0:
            return FramingCheck(
                ok=False,
                reason="invalid primary generated face size",
                num_faces=generated_frame.num_faces,
            )

        secondary_face_ratio = largest_secondary_size / primary_face_size

        if secondary_face_ratio > LOCATION_MAX_SECONDARY_FACE_RATIO:
            return FramingCheck(
                ok=False,
                reason=(
                    f"detected {generated_frame.num_faces} faces; "
                    f"largest secondary face is too large "
                    f"({secondary_face_ratio:.3f} of primary)"
                ),
                num_faces=generated_frame.num_faces,
            )
    if source_frame.face_size <= 0.0:
        return FramingCheck(ok=True, reason="invalid source face size; framing check skipped")

    face_size_ratio = generated_frame.face_size / source_frame.face_size
    center_shift = math.hypot(
        generated_frame.center_x - source_frame.center_x,
        generated_frame.center_y - source_frame.center_y,
    )

    if face_size_ratio < LOCATION_MIN_FACE_SIZE_RATIO:
        return FramingCheck(
            ok=False,
            reason=f"generated face is too small; likely zoomed out, {face_size_ratio}",
            face_size_ratio=face_size_ratio,
            center_shift=center_shift,
            num_faces=generated_frame.num_faces,
        )
    if face_size_ratio > LOCATION_MAX_FACE_SIZE_RATIO:
        return FramingCheck(
            ok=False,
            reason=f"generated face is too large; crop changed, {face_size_ratio}",
            face_size_ratio=face_size_ratio,
            center_shift=center_shift,
            num_faces=generated_frame.num_faces,
        )
    if center_shift > LOCATION_MAX_CENTER_SHIFT:
        return FramingCheck(
            ok=False,
            reason="generated face moved too far from source position",
            face_size_ratio=face_size_ratio,
            center_shift=center_shift,
            num_faces=generated_frame.num_faces,
        )

    return FramingCheck(
        ok=True,
        reason="ok",
        face_size_ratio=face_size_ratio,
        center_shift=center_shift,
        num_faces=generated_frame.num_faces,
    )


def generate_candidate(
    pipeline,
    image: Image.Image,
    prompt: str,
    seed: int,
    device: str,
    args: argparse.Namespace,
) -> Image.Image:
    inputs = {
        "image": [image],
        "prompt": prompt,
        "generator": make_torch_generator(device, seed),
        "true_cfg_scale": args.true_cfg_scale,
        "negative_prompt": build_negative_prompt(args.corruption),
        "num_inference_steps": args.num_inference_steps,
        "num_images_per_prompt": 1,
        "height": image.height,
        "width": image.width,
    }
    with torch.inference_mode():
        output = pipeline(**inputs)
    candidate = output.images[0].convert("RGB")
    if candidate.size != image.size:
        raise RuntimeError(f"Generated image dimensions {candidate.size} do not match source dimensions {image.size}")
    return candidate


def append_log(log_path: Path, row: dict[str, object]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_path",
        "output_path",
        "corruption",
        "subtype",
        "prompt",
        "generation_seed",
        "attempt",
        "base_threshold",
        "active_threshold",
        "similarity",
        "framing_ok",
        "framing_reason",
        "face_size_ratio",
        "center_shift",
        "num_faces",
        "accepted",
    ]
    write_header = not log_path.exists()
    with log_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def process_image(
    image_path: Path,
    output_path: Path,
    pipeline,
    scorer: IdentitySimilarity,
    rng: random.Random | None,
    base_threshold: float,
    log_path: Path,
    args: argparse.Namespace,
) -> None:
    source_image, icc_profile = load_rgb_image(image_path)
    # Pick one corruption prompt per source image. Retries must explore different seeds for that same corruption.
    prompt, subtype = build_prompt(args.corruption, rng or random.SystemRandom())
    source_frame = scorer.face_frame(source_image) if args.corruption == "locations" else None
    if args.corruption == "locations":
        if source_frame is None:
            raise RuntimeError(f"Cannot enforce location framing because no source face was detected: {image_path}")
        if (
            source_frame.num_faces > 1
            and source_frame.face_sizes[1] / source_frame.face_sizes[0] > LOCATION_MAX_SECONDARY_FACE_RATIO
        ):
            raise RuntimeError(
                f"Cannot enforce location framing because {source_frame.num_faces} source faces were detected: "
                f"{image_path}"
            )
    active_threshold = base_threshold
    attempt = 0
    identity_failures = 0
    best_candidate: Image.Image | None = None
    best_similarity = float("-inf")
    best_attempt = 0
    best_row: dict[str, object] | None = None
    attempt_rows: list[dict[str, object]] = []

    while True:
        attempt += 1
        generation_seed = make_generation_seed(rng)
        candidate = generate_candidate(pipeline, source_image, prompt, generation_seed, args.device, args)
        similarity = scorer.similarity(source_image, candidate)
        framing_check = FramingCheck(ok=True, reason="")
        if args.corruption == "locations":
            framing_check = check_location_framing(source_frame, scorer.face_frame(candidate))

        row = {
            "source_path": str(image_path),
            "output_path": str(output_path),
            "corruption": args.corruption,
            "subtype": subtype,
            "prompt": prompt,
            "generation_seed": generation_seed,
            "attempt": attempt,
            "base_threshold": f"{base_threshold:.6f}",
            "active_threshold": f"{active_threshold:.6f}",
            "similarity": f"{similarity:.6f}",
            "framing_ok": framing_check.ok,
            "framing_reason": framing_check.reason,
            "face_size_ratio": (
                "" if framing_check.face_size_ratio is None else f"{framing_check.face_size_ratio:.6f}"
            ),
            "center_shift": "" if framing_check.center_shift is None else f"{framing_check.center_shift:.6f}",
            "num_faces": "" if framing_check.num_faces is None else framing_check.num_faces,
            "accepted": False,
        }
        attempt_rows.append(row)

        if framing_check.ok and similarity > best_similarity:
            best_candidate = candidate
            best_similarity = similarity
            best_attempt = attempt
            best_row = row

        status = (
            f"{image_path.name}: attempt {attempt}, seed {generation_seed}, "
            f"similarity {similarity:.4f} / {active_threshold:.4f}"
        )
        if args.corruption == "locations":
            status += f", framing {'ok' if framing_check.ok else 'rejected'}"
            if framing_check.reason:
                status += f" ({framing_check.reason})"
        print(status)

        if framing_check.ok and similarity >= active_threshold:
            # A later retry may meet the threshold while an earlier retry is still
            # more similar. Always select the best candidate generated so far.
            assert best_candidate is not None and best_row is not None
            best_row["accepted"] = True
            for attempt_row in attempt_rows:
                append_log(log_path, attempt_row)
            save_png(best_candidate, output_path, icc_profile)
            print(f"Selected best candidate from attempt {best_attempt} with similarity {best_similarity:.4f}.")
            print(f"Wrote {output_path}")
            return

        # Only count an identity failure when the candidate has valid framing.
        # Framing failures must never relax the identity threshold.
        if framing_check.ok and similarity < active_threshold:
            identity_failures += 1

            if identity_failures % 5 == 0:
                old_threshold = active_threshold
                active_threshold *= 0.90

                print(
                    f"Warning: {image_path} failed identity matching "
                    f"{identity_failures} times with valid framing. "
                    f"Relaxing threshold from {old_threshold:.4f} "
                    f"to {active_threshold:.4f} for this image only."
                )

                # Re-evaluate the best correctly framed candidate against the newly relaxed identity threshold.
                if best_candidate is not None and best_similarity >= active_threshold:
                    assert best_row is not None
                    best_row["active_threshold"] = f"{active_threshold:.6f}"
                    best_row["accepted"] = True

                    for attempt_row in attempt_rows:
                        append_log(log_path, attempt_row)

                    save_png(best_candidate, output_path, icc_profile)
                    print(
                        f"Selected best candidate from attempt {best_attempt} "
                        f"with similarity {best_similarity:.4f} "
                        f"after threshold relaxation."
                    )
                    print(f"Wrote {output_path}")
                    return


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()

    if not input_dir.is_dir():
        raise SystemExit(f"Input path is not a directory: {input_dir}")
    thresholds = DEFAULT_THRESHOLDS.copy()
    thresholds.update(parse_threshold_overrides(args.threshold))
    base_threshold = thresholds[args.corruption]

    rng = random.Random(args.seed) if args.seed is not None else None
    image_paths = iter_image_paths(input_dir, args.recursive)
    if not image_paths:
        raise SystemExit(f"No supported images found in {input_dir}")

    print(f"Found {len(image_paths)} images.")
    print(f"Generating {args.corruption} with base identity threshold {base_threshold:.4f}.")
    if args.seed is None:
        print("Using fresh random seeds for every generation attempt.")
    else:
        print(f"Using script RNG seed {args.seed}; every generation attempt still gets its own derived seed.")

    pipeline = load_pipeline(args.device)
    scorer = IdentitySimilarity(torch.device(args.device))
    log_path = output_dir / f"{args.corruption}_ai_generation_log.csv"

    for image_path in image_paths:
        output_path = build_output_path(image_path, input_dir, output_dir, args.corruption)
        if args.skip_existing and output_path.exists():
            print(f"Skipping existing output: {output_path}")
            continue
        process_image(image_path, output_path, pipeline, scorer, rng, base_threshold, log_path, args)

    print(f"Done. Wrote outputs to {output_dir / args.corruption}")
    print(f"Log written to {log_path}")


if __name__ == "__main__":
    main()
