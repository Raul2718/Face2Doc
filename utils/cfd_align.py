"""Align portraits to the head placement of the Chicago Face Database."""

import argparse
import inspect
import json
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external/emoca"))
import gdl
import face_alignment
import numpy as np
import torch


def patch_legacy_dependencies():
    """Make old EMOCA/Chumpy code work with Python 3.12 and NumPy 2."""
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec

    old_numpy_names = {
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in old_numpy_names.items():
        if name not in np.__dict__:
            setattr(np, name, value)

    if not hasattr(face_alignment.LandmarksType, "_2D"):
        face_alignment.LandmarksType._2D = face_alignment.LandmarksType.TWO_D


patch_legacy_dependencies()

from gdl.datasets.ImageDatasetHelpers import bbox2point
from gdl.models.DecaFLAME import FLAME
from gdl.models.ResNet import Bottleneck, ResNet
from gdl.utils.FaceDetector import FAN
from PIL import Image, ImageColor, ImageOps
from skimage.transform import estimate_transform, warp
from tqdm import tqdm

# Images larger than DETECT_MAX_SIZE are detected on a copy downscaled to DETECT_SIZE
DETECT_MAX_SIZE = 2560
DETECT_SIZE = 2048


@dataclass
class PreparedFace:
    crop: torch.Tensor
    transform: np.ndarray
    width: int
    height: int
    landmarks: np.ndarray
    box: np.ndarray
    eye_angle: float
    eye_center: np.ndarray


def level_eyes(image, landmarks):
    # Based on https://github.com/NVlabs/ffhq-dataset/blob/master/download_ffhq.py
    eye_a = np.mean(landmarks[36:42], axis=0)
    eye_b = np.mean(landmarks[42:48], axis=0)
    eye_center = 0.5 * (eye_a + eye_b)

    mouth_center = 0.5 * (landmarks[48] + landmarks[54])
    eye_to_eye = eye_b - eye_a
    eye_to_mouth = mouth_center - eye_center
    direction = eye_to_eye - np.flipud(eye_to_mouth) * [-1, 1]
    angle = float(np.degrees(np.arctan2(direction[1], direction[0])))
    angle = (angle + 90.0) % 180.0 - 90.0

    leveled = image.rotate(
        angle,
        resample=Image.Resampling.BICUBIC,
        center=tuple(eye_center),
        fillcolor="white",
    )

    radians = np.radians(angle)
    cosine, sine = np.cos(radians), np.sin(radians)
    relative = landmarks - eye_center
    leveled_landmarks = np.empty_like(landmarks)
    leveled_landmarks[:, 0] = eye_center[0] + cosine * relative[:, 0] + sine * relative[:, 1]
    leveled_landmarks[:, 1] = eye_center[1] - sine * relative[:, 0] + cosine * relative[:, 1]
    return leveled, leveled_landmarks, angle, eye_center


# Minimal copy of DECA's frozen coarse parameter encoder
class CoarseEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ResNet(Bottleneck, [3, 4, 6, 3])
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(2048, 1024),
            torch.nn.ReLU(),
            torch.nn.Linear(1024, 236),
        )

    def forward(self, images):
        return self.layers(self.encoder(images))


class BackgroundRemover:
    def __init__(self, device, weights):
        weights = Path(weights)
        if not weights.is_file():
            raise SystemExit(f"Missing BiRefNet weights: {weights}")

        # BiRefNet code expects to be imported as tools.BiRefNet.
        if "tools" not in sys.modules:
            tools_package = types.ModuleType("tools")
            tools_package.__path__ = [str(Path(__file__).resolve().parents[1] / "external")]
            sys.modules["tools"] = tools_package
        from tools.BiRefNet.models.birefnet import BiRefNet

        self.device = torch.device(device)
        self.model = BiRefNet(bb_pretrained=False)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module.").removeprefix("_orig_mod."): value for key, value in state.items()}
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.model.half()

    @torch.inference_mode()
    def composite(self, images, background):
        tensors = []
        for image in images:
            resized = image.resize((1024, 1024), Image.Resampling.BILINEAR)
            array = np.asarray(resized, dtype=np.float32) / 255.0
            tensors.append(torch.from_numpy(array.copy()).permute(2, 0, 1))

        batch = torch.stack(tensors).to(self.device)
        batch = batch.half()
        # ImageNet normalization
        mean = batch.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = batch.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        masks = self.model((batch - mean) / std)[-1].sigmoid().float()
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)

        height, width = images[0].height, images[0].width
        if masks.shape[-2:] != (height, width):
            masks = torch.nn.functional.interpolate(masks, size=(height, width), mode="bilinear", align_corners=False)
        masks = masks[:, 0].clamp(0, 1).cpu().numpy()

        results = []
        for image, mask in zip(images, masks):
            alpha = Image.fromarray((mask * 255).astype(np.uint8))
            solid = Image.new("RGB", image.size, background)
            results.append(Image.composite(image, solid, alpha))
        return results


def find_images(root):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    return sorted(path for path in Path(root).rglob("*") if path.suffix.lower() in extensions)


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


# Apply DECA's weak-perspective/orthographic camera to 3D points.
# Each camera vector is [scale, horizontal_translation, vertical_translation].
def orthographic_project(points, camera):
    camera = camera.view(-1, 1, 3)
    translated = points[:, :, :2] + camera[:, :, 1:]
    return camera[:, :, :1] * torch.cat([translated, points[:, :, 2:]], dim=2)


class HeadModel:
    def __init__(self, device, assets):
        if not str(device).startswith("cuda"):
            raise SystemExit("This script requires a CUDA device, for example --device cuda:0")
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is not available in this environment")

        assets = Path(assets)
        weights = assets / "DECA" / "data" / "deca_model.tar"
        flame_model = assets / "FLAME" / "geometry" / "generic_model.pkl"
        landmarks = assets / "FLAME" / "geometry" / "landmark_embedding.npy"
        for path in (weights, flame_model, landmarks):
            if not path.is_file():
                raise SystemExit(f"Missing EMOCA asset: {path}")

        self.device = torch.device(device)
        self.detector = FAN(device=device)
        self.encoder = CoarseEncoder()
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        self.encoder.load_state_dict(checkpoint["E_flame"])

        # FLAME expects an object with attribute access. Only these four attributes
        # are needed because texture generation and differentiable rendering are unused.
        config = SimpleNamespace(
            flame_model_path=str(flame_model),
            flame_lmk_embedding_path=str(landmarks),
            n_shape=100,
            n_exp=50,
        )
        self.flame = FLAME(config)
        self.encoder.to(self.device).eval()
        self.flame.to(self.device).eval()

    def preprocess(self, path):
        image = read_image(path)
        detection = image
        if max(image.size) > DETECT_MAX_SIZE:
            scale = DETECT_SIZE / max(image.size)
            size = (round(image.width * scale), round(image.height * scale))
            detection = image.resize(size, Image.Resampling.LANCZOS)
        frame = np.asarray(detection, dtype=np.uint8)
        landmark_sets, landmark_scores, _ = self.detector.model.get_landmarks(
            frame, return_bboxes=True, return_landmark_score=True
        )
        # No candidate face
        if landmark_sets is None:
            return None

        # Average the 68 heatmap confidences for each candidate
        scores = [float(np.mean(score)) for score in landmark_scores]
        face_index = int(np.argmax(scores))

        # Do not use a low-confidence candidate as either an EMOCA crop or fallback
        if scores[face_index] < 0.3:
            return None

        fan_landmarks = np.asarray(landmark_sets[face_index], dtype=np.float64)
        fan_landmarks *= [image.width / detection.width, image.height / detection.height]
        image, fan_landmarks, eye_angle, eye_center = level_eyes(image, fan_landmarks)
        frame = np.asarray(image, dtype=np.uint8)
        box = np.array(
            [
                np.min(fan_landmarks[:, 0]),
                np.min(fan_landmarks[:, 1]),
                np.max(fan_landmarks[:, 0]),
                np.max(fan_landmarks[:, 1]),
            ],
            dtype=np.float64,
        )
        # Convert FAN's non-square landmark extent into EMOCA's square crop center/size
        left, top, right, bottom = box
        old_size, center = bbox2point(left, right, top, bottom, type="kpt68")
        size = int(old_size * 1.25)  # Standard EMOCA crop padding.
        source = np.array(
            [
                [center[0] - size / 2, center[1] - size / 2],
                [center[0] - size / 2, center[1] + size / 2],
                [center[0] + size / 2, center[1] - size / 2],
            ]
        )
        target = np.array([[0, 0], [0, 223], [223, 0]])
        transform = estimate_transform("similarity", source, target)
        crop = warp(frame / 255.0, transform.inverse, output_shape=(224, 224))
        crop = torch.from_numpy(crop.transpose(2, 0, 1)).float()
        return PreparedFace(
            crop=crop,
            transform=transform.params,
            width=image.width,
            height=image.height,
            landmarks=fan_landmarks,
            box=box,
            eye_angle=eye_angle,
            eye_center=eye_center,
        )

    @staticmethod
    def original_points(points, transform):
        crop_points = (points * 0.5 + 0.5) * 224
        homogeneous = np.column_stack([crop_points, np.ones(len(crop_points))])
        return (homogeneous @ np.linalg.inv(transform).T)[:, :2]

    def measure(self, paths):
        anchors = [None] * len(paths)
        prepared = []
        for index, path in enumerate(paths):
            item = self.preprocess(path)
            if item is not None:
                prepared.append((index, item))

        if not prepared:
            return anchors

        images = torch.stack([item.crop for _, item in prepared]).to(self.device)
        with torch.inference_mode():
            # Each row contains all 236 coefficients predicted by the coarse encoder
            parameters = self.encoder(images)
            # Texture and lighting are ignored
            shape, _, expression, pose, camera, _ = torch.split(parameters, [100, 50, 50, 6, 3, 27], dim=1)
            _, fitted_landmarks, _ = self.flame(shape, expression, pose)
            fitted_landmarks = orthographic_project(fitted_landmarks, camera)
            # FLAME/DECA model Y points upward
            fitted_landmarks[:, :, 1] *= -1

            # Neutralizing expression stops an open mouth or smile changing head size
            neutral_expression = torch.zeros_like(expression)
            # Retain the global head pose but set the three jaw rotations to zero
            neutral_pose = pose.clone()
            neutral_pose[:, 3:] = 0
            vertices, landmarks, _ = self.flame(shape, neutral_expression, neutral_pose)
            # Use the same camera predicted by DECA to place both arrays in crop space
            vertices = orthographic_project(vertices, camera)
            landmarks = orthographic_project(landmarks, camera)
            # Z is irrelevant for 2D alignment after projection
            vertices_xy = vertices[:, :, :2]
            landmarks_xy = landmarks[:, :, :2]
            vertices_xy[:, :, 1] *= -1
            landmarks_xy[:, :, 1] *= -1

        vertices_xy = vertices_xy.cpu().numpy()
        landmarks_xy = landmarks_xy.cpu().numpy()
        fitted_landmarks = fitted_landmarks[:, :, :2].cpu().numpy()
        for batch_index, (path_index, item) in enumerate(prepared):
            # Map normalized 224 crop predictions back to full-resolution source pixels
            vertices_original = self.original_points(vertices_xy[batch_index], item.transform)
            landmarks_original = self.original_points(landmarks_xy[batch_index], item.transform)
            fitted_original = self.original_points(fitted_landmarks[batch_index], item.transform)

            fan_height = float(item.box[3] - item.box[1])
            # Compare corresponding nose/eye points in the original image
            fit_error = float(
                np.median(
                    np.linalg.norm(
                        fitted_original[27:48] - item.landmarks[27:48],
                        axis=1,
                    )
                )
                / fan_height
            )
            # FAN-only values are always recorded. If FLAME geometry is unusable, this
            # partial anchor still contains everything required by crop_fan()
            anchor = {
                "fan_x": float((item.box[0] + item.box[2]) * 0.5),
                "fan_center_y": float((item.box[1] + item.box[3]) * 0.5),
                "fan_height": fan_height,
                "fit_error": fit_error,
                "width": item.width,
                "height": item.height,
                "eye_angle": item.eye_angle,
                "eye_center": item.eye_center,
            }

            chin_y = float(landmarks_original[8, 1])
            # Exclude neck/shoulder vertices below the chin from head measurements
            head = vertices_original[vertices_original[:, 1] <= chin_y]
            # Ignore only the outermost FLAME vertices when measuring the head
            head_top = float(np.percentile(head[:, 1], 0.5))
            head_left = float(np.percentile(head[:, 0], 0.5))
            head_right = float(np.percentile(head[:, 0], 99.5))
            head_height = chin_y - head_top
            if head_height <= 10:
                anchors[path_index] = anchor
                continue

            # A complete anchor is eligible for normal FLAME alignment
            anchor.update(
                {
                    "head_x": 0.5 * (head_left + head_right),
                    "head_center_y": 0.5 * (head_top + chin_y),
                    "head_height": head_height,
                }
            )
            anchors[path_index] = anchor
        # Return one complete anchor, FAN-only anchor, or None per original path
        return anchors


# Measure CFD reference portraits and write their median placement to JSON
def calibrate(args):
    paths = find_images(args.refs)
    if not paths:
        raise SystemExit("No reference images found")

    model = HeadModel(args.device, args.assets)
    rows = []
    failed = 0
    for start in tqdm(range(0, len(paths), args.batch_size), desc="Measuring CFD"):
        batch = paths[start : start + args.batch_size]
        for anchor in model.measure(batch):
            if anchor is None or "head_height" not in anchor:
                failed += 1
                continue
            # Divide all pixel Y/height values by source height. This makes the saved
            # template resolution independent while head_x is fixed at 0.5
            rows.append(
                [
                    anchor["head_center_y"] / anchor["height"],
                    anchor["head_height"] / anchor["height"],
                    anchor["fan_center_y"] / anchor["height"],
                    anchor["fan_height"] / anchor["height"],
                    anchor["fit_error"],
                ]
            )

    values = np.asarray(rows, dtype=np.float64)
    if not len(values):
        raise SystemExit("No usable reference images")

    template = {
        "width": args.size,
        "height": args.size,
        "head_x": 0.5,
        "head_center_y": float(np.median(values[:, 0])),
        "head_height": float(np.median(values[:, 1])),
        "fan_center_y": float(np.median(values[:, 2])),
        "fan_height": float(np.median(values[:, 3])),
        "fit_error_max": 0.15,
        "used": int(len(values)),
        "failed": int(failed),
    }
    Path(args.template).write_text(json.dumps(template, indent=2))
    print(json.dumps(template, indent=2))


def transformed_crop(image, anchor, size, scale, tx, ty):
    """Apply eye leveling and calibrated placement in one bicubic resampling."""
    inverse = 1.0 / scale
    radians = np.radians(anchor["eye_angle"])
    cosine, sine = float(np.cos(radians)), float(np.sin(radians))
    center_x, center_y = anchor["eye_center"]

    # Compose leveling and crop placement so the image is resampled only once
    coefficients = (
        cosine * inverse,
        -sine * inverse,
        center_x - cosine * center_x + sine * center_y + (-cosine * tx + sine * ty) * inverse,
        sine * inverse,
        cosine * inverse,
        center_y - sine * center_x - cosine * center_y + (-sine * tx - cosine * ty) * inverse,
    )
    return image.transform(
        size,
        Image.Transform.AFFINE,
        coefficients,
        resample=Image.Resampling.BICUBIC,
        fillcolor="white",
    )


def crop(image, anchor, template):
    out_w, out_h = template["width"], template["height"]
    scale = template["head_height"] * out_h / anchor["head_height"]
    tx = template["head_x"] * out_w - scale * anchor["head_x"]
    ty = template["head_center_y"] * out_h - scale * anchor["head_center_y"]
    return transformed_crop(image, anchor, (out_w, out_h), scale, tx, ty)


# Fallback for a valid FAN detection paired with an unreliable FLAME fit
def crop_fan(image, anchor, template):
    out_w, out_h = template["width"], template["height"]
    scale = template["fan_height"] * out_h / anchor["fan_height"]
    tx = template["head_x"] * out_w - scale * anchor["fan_x"]
    ty = template["fan_center_y"] * out_h - scale * anchor["fan_center_y"]
    return transformed_crop(image, anchor, (out_w, out_h), scale, tx, ty)


def align_worker(args, paths):
    source, destination = Path(args.src), Path(args.dst)
    template = json.loads(Path(args.template).read_text())

    if torch.cuda.is_available():
        torch.cuda.set_device(args.device)
    model = HeadModel(args.device, args.assets)
    remover = None
    background = None
    if args.remove_background:
        try:
            background = ImageColor.getrgb(args.background_color)[:3]
        except ValueError as error:
            raise SystemExit(f"Invalid background color: {args.background_color}") from error
        remover = BackgroundRemover(args.device, args.birefnet_weights)

    padded_paths = []
    fallback_paths = []
    aligned = fallback = copied = 0
    for start in tqdm(range(0, len(paths), args.batch_size), desc=f"Aligning ({args.device})"):
        batch = paths[start : start + args.batch_size]
        anchors = model.measure(batch)
        pending = []
        for path, anchor in zip(batch, anchors):
            image = read_image(path)
            # No FAN candidate cleared FAN_SCORE_MIN. Preserve the entire source with
            # proportional resize and white boxing
            if anchor is None:
                result = ImageOps.pad(image, (template["width"], template["height"]), color="white")
                padded_paths.append(str(path.resolve()))
                copied += 1
            # FAN is valid, but either neutral head geometry was invalid or the projected
            # FLAME nose/eyes disagree too much with FAN
            elif "head_height" not in anchor or anchor["fit_error"] > template["fit_error_max"]:
                result = crop_fan(image, anchor, template)
                fallback_paths.append(str(path.resolve()))
                fallback += 1
            # Both FAN and FLAME agree
            else:
                result = crop(image, anchor, template)
                aligned += 1

            output = (destination / path.relative_to(source)).with_suffix(".jpg")
            pending.append((output, result))

        if remover is not None:
            results = remover.composite([result for _, result in pending], background)
            pending = [(output, result) for (output, _), result in zip(pending, results)]

        for output, result in pending:
            output.parent.mkdir(parents=True, exist_ok=True)
            result.save(output, "JPEG", quality=args.quality)

    return aligned, fallback, copied, padded_paths, fallback_paths


def align_device(index, args, devices, paths, result_dir):
    args.device = devices[index]
    result = align_worker(args, paths[index :: len(devices)])
    (Path(result_dir) / f"{index}.json").write_text(json.dumps(result))


def align_images(args):
    try:
        devices = [torch.device(value.strip()) for value in args.device.split(",")]
    except (ValueError, RuntimeError) as error:
        raise SystemExit(f"Invalid --device: {args.device}") from error
    if any(device.type != "cuda" for device in devices):
        raise SystemExit("Alignment requires CUDA devices, for example --device cuda:0,cuda:1")
    if len(devices) > 1 and any(device.index is None for device in devices):
        raise SystemExit("Use explicit GPU indices when specifying multiple devices")
    if len(set(devices)) != len(devices):
        raise SystemExit("Each GPU must appear only once in --device")

    paths = find_images(args.src)
    if not paths:
        raise SystemExit("No input images found")
    devices = [str(device) for device in devices[: len(paths)]]
    if len(devices) == 1:
        args.device = devices[0]
        results = [align_worker(args, paths)]
    else:
        print(
            f"Splitting {len(paths)} images across {', '.join(devices)}; batch size {args.batch_size} per GPU",
            flush=True,
        )
        # Spawn handles CUDA safely and terminates the other workers if one fails
        # Temporary summaries avoid concurrent writes to the shared fallback logs
        with TemporaryDirectory(prefix="cfd_align_") as result_dir:
            torch.multiprocessing.spawn(
                align_device, args=(args, devices, paths, result_dir), nprocs=len(devices), join=True
            )
            results = [json.loads((Path(result_dir) / f"{index}.json").read_text()) for index in range(len(devices))]

    aligned, fallback, copied = (sum(result[index] for result in results) for index in range(3))
    padded_paths = sorted(path for result in results for path in result[3])
    fallback_paths = sorted(path for result in results for path in result[4])
    logs = Path(__file__).resolve().parents[1] / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "cfd_padded.txt").write_text("\n".join(padded_paths))
    (logs / "cfd_fan_fallback.txt").write_text("\n".join(fallback_paths))

    total = aligned + fallback + copied
    print(f"Saved {total}: aligned={aligned}, fan_fallback={fallback}, padded={copied}")
    print(f"Fallback logs: {logs}")


def add_common_arguments(parser):
    parser.add_argument("--assets", default=str(Path(gdl.__file__).resolve().parents[1] / "assets"))
    parser.add_argument(
        "--device", default="cuda:0", help="CUDA device; apply also accepts a list such as cuda:0,cuda:1"
    )
    parser.add_argument("--batch-size", type=int, default=16)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)

    calibration = commands.add_parser("calibrate")
    calibration.add_argument("--refs", required=True)
    calibration.add_argument("--template", required=True)
    calibration.add_argument("--size", type=int, default=1024)
    add_common_arguments(calibration)

    application = commands.add_parser("apply")
    application.add_argument("--src", required=True)
    application.add_argument("--dst", required=True)
    application.add_argument("--template", required=True)
    application.add_argument("--quality", type=int, default=95)
    application.add_argument("--remove-background", action="store_true")
    application.add_argument("--background-color", default="white")
    application.add_argument(
        "--birefnet-weights",
        default=str(Path(__file__).resolve().parents[1] / "models/BiRefNet/BiRefNet-portrait-epoch_150.pth"),
    )
    add_common_arguments(application)

    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.command == "calibrate":
        if "," in args.device:
            parser.error("calibrate accepts a single CUDA device")
        calibrate(args)
    else:
        align_images(args)


if __name__ == "__main__":
    main()
