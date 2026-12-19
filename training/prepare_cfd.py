"""Build the Stage 1-2 CFD targets (data/chicago_face_db) from the original CFD images.

For each file in cfd_targets.txt: convert the embedded ICC profile to sRGB, take the
centered square crop, resize it to 1024x1024 (Lanczos) and save it as PNG.
"""

import argparse
import io
from pathlib import Path

from PIL import Image, ImageCms

SIZE = 1024
TARGETS = Path(__file__).with_name("cfd_targets.txt")


def to_srgb(image: Image.Image) -> Image.Image:
    profile = image.info.get("icc_profile")
    if not profile:
        return image.convert("RGB")
    source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
    return ImageCms.profileToProfile(image, source, ImageCms.createProfile("sRGB"), outputMode="RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cfd-dir", type=Path, required=True, help="Folder with the original CFD JPG images")
    parser.add_argument("--output-dir", type=Path, default=Path("data/chicago_face_db"))
    args = parser.parse_args()

    names = TARGETS.read_text().split()
    originals = {path.stem: path for path in args.cfd_dir.rglob("*.jpg")}
    missing = [name for name in names if Path(name).stem not in originals]
    if missing:
        raise SystemExit(f"{len(missing)} CFD images not found in {args.cfd_dir}, e.g. {missing[0]}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        with Image.open(originals[Path(name).stem]) as image:
            image = to_srgb(image)
        width, height = image.size
        side = min(width, height)
        left, top = (width - side) // 2, (height - side) // 2
        image = image.crop((left, top, left + side, top + side)).resize((SIZE, SIZE), Image.LANCZOS)
        image.save(args.output_dir / name)
    print(f"Wrote {len(names)} images to {args.output_dir}")


if __name__ == "__main__":
    main()
