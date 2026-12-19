"""Build the Stage 3 training identities (data/CelebA-HQ-IDs/train) from CelebAMask-HQ.

Groups the 30,000 CelebA-HQ images by CelebA identity into id_XXXXX/ folders. The
identities are sorted by ID, and the first 80% (4,974 identities, 24,872 images) form
the training split. The remaining identities are not used for training.
"""

import argparse
import math
import shutil
from collections import defaultdict
from pathlib import Path

TRAIN_FRACTION = 0.8


def train_identities(images_dir: Path, mapping_file: Path, identity_file: Path) -> dict[int, list[Path]]:
    """Return the training identities and their CelebA-HQ images."""
    # CelebA file name -> CelebA identity
    identity_of = {}
    for line in identity_file.read_text().splitlines():
        if line.strip():
            name, identity = line.split()
            identity_of[name] = int(identity)

    # CelebA-HQ index -> CelebA file name (first line is the header)
    celeba_name_of = {}
    for line in mapping_file.read_text().splitlines()[1:]:
        if line.strip():
            index, _, name = line.split()
            celeba_name_of[int(index)] = name

    by_identity = defaultdict(list)
    for path in images_dir.rglob("*.jpg"):
        by_identity[identity_of[celeba_name_of[int(path.stem)]]].append(path)

    identities = sorted(by_identity)
    return {identity: by_identity[identity] for identity in identities[: math.ceil(TRAIN_FRACTION * len(identities))]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="CelebAMask-HQ CelebA-HQ-img folder")
    parser.add_argument("--mapping", type=Path, required=True, help="CelebA-HQ-to-CelebA-mapping.txt")
    parser.add_argument("--identities", type=Path, required=True, help="CelebA identity_CelebA.txt")
    parser.add_argument("--output-dir", type=Path, default=Path("data/CelebA-HQ-IDs/train"))
    args = parser.parse_args()

    split = train_identities(args.images, args.mapping, args.identities)
    for identity, paths in split.items():
        identity_dir = args.output_dir / f"id_{identity:05d}"
        identity_dir.mkdir(parents=True, exist_ok=True)
        for path in paths:
            shutil.copy2(path, identity_dir / path.name)
    print(f"Wrote {sum(map(len, split.values()))} images of {len(split)} identities to {args.output_dir}")


if __name__ == "__main__":
    main()
