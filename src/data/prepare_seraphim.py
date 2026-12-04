
from pathlib import Path
import random
import math
import shutil
from collections import defaultdict

# --------------------------------------------------
# Configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

SERAPHIM = ROOT / "data/raw/seraphim"

SOURCE_IMAGES = SERAPHIM / "train" / "images"
SOURCE_LABELS = SERAPHIM / "train" / "labels"

DEST_IMAGES = ROOT / "data/processed/AOD4/images/train"
DEST_LABELS = ROOT / "data/processed/AOD4/labels/train"

N_IMAGES = 3000
SEED = 42

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SOURCE_CLASS = 0
TARGET_CLASS = 2


# --------------------------------------------------
# Validate and convert YOLO labels
# --------------------------------------------------

def convert_label(label_path):
    lines = []

    for line_number, line in enumerate(
        label_path.read_text().splitlines(), start=1
    ):
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise ValueError(
                f"{label_path}, line {line_number}: "
                f"expected 5 values, got {len(parts)}"
            )

        try:
            class_id = int(parts[0])
            coords = [float(x) for x in parts[1:]]
        except ValueError:
            raise ValueError(
                f"{label_path}, line {line_number}: invalid values"
            )

        if class_id != SOURCE_CLASS:
            raise ValueError(
                f"{label_path}, line {line_number}: "
                f"expected class {SOURCE_CLASS}, got {class_id}"
            )

        if not all(math.isfinite(x) for x in coords):
            raise ValueError(
                f"{label_path}, line {line_number}: non-finite coordinates"
            )

        x, y, w, h = coords

        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError(
                f"{label_path}, line {line_number}: "
                "box centre outside normalized image bounds"
            )

        if not (0 < w <= 1 and 0 < h <= 1):
            raise ValueError(
                f"{label_path}, line {line_number}: invalid box dimensions"
            )

        if x - w / 2 < -1e-6 or x + w / 2 > 1 + 1e-6:
            raise ValueError(
                f"{label_path}, line {line_number}: box exceeds image width"
            )

        if y - h / 2 < -1e-6 or y + h / 2 > 1 + 1e-6:
            raise ValueError(
                f"{label_path}, line {line_number}: box exceeds image height"
            )

        parts[0] = str(TARGET_CLASS)
        lines.append(" ".join(parts))

    return "\n".join(lines) + ("\n" if lines else "")


# --------------------------------------------------
# Find matching image-label pairs
# --------------------------------------------------

def main():

    assert SOURCE_IMAGES.exists(), SOURCE_IMAGES
    assert SOURCE_LABELS.exists(), SOURCE_LABELS
    assert DEST_IMAGES.exists(), DEST_IMAGES
    assert DEST_LABELS.exists(), DEST_LABELS

    images = sorted(
        p for p in SOURCE_IMAGES.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    # Index labels by filename stem.
    label_map = defaultdict(list)

    for label_path in SOURCE_LABELS.rglob("*.txt"):
        label_map[label_path.stem].append(label_path)

    # Check for duplicate label stems.
    duplicates = {
        stem: paths
        for stem, paths in label_map.items()
        if len(paths) > 1
    }

    if duplicates:
        raise ValueError(
            f"Found {len(duplicates)} duplicate label stems. "
            f"Example: {next(iter(duplicates))}"
        )

    # Match images to labels by filename stem.
    pairs = []
    missing = []

    for image_path in images:
        matches = label_map.get(image_path.stem, [])

        if not matches:
            missing.append(image_path)
            continue

        pairs.append((image_path, matches[0]))

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} images have no matching label. "
            f"Example: {missing[0]}"
        )

    print(f"Found {len(pairs)} image-label pairs")

    if len(pairs) < N_IMAGES:
        raise ValueError(
            f"Requested {N_IMAGES} images, "
            f"but only found {len(pairs)}"
        )

    # --------------------------------------------------
    # Random sampling
    # --------------------------------------------------

    rng = random.Random(SEED)
    selected = rng.sample(pairs, N_IMAGES)

    # --------------------------------------------------
    # Validate everything before copying
    # --------------------------------------------------

    converted = []

    for image_path, label_path in selected:
        label_text = convert_label(label_path)

        # Use a unique filename based on the original image name.
        unique_name = f"seraphim_{image_path.stem}{image_path.suffix.lower()}"

        destination_image = DEST_IMAGES / unique_name
        destination_label = DEST_LABELS / (Path(unique_name).stem + ".txt")

        if destination_image.exists() or destination_label.exists():
            raise FileExistsError(
                f"Destination already exists: {unique_name}. "
                "Has this script already been run?"
            )

        converted.append(
            (image_path, label_text, destination_image, destination_label)
        )

    # --------------------------------------------------
    # Copy images and write converted labels
    # --------------------------------------------------

    for image_path, label_text, destination_image, destination_label in converted:
        shutil.copy2(image_path, destination_image)
        destination_label.write_text(label_text)

    print("\nFinished adding Seraphim!")
    print(f"Images added: {len(converted)}")
    print(f"Labels added: {len(converted)}")
    print(f"Images: {DEST_IMAGES}")
    print(f"Labels: {DEST_LABELS}")


if __name__ == "__main__":
    main()
