from pathlib import Path
from collections import Counter

ROOT = Path("data/processed/AOD4SeraphimUAVSMID")

CLASS_NAMES = {
    0: "airplane",
    1: "bird",
    2: "drone",
    3: "helicopter",
}

for split in ["train", "val"]:
    label_dir = ROOT / "labels" / split

    counts = Counter()
    empty_images = 0
    total_images = 0

    for label_file in label_dir.glob("*.txt"):
        total_images += 1
        lines = label_file.read_text().splitlines()

        if not lines:
            empty_images += 1
            continue

        for line in lines:
            class_id = int(line.split()[0])
            counts[class_id] += 1

    total_objects = sum(counts.values())

    print(f"\n{split.upper()}")
    print("=" * 35)
    print(f"Images: {total_images}")
    print(f"Empty images: {empty_images}")
    print(f"Total objects: {total_objects}\n")

    for class_id, name in CLASS_NAMES.items():
        count = counts[class_id]
        percentage = 100 * count / total_objects if total_objects else 0
        print(f"{name:12s}: {count:6d} ({percentage:5.1f}%)")