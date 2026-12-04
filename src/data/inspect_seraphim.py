from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "data/raw/seraphim"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for split in ["train", "test"]:
    img_files = [p for p in (ROOT / split / "images").rglob("*") if p.suffix.lower() in IMG_EXT]
    imgs = {p.stem: p for p in img_files}
    lbls = {p.stem: p for p in (ROOT / split / "labels").rglob("*.txt")}
    print(f"{split}: {len(img_files)} image files ({len(imgs)} unique names), {len(lbls)} label files, "
          f"{len(set(imgs) - set(lbls))} images without label, {len(set(lbls) - set(imgs))} labels without image")
    classes, ntok, sides, empty = Counter(), Counter(), [], 0
    for lp in lbls.values():
        lines = [l.split() for l in lp.read_text().splitlines() if l.strip()]
        empty += not lines
        for t in lines:
            ntok[len(t)] += 1
            classes[t[0]] += 1
            if len(t) == 5:
                sides.append((float(t[3]) * float(t[4])) ** 0.5)
    print("  class ids:", dict(classes), "| tokens per line:", dict(ntok), "| empty labels:", empty)
    if sides:
        s = np.array(sides)
        print(f"  box side: median {np.median(s):.3f}, 10th-90th pct "
              f"{np.percentile(s, 10):.3f}-{np.percentile(s, 90):.3f}, share above 0.15: {np.mean(s > 0.15):.0%}")