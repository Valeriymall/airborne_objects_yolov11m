from pathlib import Path
from collections import Counter
import re
import shutil
import numpy as np
import random
from sklearn.model_selection import StratifiedGroupKFold


PROJECT = Path(__file__).resolve().parents[2]
RAW = PROJECT / "data/raw/AOD4"
OUT = PROJECT / "data/processed/AOD4"
IMG_DIR = RAW / "Images"
LBL_DIR = RAW / "Annotations" / "YOLOv8 format"
SEED = 42  #hehe
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
CLASS_NAMES = ["airplane", "bird", "drone", "helicopter"]


def group_key(stem: str) -> str:  #determine group identifies
    base = stem.split(".rf.")[0]  #remove the appended flash
    m = re.match(r"(yt-.+)-\d+_jpg$", base)  # video frame: group by video id, e.g. yt-VIDEOID-001_jpg becomes yt-VIDEOID
    return m.group(1) if m else base


def clean_label(text: str, name: str, log: list) -> str:
    out = []
    for line in text.splitlines():  #returns cleaned yolo annotations if not already
        tok = line.split()
        if not tok:
            continue
        if len(tok) == 5:
            out.append(" ".join(tok))
        elif len(tok) >= 7 and len(tok) % 2 == 1:  #if it is a polygon, convert it into bounding boxes
            c = tok[0]
            xs, ys = map(float, tok[1::2]), map(float, tok[2::2])
            xs, ys = list(xs), list(ys)
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            out.append(f"{c} {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}")
            log.append(f"polygon->box in {name}")
        else:
            log.append(f"dropped line in {name}: {len(tok)} tokens")
    return "\n".join(out) + ("\n" if out else "")


## 1. combine all splits ##
items = []  # each tuple will have the format (image_path, label_path, group)
for split in ["train", "valid", "test"]:
    for p in (IMG_DIR / split).iterdir():
        if p.suffix.lower() in IMG_EXT:
            lp = LBL_DIR / split / "labels" / f"{p.stem}.txt"
            assert lp.exists(), lp
            items.append((p, lp, group_key(p.stem)))
print("total images:", len(items))

groups = [g for _, _, g in items]  #extracts groups and looks at how many entries in each group 
sizes = Counter(groups)
print("unique groups:", len(sizes))
print("largest groups:", sizes.most_common(8))

MAX_PER_GROUP = 150  #limit number of images from each group, CAN ADJUST.
rng = random.Random(SEED)
def dom_class(lp):  #reads dominant class of an image 
    cs = [int(l.split()[0]) for l in lp.read_text().splitlines() if l.strip()]
    return Counter(cs).most_common(1)[0][0] if cs else 4

by_group = {}    #creates dict with group as the key and the images belonging to that group as its value
for it in items:
    by_group.setdefault(it[2], []).append(it)
items = []

for g, lst in by_group.items():   #select images from each group, shuffle them, prioritze classes 0 and 3 first
    rng.shuffle(lst)
    lst.sort(key=lambda it: dom_class(it[1]) in (0, 3), reverse=True)  # classes 0 and 3 first
    items.extend(lst[:MAX_PER_GROUP])  #cut down to at most MAX_PER_GROUP images per class so no single group dominates
groups = [g for _, _, g in items]   #updates group info using the above
print("after cap:", len(items), "images")

## 2. group-aware, stratified split with seed search ##
# We want train / valid / test proportions of 70 / 20 / 10, but also that 
# -no source group crosses splits
# -similar class distributions across splits
# -approx desired split sizes

N = len(items)
groups_arr = np.array(groups)

# count objects per class for every image (each label file is read once)
# creates matrix with four columns, each row corresponds to one image, eg [0  1  2  0], means 1 bird 2 drones nothing else
box_counts = np.zeros((N, 4))
for i, (_, lp, _) in enumerate(items):
    for l in lp.read_text().splitlines():
        if l.strip():
            box_counts[i, int(l.split()[0])] += 1

# stratification label: dominant class, or 4 for background-only images
y = np.array([box_counts[i].argmax() if box_counts[i].sum() > 0 else 4 for i in range(N)])  #determine dominant class
overall = box_counts.sum(0) / box_counts.sum()  #overall class proportions: sum of columns (total number of objects per class) / sum of all objects
TARGET = {"train": 0.7, "val": 0.2, "test": 0.1}


def make_split(seed):
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)  #creates 10 folds 
    folds = [te for _, te in sgkf.split(np.zeros(N), y, groups_arr)]
    return {                                            #combines the 10 total folds into desired proportions 7/2/1
        "train": np.concatenate(folds[:7]),   
        "val": np.concatenate(folds[7:9]),
        "test": folds[9],
    }


def score(sp):   #evaluates how good a candidate split is based on how much it deviates from the desired 7/2/1 distribution
    worst = 0.0
    for name, ids in sp.items():
        c = box_counts[ids].sum(0)
        worst = max(worst, np.abs(c / c.sum() - overall).max())   # class share deviation
        worst = max(worst, abs(len(ids) / N - TARGET[name]))      # split size deviation
    return worst



best_seed = 29  # found by searching seeds 0-99 on the capped data, worst deviation 0.023
print(f"seed: {best_seed}, worst deviation: {score(make_split(best_seed)):.3f}")
split_idx = {k: list(v) for k, v in make_split(best_seed).items()}  #actually writes the final splits

## 3. write processed layout ##
if OUT.exists():
    shutil.rmtree(OUT)  # CAREFUL! REMOVES EVERYTHING IN TARGET DIRECTORY!
log = []
for split, ids in split_idx.items():  #generate new dataset and needed directories
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)
    cls = Counter()
    for i in ids:  #iterates over indices belonging to current split
        ip, lp, _ = items[i]  #ignoring group identifier
        (OUT / "images" / split / ip.name).symlink_to(ip.resolve())  #create symbolink link to original image instead of copying it
        txt = clean_label(lp.read_text(), lp.name, log)    #clean and save annotations 
        (OUT / "labels" / split / lp.name).write_text(txt)
        cls.update(int(l.split()[0]) for l in txt.splitlines())  #counts class IDs in cleaned annotations
    print(split, len(ids), "images, class counts:", dict(sorted(cls.items())))

## 4. data.yaml ## Creates YOLO configuration file, i.e. converts class names into format expected by YOLO
names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
(OUT / "data.yaml").write_text(
    f"path: {OUT.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n"
)

## 5. verify no group crosses splits ##
sets = {s: {items[i][2] for i in ids} for s, ids in split_idx.items()}
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    print(f"group overlap {a}/{b}:", len(sets[a] & sets[b]))
print("\n".join(log))