from ultralytics import YOLO
from pathlib import Path
import yaml

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data/processed/AOD4SeraphimUAVSMID"
DATA_YAML = DATA / "data.yaml"

MODEL_PATH = (
    PROJECT / "outputs/models/extendedver_yolo11m_640/weights/best.pt"
)

# Check paths
assert DATA_YAML.exists(), f"Dataset YAML not found: {DATA_YAML}"
assert MODEL_PATH.exists(), f"Model checkpoint not found: {MODEL_PATH}"

# Check test split exists
cfg = yaml.safe_load(DATA_YAML.read_text())
assert "test" in cfg, "No test split defined in data.yaml"

print("Test split:", cfg["test"])

model = YOLO(MODEL_PATH)

metrics = model.val(
    data=str(DATA_YAML),
    split="test",
    imgsz=640,
    batch=16,
    workers=4,
    plots=True,
)

print("\nTest results")
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Per-class mAP50-95:", metrics.box.maps)