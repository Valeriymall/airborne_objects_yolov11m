import sys
from pathlib import Path

import yaml
from ultralytics import YOLO
from custom_trainer import SeparateValLoaderTrainer

ROOT = Path(__file__).resolve().parents[2]

cfg_path = ROOT / (
    sys.argv[1] if len(sys.argv) > 1 else "configs/baseline.yaml"
)

cfg = yaml.safe_load(cfg_path.read_text())
assert cfg, f"{cfg_path} is empty or missing"

# Extract custom settings.
force_amp = cfg.pop("force_amp", False)

# Only bypass the AMP check if explicitly requested.
if force_amp:
    import ultralytics.engine.trainer as trainer
    trainer.check_amp = lambda model: True

# Resolve dataset path.
cfg["data"] = str(ROOT / cfg["data"])

# Initialize model.
model = YOLO(cfg.pop("model"))

# Train with separate training/validation DataLoader settings.
model.train(
    trainer=SeparateValLoaderTrainer,
    project=str(ROOT / "outputs/models"),
    **cfg,
)
