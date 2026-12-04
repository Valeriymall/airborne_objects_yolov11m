from ultralytics import YOLO
from custom_trainer import SeparateValLoaderTrainer

model = YOLO(
    "outputs/models/extendedver_yolo11m_640/weights/last.pt"
)

model.train(
    resume=True,
    trainer=SeparateValLoaderTrainer,
    workers=4,
    batch=8,
    cache=False,
    amp=False,
)
