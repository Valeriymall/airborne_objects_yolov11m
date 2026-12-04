from pathlib import Path
from threading import Lock

import cv2
from ultralytics import YOLO


# Project root: drone-detection/
ROOT = Path(__file__).resolve().parents[2]

# Default trained checkpoint.
DEFAULT_MODEL = (
    ROOT
    / "outputs/models/extendedver_yolo11m_640/weights/best.pt"
)


class Detector:
    """
    Central interface to the YOLO model.

    The model is loaded once and reused for all inference requests.
    """

    def __init__(self, model_path: Path = DEFAULT_MODEL):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

        # Prevent simultaneous requests from interfering with inference.
        self.lock = Lock()

    @property
    def classes(self):
        """Return the model's class names."""
        return self.model.names

    def predict(
        self,
        image,
        conf: float = 0.25,
        iou: float = 0.7,
    ):
        """
        Run object detection on an image.

        Returns:
            annotated: BGR image with bounding boxes.
            detections: List of structured detection dictionaries.
        """

        with self.lock:
            results = self.model.predict(
                source=image,
                conf=conf,
                iou=iou,
                imgsz=640,
                verbose=False,
            )

        result = results[0]

        # Draw bounding boxes and labels.
        annotated = result.plot()

        detections = []

        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())

                detections.append({
                    "class_id": class_id,
                    "class_name": self.classes[class_id],
                    "confidence": float(box.conf.item()),
                    "bbox": [
                        float(x)
                        for x in box.xyxy[0].tolist()
                    ],
                })

        return annotated, detections


# Shared detector instance.
# Importing this object from different modules reuses the same model.
detector = Detector()