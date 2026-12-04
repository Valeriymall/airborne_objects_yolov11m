import base64
import uuid
from pathlib import Path

import cv2
import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from src.inference.detector import detector
from src.inference.tracker import track_video


# ---------------------------------------------------------
# Paths and configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "outputs" / "api"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {
    ".mp4", ".mov", ".avi", ".mkv", ".webm"
}


# ---------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------

app = FastAPI(
    title="Drone Detection API",
    description="YOLO11m object detection and ByteTrack tracking.",
    version="1.0.0",
)


def get_class_names():
    """Return class names in class-ID order."""
    names = detector.classes

    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]

    return list(names)


@app.get("/")
def root():
    return {
        "message": "Drone Detection API is running.",
        "docs": "/docs",
    }


@app.get("/health")
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": detector.model_path.name,
        "classes": get_class_names(),
    }


@app.get("/classes")
def get_classes():
    return {"classes": get_class_names()}


# ---------------------------------------------------------
# Image detection
# ---------------------------------------------------------

@app.post("/predict")
def predict(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.7),
):
    """
    Receive an image, run YOLO detection and return:
    - Structured detections
    - Detection count
    - Base64-encoded annotated image
    """

    if not 0 < conf <= 1:
        raise HTTPException(400, "conf must be between 0 and 1.")

    if not 0 < iou <= 1:
        raise HTTPException(400, "iou must be between 0 and 1.")

    image_bytes = file.file.read()

    if not image_bytes:
        raise HTTPException(400, "Uploaded image is empty.")

    # Decode uploaded bytes into an OpenCV BGR image.
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(400, "Could not decode uploaded image.")

    try:
        annotated, detections = detector.predict(
            image=image,
            conf=conf,
            iou=iou,
        )

        # Encode annotated image as JPEG.
        success, encoded_image = cv2.imencode(
            ".jpg",
            annotated,
        )

        if not success:
            raise RuntimeError("Could not encode annotated image.")

        image_base64 = base64.b64encode(
            encoded_image.tobytes()
        ).decode("utf-8")

        return {
            "detections": detections,
            "detection_count": len(detections),
            "annotated_image": image_base64,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Detection failed: {exc}",
        )


# ---------------------------------------------------------
# Video tracking
# ---------------------------------------------------------

@app.post("/track")
def track(
    file: UploadFile = File(...),
    conf: float = Form(0.25),
    iou: float = Form(0.7),
    max_frames: int = Form(300),
):
    """
    Receive a video, run YOLO + ByteTrack and save
    the annotated video under outputs/api/.
    """

    if not 0 < conf <= 1:
        raise HTTPException(400, "conf must be between 0 and 1.")

    if not 0 < iou <= 1:
        raise HTTPException(400, "iou must be between 0 and 1.")

    if max_frames < 1:
        raise HTTPException(400, "max_frames must be positive.")

    # Use a unique filename rather than trusting the uploaded name.
    original_suffix = Path(file.filename or "").suffix.lower()

    if original_suffix not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            400,
            "Unsupported video format. Use MP4, MOV, AVI, MKV or WEBM.",
        )

    request_id = uuid.uuid4().hex

    input_path = OUTPUT_DIR / f"{request_id}_input{original_suffix}"
    output_path = OUTPUT_DIR / f"{request_id}_tracked.mp4"

    try:
        # Save uploaded video temporarily.
        with input_path.open("wb") as buffer:
            buffer.write(file.file.read())

        if input_path.stat().st_size == 0:
            raise HTTPException(400, "Uploaded video is empty.")

        # Run the existing ByteTrack implementation.
        summary = track_video(
            input_path=input_path,
            output_path=output_path,
            conf=conf,
            iou=iou,
            max_frames=max_frames,
        )

        if not output_path.exists() or output_path.stat().st_size == 0:
            raise RuntimeError("Tracking did not produce an output video.")

        return {
            "summary": summary,
            "video_url": f"/outputs/{output_path.name}",
        }

    except HTTPException:
        raise

    except ValueError as exc:
        raise HTTPException(400, detail=str(exc))

    except Exception as exc:
        # Remove incomplete output if processing failed.
        output_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Tracking failed: {exc}",
        )

    finally:
        # The original uploaded video is no longer needed.
        input_path.unlink(missing_ok=True)


# ---------------------------------------------------------
# Serve generated videos
# ---------------------------------------------------------

app.mount(
    "/outputs",
    StaticFiles(directory=str(OUTPUT_DIR)),
    name="outputs",
)