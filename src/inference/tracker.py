from collections import defaultdict
from pathlib import Path

import cv2

from src.inference.detector import detector


def track_video(
    input_path: Path,
    output_path: Path,
    conf: float = 0.25,
    iou: float = 0.7,
    max_frames: int = 300,
):
    """
    Track objects in a video using Ultralytics ByteTrack.

    Args:
        input_path: Original video.
        output_path: Destination for annotated video.
        conf: Detection confidence threshold.
        iou: NMS IoU threshold.
        max_frames: Maximum number of frames to process.

    Returns:
        summary: Tracking statistics.
    """

    input_path = Path(input_path)
    output_path = Path(output_path)

    # Read video properties.
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise ValueError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cap.release()

    # MP4 output writer.
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps if fps > 0 else 30,
        (width, height),
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    # Track unique IDs separately for each class.
    tracked_ids = defaultdict(set)

    processed_frames = 0

    try:
        # Use the shared model instance.
        with detector.lock:
            results = detector.model.track(
                source=str(input_path),
                stream=True,
                tracker="bytetrack.yaml",
                conf=conf,
                iou=iou,
                imgsz=640,
                persist=False,
                verbose=False,
            )

            for result in results:

                if processed_frames >= max_frames:
                    break

                # Draw boxes and tracking IDs.
                annotated = result.plot()

                # Collect unique track IDs.
                if result.boxes is not None:
                    if result.boxes.id is not None:

                        ids = result.boxes.id.int().cpu().tolist()
                        classes = result.boxes.cls.int().cpu().tolist()

                        for track_id, class_id in zip(ids, classes):
                            tracked_ids[class_id].add(track_id)

                writer.write(annotated)
                processed_frames += 1

    finally:
        writer.release()

    # Build class-wise summary.
    summary = {
        "processed_frames": processed_frames,
        "unique_objects": sum(
            len(ids) for ids in tracked_ids.values()
        ),
        "objects_by_class": {
            detector.classes[class_id]: len(ids)
            for class_id, ids in tracked_ids.items()
        },
        "fps": fps,
    }

    return summary