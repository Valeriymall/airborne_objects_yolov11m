import os
import json
import tempfile
from pathlib import Path
from io import BytesIO

import gradio as gr
import requests

from PIL import Image


# FastAPI address.
# Can be overridden with the API_URL environment variable.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def check_api():
    """Check whether the inference backend is running."""

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )
        response.raise_for_status()

        data = response.json()

        return f"API connected. Model: {data['model']}"

    except requests.RequestException:
        return "API unavailable. Start the FastAPI backend first."


def detect_image(image, conf, iou):
    """Send an image to FastAPI and display its predictions."""

    if image is None:
        return None, [], "Please upload an image."

    try:
        # Convert PIL image to JPEG bytes.
        image_buffer = BytesIO()
        image.save(image_buffer, format="JPEG")
        image_buffer.seek(0)

        files = {
            "file": ("image.jpg", image_buffer, "image/jpeg")
        }

        data = {
            "conf": conf,
            "iou": iou,
        }

        # Send image to FastAPI.
        response = requests.post(
            f"{API_URL}/predict",
            files=files,
            data=data,
            timeout=120,
        )

        response.raise_for_status()
        result = response.json()

        # Decode the returned annotated image.
        import base64

        annotated_bytes = base64.b64decode(
            result["annotated_image"]
        )

        annotated_image = Image.open(
            BytesIO(annotated_bytes)
        ).convert("RGB")

        # Prepare table rows.
        rows = []

        for detection in result["detections"]:
            x1, y1, x2, y2 = detection["bbox"]

            rows.append([
                detection["class_name"],
                round(detection["confidence"], 4),
                round(x1, 2),
                round(y1, 2),
                round(x2, 2),
                round(y2, 2),
            ])

        status = (
            f"Detected {result['detection_count']} objects."
        )

        return annotated_image, rows, status

    except requests.RequestException as exc:
        return None, [], f"API request failed: {exc}"

    except Exception as exc:
        return None, [], f"Error: {exc}"


def track_video(video_path, conf, iou):
    """Send a video to FastAPI for object tracking."""

    if video_path is None:
        return None, "Please upload a video."

    try:
        # Upload the video to the backend.
        with open(video_path, "rb") as video_file:

            files = {
                "file": (
                    Path(video_path).name,
                    video_file,
                    "video/mp4",
                )
            }

            data = {
                "conf": conf,
                "iou": iou,
            }

            response = requests.post(
                f"{API_URL}/track",
                files=files,
                data=data,
                timeout=600,
            )

        response.raise_for_status()
        result = response.json()

        # Download the annotated video from FastAPI.
        video_response = requests.get(
            f"{API_URL}{result['video_url']}",
            timeout=120,
        )

        video_response.raise_for_status()

        # Gradio needs a local file path for its Video output.
        with tempfile.NamedTemporaryFile(
            suffix=".mp4",
            delete=False,
        ) as temp_file:
            temp_file.write(video_response.content)
            output_path = temp_file.name

        summary = json.dumps(
            result["summary"],
            indent=4,
        )

        return output_path, summary

    except requests.RequestException as exc:
        return None, f"API request failed: {exc}"

    except Exception as exc:
        return None, f"Error: {exc}"


# ---------------------------------------------------------
# Gradio interface
# ---------------------------------------------------------

with gr.Blocks(title="Drone Detection") as demo:

    gr.Markdown(
        """
        # Drone Detection and Tracking

        YOLO11m-based detection of airplanes, birds, drones and helicopters.
        """
    )

    api_status = gr.Textbox(
        label="Backend status",
        value=check_api(),
        interactive=False,
    )

    refresh_button = gr.Button("Check API connection")
    refresh_button.click(
        fn=check_api,
        outputs=api_status,
    )

    # Shared inference settings.
    with gr.Row():
        confidence = gr.Slider(
            minimum=0.01,
            maximum=1.0,
            value=0.25,
            step=0.01,
            label="Confidence threshold",
        )

        iou = gr.Slider(
            minimum=0.01,
            maximum=1.0,
            value=0.7,
            step=0.01,
            label="NMS IoU threshold",
        )

    with gr.Tabs():

        # Image detection.
        with gr.Tab("Image Detection"):

            with gr.Row():
                image_input = gr.Image(
                    type="pil",
                    label="Input image",
                )

                image_output = gr.Image(
                    type="pil",
                    label="Annotated image",
                )

            detect_button = gr.Button(
                "Detect objects",
                variant="primary",
            )

            detection_table = gr.Dataframe(
                headers=[
                    "Class",
                    "Confidence",
                    "X1",
                    "Y1",
                    "X2",
                    "Y2",
                ],
                label="Detections",
                interactive=False,
            )

            image_status = gr.Textbox(
                label="Status",
                interactive=False,
            )

            detect_button.click(
                fn=detect_image,
                inputs=[
                    image_input,
                    confidence,
                    iou,
                ],
                outputs=[
                    image_output,
                    detection_table,
                    image_status,
                ],
            )

        # Video tracking.
        with gr.Tab("Video Tracking"):

            with gr.Row():
                video_input = gr.Video(
                    label="Input video",
                )

                video_output = gr.Video(
                    label="Tracked video",
                )

            track_button = gr.Button(
                "Track objects",
                variant="primary",
            )

            tracking_summary = gr.Code(
                label="Tracking summary",
                language="json",
            )

            track_button.click(
                fn=track_video,
                inputs=[
                    video_input,
                    confidence,
                    iou,
                ],
                outputs=[
                    video_output,
                    tracking_summary,
                ],
            )


# Launch Gradio.
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
    )