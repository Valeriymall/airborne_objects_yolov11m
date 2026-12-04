# Airborne Object Detection and Tracking

An end-to-end computer vision project for detecting and tracking **airplanes, birds, drones, and helicopters** in images and videos.

Built using **YOLO11m**, PyTorch, OpenCV, ByteTrack, FastAPI, and Gradio.

## Features

- Object detection using a fine-tuned YOLO11m model.
- Image inference with bounding boxes and confidence scores.
- Video object tracking using ByteTrack.
- REST API built with FastAPI.
- Interactive web interface built with Gradio.
- Dataset preparation and evaluation pipelines.

## Model performance

The model was evaluated on a held-out test set.

| Metric | Score |
|---|---:|
| Precision | 0.884 |
| Recall | 0.842 |
| mAP@50 | 0.898 |
| mAP@50–95 | 0.626 |

### Evaluation visualisations

**Precision curve**

![Box precision curve](outputs/results/BoxP_curve.png)

**Normalised confusion matrix**

![Normalised confusion matrix](outputs/results/confusion_matrix_normalized.png)

**Training label distribution**

![Training labels](outputs/results/labels.png)

**Training results**

![Training results](outputs/results/results.png)

## Dataset

The training dataset combines three sources:

- AOD4
- UAV-SMID
- Seraphim

The model detects four classes:

| ID | Class |
|---:|---|
| 0 | Airplane |
| 1 | Bird |
| 2 | Drone |
| 3 | Helicopter |

Annotations use the YOLO format with normalised bounding-box coordinates.

The original datasets are not included in this repository. Please obtain them from their respective providers and check their licensing conditions.

## Project structure

```text
drone-detection/
├── configs/
├── data/
│   ├── external/
│   ├── processed/
│   └── raw/
├── outputs/
│   ├── api/
│   ├── figures/
│   ├── models/
│   ├── predictions/
│   └── results/
└── src/
    ├── api/
    ├── data/
    ├── frontend/
    ├── inference/
    ├── training/
    └── main.py
```

## Installation

Requires Python 3.10+ and a compatible PyTorch installation.

Clone the repository:

```bash
git clone https://github.com/Valeriymall/airborne_objects_yolov11m.git
cd airborne_objects_yolov11m
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install PyTorch separately using the instructions for your hardware:

https://pytorch.org/get-started/locally/

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Running the application

The application consists of a FastAPI backend and a Gradio frontend.

Make sure the trained model checkpoint is available at:

```text
outputs/models/extendedver_yolo11m_640/weights/best.pt
```

Start both services:

```bash
python -m src.main
```

Open the interface:

http://127.0.0.1:7860

The API documentation is available at:

http://127.0.0.1:8000/docs

Alternatively, start the services independently:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

```bash
python -m src.frontend.app
```

## Training

Training scripts and dataset preparation utilities are located under `src/`.

Training configuration files are stored in `configs/`. Model checkpoints and training outputs are saved under `outputs/models/`.

## Technologies

- Python
- PyTorch
- Ultralytics YOLO11
- OpenCV
- ByteTrack
- FastAPI
- Gradio

## License

See `LICENSE` for the licensing terms of this project. Original datasets and pretrained components may be subject to separate licenses.
