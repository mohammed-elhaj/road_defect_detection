# Road Defect Detection (YOLOv8 + Streamlit)

[![tests](https://github.com/mohammed-elhaj/road_defect_detection/actions/workflows/tests.yml/badge.svg)](https://github.com/mohammed-elhaj/road_defect_detection/actions/workflows/tests.yml)

A web app that finds road defects, such as potholes and cracks, in a photo. Upload an image and a fine-tuned **YOLOv8** model draws a box around each defect, with its class and confidence, next to the original.

## How it works

```mermaid
flowchart LR
    U[Upload JPG / PNG] --> C[Convert to RGB array]
    C --> M[YOLOv8 inference<br/>Ultralytics]
    M --> F[Keep boxes above<br/>confidence threshold]
    F --> S[Structure results<br/>boxes, scores, classes]
    S --> D[Draw boxes + labels<br/>OpenCV]
    D --> UI[Side-by-side view<br/>+ defect count]
```

- `app/utils/detection.py` wraps the model: it runs inference and turns Ultralytics results into plain lists of boxes, scores and class names, then draws labelled boxes with OpenCV.
- `app/main.py` is the Streamlit UI. The model is loaded once and cached with `st.cache_resource`.
- `app/config/settings.py` holds the model path and confidence threshold, both overridable with environment variables.

## Run it locally

```bash
git clone https://github.com/mohammed-elhaj/road_defect_detection.git
cd road_defect_detection
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Model weights:** the trained weights aren't stored in git. Put your YOLOv8 weights at `models/best.pt` (after training with Ultralytics, they're in `runs/detect/train/weights/best.pt`), or point to another file:

```bash
export MODEL_PATH=/path/to/best.pt        # optional, defaults to models/best.pt
export CONFIDENCE_THRESHOLD=0.25          # optional
streamlit run app/main.py
```

## Tests

```bash
pip install numpy pytest opencv-python-headless
pytest -q tests
```

The tests feed fake YOLO results to the detector, so they run without PyTorch or model weights. They check that detections are converted correctly, that the confidence threshold reaches the model, and that drawing boxes doesn't modify the original image. GitHub Actions runs them on every push.

## Tech stack

Python · Ultralytics YOLOv8 · PyTorch · OpenCV · Streamlit · pytest · GitHub Actions

## Project structure

```
road_defect_detection/
├── app/
│   ├── main.py              # Streamlit UI
│   ├── config/settings.py   # model path and confidence threshold
│   └── utils/detection.py   # inference, result parsing, drawing
├── assets/css/style.css
├── models/                  # put best.pt here (ignored by git)
├── tests/
└── requirements.txt
```
