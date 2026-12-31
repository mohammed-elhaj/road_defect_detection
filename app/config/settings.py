"""Settings for the road defect detection app."""
import os

# Path to the trained YOLOv8 weights (not stored in git; see README)
MODEL_PATH = os.getenv("MODEL_PATH", "models/best.pt")

# Detections below this confidence are not shown
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.25"))
