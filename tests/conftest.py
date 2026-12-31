"""Make app/ importable and stand in for heavy packages when they're missing.

The detection logic is tested with fake YOLO results, so CI doesn't need to
install PyTorch or download model weights. If ultralytics or OpenCV are
installed, the real packages are used.
"""
import importlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))

for name in ("ultralytics", "cv2"):
    try:
        importlib.import_module(name)
    except ImportError:
        stub = types.ModuleType(name)
        if name == "ultralytics":
            stub.YOLO = lambda *args, **kwargs: None
        sys.modules[name] = stub
