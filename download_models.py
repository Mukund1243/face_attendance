#!/usr/bin/env python3
"""Download SCRFD-500M (buffalo_sc) into this project's models/ folder."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_PACK = "buffalo_sc"
DETECTOR_ONNX = ROOT / "models" / MODEL_PACK / "det_500m.onnx"


def main() -> None:
    try:
        from insightface.utils.storage import download
    except ImportError:
        print("Install dependencies first: pip install -r requirements.txt")
        sys.exit(1)

    print(f"Downloading {MODEL_PACK} into {ROOT / 'models'} …")
    path = download("models", MODEL_PACK, force=False, root=str(ROOT))
    print(f"Extracted to: {path}")

    if DETECTOR_ONNX.exists():
        print(f"Detector ready: {DETECTOR_ONNX}")
    else:
        print(f"Warning: expected {DETECTOR_ONNX} not found.")
        sys.exit(1)


if __name__ == "__main__":
    main()
