"""Download the background-removal model into the models folder (run this once, then commit the file).

The app uses any model file found in the models folder instead of downloading it, which removes the
long wait the first time a fresh server starts.

    python tools/get_model.py
"""
import os
from pathlib import Path

target = Path(__file__).resolve().parent.parent / "models"
target.mkdir(exist_ok=True)
os.environ["U2NET_HOME"] = str(target)          # tell rembg to keep its models here

from rembg import new_session                    # imported after the variable is set

new_session("silueta")                           # downloads silueta.onnx (about 43 MB) the first time
print("Saved:", ", ".join(sorted(p.name for p in target.rglob("*.onnx"))))
