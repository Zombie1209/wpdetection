"""Train YOLO11 on the merged dataset.

  python train.py --smoke           # ~1 min sanity run on 2% of the data
  python train.py --hours 2.5       # real run, capped by wall-clock time (LR schedule adapts to the cap)
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=2.5)
ap.add_argument("--epochs", type=int, default=100, help="upper bound; --hours usually stops training first")
ap.add_argument("--model", default=str(ROOT / "weights" / "yolo11s.pt"))
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--resume", action="store_true")
a = ap.parse_args()

if __name__ == "__main__":
    if a.resume:
        YOLO(str(ROOT / "runs" / "weapon-yolo11" / "weights" / "last.pt")).train(resume=True)
        raise SystemExit
    model = YOLO(a.model)
    kw = dict(data=str(ROOT / "data.yaml"), imgsz=640, batch=a.batch, workers=8, device=0, cache=False,
              project=str(ROOT / "runs"), name="weapon-yolo11-smoke" if a.smoke else "weapon-yolo11",
              exist_ok=True, patience=20, plots=True)
    if a.smoke:
        kw.update(epochs=1, fraction=0.02)
    else:
        kw.update(epochs=a.epochs, time=a.hours)
    model.train(**kw)
