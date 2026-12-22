"""Fine-tune v1 (weights/best_v1.pt) on data_v2 (old data + extra gun/knife images + hard negatives).
Low LR so it adapts instead of forgetting.   python train_v2.py --hours 2.5 [--imgsz 640]"""
import argparse
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=2.5)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--name", default="v2")
ap.add_argument("--init", default="weights/best_v1.pt")
ap.add_argument("--scale", type=float, default=0.5)
a = ap.parse_args()
if __name__ == "__main__":
    YOLO(str(ROOT / a.init)).train(
        data=str(ROOT / "data_v2.yaml"), epochs=a.epochs, time=a.hours, imgsz=a.imgsz, batch=a.batch, workers=8, device=0,
        optimizer="AdamW", lr0=0.0005, lrf=0.1, cos_lr=True, warmup_epochs=1, close_mosaic=2, scale=a.scale, patience=10,
        project=str(ROOT / "runs"), name=a.name, exist_ok=True, plots=True)
