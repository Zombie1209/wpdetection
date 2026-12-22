"""Live webcam detection.  python webcam.py [weights] [camera_index]   (press q to quit)"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
weights = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "weights" / "best.pt")
cam = int(sys.argv[2]) if len(sys.argv) > 2 else 0

model = YOLO(weights)
cap = cv2.VideoCapture(cam)
if not cap.isOpened():
    raise SystemExit("Could not open camera")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    res = model(frame, conf=0.35, imgsz=640, verbose=False)[0]
    cv2.imshow("weapon-yolo11", res.plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
