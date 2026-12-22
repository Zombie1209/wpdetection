"""Annotate a video with the detector (boxes, WEAPON DETECTED banner) and keep the original audio.
   python render_video.py demo/demo1.mp4 --weights weights/best_v2.pt --conf 0.4 --out demo/demo1_v2.mp4"""
import argparse, subprocess, time
from pathlib import Path
import cv2
from ultralytics import YOLO
ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("--weights", default="weights/best_v2.pt")
ap.add_argument("--conf", type=float, default=0.4); ap.add_argument("--out"); ap.add_argument("--width", type=int, default=1280)
ap.add_argument("--label", default="")
ap.add_argument("--imgsz", type=int, default=640)
a = ap.parse_args()
src = Path(a.video); out = Path(a.out or src.with_name(src.stem + "_det.mp4")); tmp = out.with_suffix(".tmp.mp4")
model = YOLO(a.weights)
cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
W0, H0 = int(cap.get(3)), int(cap.get(4)); W = min(a.width, W0); H = round(H0 * W / W0 / 2) * 2
vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
n = hits = 0; t0 = time.time(); total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
while True:
    ok, fr = cap.read()
    if not ok: break
    r = model.predict(fr, imgsz=a.imgsz, conf=a.conf, verbose=False, half=True)[0]
    img = r.plot(); img = cv2.resize(img, (W, H))
    if len(r.boxes):
        hits += 1
        cv2.rectangle(img, (0, 0), (W, 34), (0, 0, 200), -1)
        cv2.putText(img, f"WEAPON DETECTED ({len(r.boxes)})", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    if a.label: cv2.putText(img, a.label, (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    vw.write(img); n += 1
    if n % 300 == 0: print(f"{n}/{total} frames, {n/(time.time()-t0):.1f} fps", flush=True)
vw.release()
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp), "-i", str(src), "-map", "0:v", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(out)], check=True)
tmp.unlink()
print(f"done {out}: {n} frames, weapon flagged in {hits} ({100*hits/max(n,1):.0f}%), {time.time()-t0:.0f}s")
