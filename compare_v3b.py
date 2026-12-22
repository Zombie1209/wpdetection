"""v1 / v2 / v3 at inference sizes 640 and 960: test split, stress sets #1 and #2, and flagged-% on the two demo videos."""
import cv2, json
from pathlib import Path
from ultralytics import YOLO
R = Path(__file__).resolve().parent
W = {"v1": "weights/best_v1.pt", "v2": "weights/best_v2.pt", "v3": "weights/best_v3.pt"}
s1 = [r for r in json.load(open(R/"stress_test/meta.json")) if "revolver_handgun__0" not in r["file"] and "revolver_handgun__1" not in r["file"]]
s2 = json.load(open(R/"stress2/meta.json"))
VIDS = [("demo1", R/"demo/demo1.mp4", 300), ("demo2", R/"demo/demo2.mp4", 300)] + [(q.stem, q, 150) for q in sorted((R/"demo/extra").glob("*.webm"))]
frames = []
def sample(path, k):
    """sequential read (seeking in long 1080p webm is very slow); keep ~k evenly spaced frames, downscaled to 1280 wide"""
    cap = cv2.VideoCapture(str(path)); n = int(cap.get(7)) or 1; step = max(1, n // k); i = 0; res = []
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                if f.shape[1] > 1280: f = cv2.resize(f, (1280, int(f.shape[0] * 1280 / f.shape[1])))
                res.append(f)
        i += 1
    return res
for v, path, k in VIDS:
    for f in sample(path, k): frames.append((v, f))
    print("loaded", v, len([1 for vv, _ in frames if vv == v]), "frames", flush=True)
SIZES = {"v1": (960,), "v2": (960,), "v3": (960, 640)}
out = {}
for k, w in W.items():
    m = YOLO(str(R/w))
    for sz in SIZES[k]:
        v = m.val(data=str(R/"data_v2.yaml"), split="test", imgsz=sz, batch=16, plots=False, verbose=False, project=str(R/"runs"), name=f"c3-{k}-{sz}", exist_ok=True)
        r = {"test": {"R": round(v.box.mr, 3), "mAP50": round(v.box.map50, 3), "mAP50-95": round(v.box.map, 3),
                      "gunR": round(float(v.box.r[0]), 3), "knifeR": round(float(v.box.r[1]), 3)}}
        for name, meta, d in (("s1", s1, "stress_test/stress"), ("s2", s2, "stress2/stress")):
            det = {x["file"]: [(m.names[int(c)], float(p)) for c, p in zip(*[(q.boxes.cls, q.boxes.conf) for q in [m.predict(str(R/d/x["file"]), imgsz=sz, conf=0.1, verbose=False)[0]]][0])] for x in meta}
            for th in (0.35, 0.5):
                g = [x for x in meta if x["truth"] == "gun"]; kn = [x for x in meta if x["truth"] == "knife"]; nn = [x for x in meta if x["truth"] == "none"]
                r[f"{name}@{th}"] = {"gun": f"{sum(any(c=='gun' and p>=th for c,p in det[x['file']]) for x in g)}/{len(g)}",
                                     "knife": f"{sum(any(c=='knife' and p>=th for c,p in det[x['file']]) for x in kn)}/{len(kn)}",
                                     "FA": f"{sum(any(p>=th for c,p in det[x['file']]) for x in nn)}/{len(nn)}"}
        fl = {}
        for vid in [v for v, _, _ in VIDS]:
            fs = [f for vv, f in frames if vv == vid]; ds = [m.predict(f, imgsz=sz, conf=0.1, verbose=False, half=True)[0].boxes.conf.tolist() for f in fs]
            for th in (0.25, 0.35, 0.5): fl[f"{vid}@{th}"] = f"{100*sum(any(p>=th for p in d) for d in ds)//len(ds)}%"
        r["demo_flagged"] = fl
        out[f"{k}@{sz}"] = r; print(k, sz, json.dumps(r), flush=True)
json.dump(out, open(R/"compare_v3.json", "w"), indent=1); print("DONE", flush=True)
