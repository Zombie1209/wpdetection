"""Compare v1 and v2 on (a) the original held-out test split, (b) the 87-photo stress set (never used for training)."""
import json, sys
from pathlib import Path
from ultralytics import YOLO
ROOT = Path(__file__).resolve().parent
S = ROOT / "stress_test"
meta = [r for r in json.load(open(S / "meta.json")) if "revolver_handgun__0" not in r["file"] and "revolver_handgun__1" not in r["file"]]
W = {"v1": ROOT / "weights" / "best_v1.pt", "v2": ROOT / "runs" / "v2" / "weights" / "best.pt"}
out = {}
for k, w in W.items():
    m = YOLO(str(w))
    v = m.val(data=str(ROOT / "data_v2.yaml"), split="test", imgsz=640, batch=32, plots=False, verbose=False, project=str(ROOT / "runs"), name=f"cmp-{k}", exist_ok=True)
    r = {"test": {"P": v.box.mp, "R": v.box.mr, "mAP50": v.box.map50, "mAP50-95": v.box.map,
                  "per_class_R": dict(zip(m.names.values(), [float(x) for x in v.box.r])),
                  "per_class_mAP50": dict(zip(m.names.values(), [float(x) for x in v.box.ap50]))}}
    dets = {}
    for x in meta:
        res = m.predict(str(S / "stress" / x["file"]), imgsz=640, conf=0.10, verbose=False)[0]
        dets[x["file"]] = [(m.names[int(c)], float(p)) for c, p in zip(res.boxes.cls, res.boxes.conf)]
    for th in (0.35, 0.5):
        g = [x for x in meta if x["truth"] == "gun"]; kn = [x for x in meta if x["truth"] == "knife"]; n = [x for x in meta if x["truth"] == "none"]
        r[f"stress@{th}"] = {"gun": f"{sum(any(c=='gun' and p>=th for c,p in dets[x['file']]) for x in g)}/{len(g)}",
                             "knife": f"{sum(any(c=='knife' and p>=th for c,p in dets[x['file']]) for x in kn)}/{len(kn)}",
                             "false_alarms": f"{sum(any(p>=th for c,p in dets[x['file']]) for x in n)}/{len(n)}"}
    out[k] = r
json.dump(out, open(ROOT / "compare_v2.json", "w"), indent=1)
print(json.dumps(out, indent=1))
