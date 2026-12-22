"""Evaluate best.pt on the held-out test split and write RESULTS.md."""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
best = ROOT / "runs" / "weapon-yolo11" / "weights" / "best.pt"

if __name__ == "__main__":
    m = YOLO(str(best))
    r = m.val(data=str(ROOT / "data.yaml"), split="test", imgsz=640, batch=32, device=0,
              project=str(ROOT / "runs"), name="test-eval", exist_ok=True, plots=True)
    rows = ["| class | precision | recall | mAP50 | mAP50-95 |", "|---|---|---|---|---|"]
    rows.append(f"| all | {r.box.mp:.3f} | {r.box.mr:.3f} | {r.box.map50:.3f} | {r.box.map:.3f} |")
    for i, name in r.names.items():
        p, rc, m50, m5095 = r.box.class_result(i)
        rows.append(f"| {name} | {p:.3f} | {rc:.3f} | {m50:.3f} | {m5095:.3f} |")
    n_test = len(list((ROOT / "data" / "test" / "images").glob("*")))
    (ROOT / "RESULTS.md").write_text(
        f"# Test-set results (held-out split, {n_test} images)\n\nweights: `{best.relative_to(ROOT)}`\n\n"
        + "\n".join(rows) + "\n")
    print("\n".join(rows))
