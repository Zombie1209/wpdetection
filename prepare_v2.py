"""Build data_v2/ = the existing train/val/test (unchanged, hard-linked) + extra TRAIN-only images:
  fcakyon/gun-object-detection (Roboflow, CC BY 4.0; pistol+rifle -> gun, knife -> knife; grenade images skipped)
  PranomVignesh/HandGuns       (Roboflow 'Pistols', CC BY 4.0; 224 px; capped)
  raw/neg                      (Wikimedia hard negatives, no weapons; empty labels)
New images are deduplicated (dHash) against everything already in the old pool, the old test/val splits and the
stress-test photos, so nothing from val/test/stress leaks into training.
"""
import json, os, random, shutil, zipfile
from pathlib import Path
import cv2
import prepare_data as P

ROOT = P.ROOT
OUT = ROOT / "data_v2"
HG_CAP = 2500
seen = set(json.loads((P.POOL / "meta.json").read_text())["hashes"])
for f in (ROOT / "stress_test" / "stress").glob("*.jpg"):
    im = cv2.imread(str(f))
    if im is not None:
        seen.add(P.dhash(im))
stats = {}

def add(src, name, img, lines):
    st = stats.setdefault(src, {"added": 0, "dup": 0, "boxes": [0, 0], "empty": 0})
    h = P.dhash(img)
    if h in seen:
        st["dup"] += 1
        return
    seen.add(h)
    hh, ww = img.shape[:2]
    s = P.MAXSIDE / max(hh, ww)
    if s < 1:
        img = cv2.resize(img, (round(ww * s), round(hh * s)), interpolation=cv2.INTER_AREA)
    stem = f"{src}__{name}"
    cv2.imwrite(str(OUT / "train/images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (OUT / "train/labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    st["added"] += 1
    st["empty"] += not lines
    for l in lines:
        st["boxes"][int(l.split()[0])] += 1

if OUT.exists():
    shutil.rmtree(OUT)
for sp in ("train", "val", "test"):
    for k in ("images", "labels"):
        (OUT / sp / k).mkdir(parents=True)
        for f in (P.OUT / sp / k).iterdir():
            os.link(f, OUT / sp / k / f.name)

# --- fcakyon (COCO json inside zips)
d = ROOT / "raw" / "fcakyon__gun-object-detection" / "data"
for z in ("train", "valid"):
    jd = d / z
    if not jd.exists():
        zipfile.ZipFile(d / f"{z}.zip").extractall(jd)
    c = json.load(open(jd / "_annotations.coco.json"))
    cat = {x["id"]: x["name"] for x in c["categories"]}
    anns = {}
    for a in c["annotations"]:
        anns.setdefault(a["image_id"], []).append(a)
    for im in c["images"]:
        A = anns.get(im["id"], [])
        names = {cat[a["category_id"]] for a in A}
        if not A or "grenade" in names:
            continue
        W, H = im["width"], im["height"]
        lines = []
        for a in A:
            cl = {"pistol": 0, "rifle": 0, "knife": 1}[cat[a["category_id"]]]
            x, y, w, h = a["bbox"]
            if w < 2 or h < 2:
                continue
            lines.append(f"{cl} {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}")
        img = cv2.imread(str(jd / im["file_name"]))
        if img is not None and lines:
            add("fcakyon", Path(im["file_name"]).stem[:60], img, lines)

# --- HandGuns (YOLO txt, single class gun)
hg = ROOT / "raw" / "PranomVignesh__HandGuns"
items = [p for p in sorted(hg.glob("*/images/*")) if p.suffix.lower() in P.IMG_EXT]
random.Random(0).shuffle(items)
n = 0
for ip in items:
    if n >= HG_CAP:
        break
    lp = ip.parent.parent / "labels" / (ip.stem + ".txt")
    if not lp.exists():
        continue
    lines = [f"0 {' '.join(l.split()[1:5])}" for l in lp.read_text().splitlines() if len(l.split()) >= 5]
    img = cv2.imread(str(ip))
    if lines and img is not None:
        before = stats.get("handguns", {}).get("added", 0)
        add("handguns", ip.stem[:60], img, lines)
        n += stats["handguns"]["added"] - before

# --- hard negatives
nd = ROOT / "raw" / "neg"
for f in sorted(nd.glob("neg_*.jpg")):
    img = cv2.imread(str(f))
    if img is not None:
        add("neg", f.stem, img, [])

(ROOT / "data_v2.yaml").write_text(f"path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: 2\nnames: ['gun', 'knife']\n")
print(json.dumps(stats, indent=1))
for sp in ("train", "val", "test"):
    print(sp, len(list((OUT / sp / "images").iterdir())))
