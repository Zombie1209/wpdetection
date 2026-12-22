"""Download weapon-detection datasets from Hugging Face and merge them into one
YOLO dataset (classes: 0=gun, 1=knife), resized to <=640px, deduplicated.

Usage:  python prepare_data.py            # all sources, then split
        python prepare_data.py haris      # one source (resumable; pool.json is appended)
        python prepare_data.py split      # only (re)build train/val/test from the pool
"""
import hashlib, json, os, random, re, shutil, sys, threading, time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))
import cv2

RAW = ROOT / "raw"
POOL = ROOT / "pool"            # deduped, resized images + labels, before splitting
OUT = ROOT / "data"
MAXSIDE = 640
CLASSES = ["gun", "knife"]
BG_FRACTION = 0.15      # max share of empty-label (background) images in the final dataset
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VOC_MAP = {"knife": 1, "pistol": 0, "gun": 0, "handgun": 0, "firearm": 0, "revolver": 0}


def dhash(img, size=8):
    g = cv2.cvtColor(cv2.resize(img, (size + 1, size)), cv2.COLOR_BGR2GRAY)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return hashlib.md5(bits.tobytes()).hexdigest()


class Pool:
    def __init__(self):
        POOL.mkdir(exist_ok=True)
        (POOL / "images").mkdir(exist_ok=True)
        (POOL / "labels").mkdir(exist_ok=True)
        self.meta = POOL / "meta.json"
        self.m = json.loads(self.meta.read_text()) if self.meta.exists() else {"hashes": {}, "stats": {}}

    def add(self, source, name, img_path, label_lines):
        img = cv2.imread(str(img_path))
        if img is None:
            self.m["stats"].setdefault(source, {}).setdefault("unreadable", 0)
            self.m["stats"][source]["unreadable"] += 1
            return
        h = dhash(img)
        st = self.m["stats"].setdefault(source, {"added": 0, "dup": 0, "unreadable": 0, "boxes": [0, 0], "empty": 0})
        if h in self.m["hashes"]:
            st["dup"] += 1
            return
        self.m["hashes"][h] = source
        hh, ww = img.shape[:2]
        s = MAXSIDE / max(hh, ww)
        if s < 1:
            img = cv2.resize(img, (round(ww * s), round(hh * s)), interpolation=cv2.INTER_AREA)
        stem = f"{source}__{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}"
        cv2.imwrite(str(POOL / "images" / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (POOL / "labels" / f"{stem}.txt").write_text("\n".join(label_lines) + ("\n" if label_lines else ""))
        st["added"] += 1
        st["empty"] += not label_lines
        for l in label_lines:
            st["boxes"][int(l.split()[0])] += 1

    def save(self):
        self.meta.write_text(json.dumps(self.m))


def fetch(repo, patterns, workers=16):
    """List the needed subtree once (few API calls), then download via /resolve/ (not API-rate-limited)."""
    import fnmatch, requests
    from concurrent.futures import ThreadPoolExecutor
    from huggingface_hub import HfApi
    d = RAW / repo.replace("/", "__")
    prefixes = {(pt.split("*")[0] if "*" in pt else pt).rsplit("/", 1)[0] if "/" in (pt.split("*")[0] if "*" in pt else pt) else "" for pt in patterns}
    api, files = HfApi(), []
    for pre in prefixes:
        for attempt in range(10):
            try:
                files += [e.path for e in api.list_repo_tree(repo, path_in_repo=pre or None, repo_type="dataset", recursive=True)
                          if hasattr(e, "size")]
                break
            except Exception as e:
                print(f"list failed ({type(e).__name__}); retry", flush=True)
                time.sleep(20 * (attempt + 1))
    files = sorted({f for f in files if any(fnmatch.fnmatch(f, pt) for pt in patterns)})
    print(f"{repo}: {len(files)} files to fetch", flush=True)
    sess = requests.Session()
    from huggingface_hub import get_token
    tok = get_token()  # the user's existing HF login; raises the rate limit. Never printed.
    if tok:
        sess.headers["Authorization"] = f"Bearer {tok}"

    gate = threading.Lock()
    nxt = [time.time()]

    def pace(rate=11.0):  # global limiter, stays under HF's 5000 requests / 5 min (authenticated)
        with gate:
            now = time.time()
            wait = max(0.0, nxt[0] - now)
            nxt[0] = max(now, nxt[0]) + 1.0 / rate
        if wait:
            time.sleep(wait)

    def get(f):
        dst = d / f
        if dst.exists():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{requests.utils.quote(f)}"
        for attempt in range(8):
            try:
                pace()
                r = sess.get(url, timeout=60)
                if r.status_code == 200:
                    dst.write_bytes(r.content)
                    return
                time.sleep(20 if r.status_code == 429 else 2)
            except requests.RequestException:
                time.sleep(3)
        print("FAILED", f, flush=True)

    for _ in range(3):  # retry pass for anything that failed (network blips)
        missing = [f for f in files if not (d / f).exists()]
        if not missing:
            break
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(get, missing))
    still = [f for f in files if not (d / f).exists()]
    print(f"{repo}: {len(still)} files could not be downloaded", flush=True)
    return d


def voc_to_yolo(xml_path):
    r = ET.parse(xml_path).getroot()
    sz = r.find("size")
    W, H = float(sz.find("width").text), float(sz.find("height").text)
    lines = []
    for o in r.findall("object"):
        c = VOC_MAP.get(o.find("name").text.strip().lower())
        if c is None or W <= 0 or H <= 0:
            continue
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = max(0, min(x1, x2)), min(W, max(x1, x2))
        y1, y2 = max(0, min(y1, y2)), min(H, max(y1, y2))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{c} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
    return lines


def voc_source(pool, source, repo, patterns, xml_filter=lambda p: True):
    d = fetch(repo, patterns)
    imgs = {}
    for p in d.rglob("*"):
        if p.suffix.lower() in IMG_EXT:
            imgs.setdefault(p.stem, []).append(p)
    for x in sorted(d.rglob("*.xml")):
        if not xml_filter(x):
            continue
        cands = imgs.get(x.stem, [])
        # prefer an image in the same part_N folder
        part = next((q for q in x.parts if q.startswith("part_")), None)
        cands = [c for c in cands if part is None or part in c.parts] or cands
        if not cands:
            continue
        lines = voc_to_yolo(x)
        if lines:
            pool.add(source, f"{x.stem}", cands[0], lines)
    shutil.rmtree(d, ignore_errors=True)


def src_haris(pool):
    d = fetch("Turki-Alshuaibi/haris-weapon-detection-dataset-curated", ["*/images/*", "*/labels/*", "data.yaml"])
    for split in ("train", "val", "valid", "test"):
        for ip in sorted((d / split / "images").glob("*")) if (d / split / "images").exists() else []:
            if ip.suffix.lower() not in IMG_EXT:
                continue
            lp = d / split / "labels" / (ip.stem + ".txt")
            if not lp.exists():  # missing label file != empty label file; never turn it into a background image
                pool.m["stats"].setdefault("haris", {}).setdefault("skipped_no_label", 0)
                pool.m["stats"]["haris"]["skipped_no_label"] += 1
                continue
            lines = [l.strip() for l in lp.read_text().splitlines() if l.strip()]
            lines = [l for l in lines if l.split()[0] in ("0", "1")]  # data.yaml: 0=gun 1=knife
            pool.add("haris", ip.stem, ip, lines)
    shutil.rmtree(d, ignore_errors=True)


def src_knife(pool):
    voc_source(pool, "shknife", "shravya11/weapon-detection-dataset", ["Knife_detection/*"])


def src_pistol(pool):
    voc_source(pool, "shpistol", "shravya11/weapon-detection-dataset", ["Pistol detection/*"])


def src_sohas(pool):
    voc_source(pool, "sohas", "shravya11/weapon-detection-dataset",
               ["Weapons and similar handled objects/*/Sohas_weapon-Detection/*"])


def src_simknife(pool):
    d = fetch("Simuletic/cctv-knife-detection-dataset", ["Knife_Dataset/*"])
    for ip in sorted((d / "Knife_Dataset" / "images").glob("*")):
        lp = d / "Knife_Dataset" / "labels" / (ip.stem + ".txt")
        lines = []
        if lp.exists():
            for l in lp.read_text().splitlines():
                p = l.split()
                if p and p[0] == "1":  # 0=person (dropped), 1=knife
                    lines.append("1 " + " ".join(p[1:5]))
        pool.add("simknife", ip.stem, ip, lines)
    shutil.rmtree(d, ignore_errors=True)


SOURCES = {"haris": src_haris, "knife": src_knife, "pistol": src_pistol, "sohas": src_sohas, "simknife": src_simknife}


def split(seed=0, val=0.05, test=0.05):
    meta = json.loads((POOL / "meta.json").read_text())
    names = sorted(p.stem for p in (POOL / "images").glob("*.jpg"))
    # Background (empty-label) images are useful hard negatives (phones, wallets, normal video) but too many
    # lower recall: drop ambiguous generic empties, then cap backgrounds at ~15% of the final set.
    empty = [s for s in names if (POOL / "labels" / f"{s}.txt").stat().st_size == 0]
    pos = len(names) - len(empty)
    ambiguous = {s for s in empty if "__ds_5__img" in s}
    keepable = [s for s in empty if s not in ambiguous]
    random.Random(seed + 1).shuffle(keepable)
    max_bg = int(pos * BG_FRACTION / (1 - BG_FRACTION))
    drop = ambiguous | set(keepable[max_bg:])
    names = [s for s in names if s not in drop]
    print(f"positives {pos}, backgrounds kept {len(empty) - len(drop)} of {len(empty)} (dropped {len(drop)})")
    random.Random(seed).shuffle(names)
    n = len(names)
    cuts = {"test": names[: int(n * test)], "val": names[int(n * test): int(n * (test + val))],
            "train": names[int(n * (test + val)):]}
    if OUT.exists():
        shutil.rmtree(OUT)
    for sp, items in cuts.items():
        (OUT / sp / "images").mkdir(parents=True)
        (OUT / sp / "labels").mkdir(parents=True)
        for s in items:
            os.link(POOL / "images" / f"{s}.jpg", OUT / sp / "images" / f"{s}.jpg")
            os.link(POOL / "labels" / f"{s}.txt", OUT / sp / "labels" / f"{s}.txt")
    (ROOT / "data.yaml").write_text(
        f"path: {OUT}\ntrain: train/images\nval: val/images\ntest: test/images\nnc: {len(CLASSES)}\nnames: {CLASSES}\n")
    print({k: len(v) for k, v in cuts.items()})
    print(json.dumps(meta["stats"], indent=1))


if __name__ == "__main__":
    args = sys.argv[1:] or list(SOURCES) + ["split"]
    pool = Pool()
    for a in args:
        if a == "split":
            pool.save()
            split()
        else:
            print("==", a, flush=True)
            SOURCES[a](pool)
            pool.save()
            print(pool.m["stats"].get({"knife": "shknife", "pistol": "shpistol"}.get(a, a)), flush=True)
