"""Download hard-negative photos (no weapons: gun/knife-shaped everyday objects) from Wikimedia Commons.
Queries deliberately avoid anything that could contain a knife or gun (no cutlery sets, no toy guns).
Skips every title used in the stress test so that test stays independent."""
import json, time, urllib.parse, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "raw" / "neg"
EXCL = {m["title"] for m in json.load(open(ROOT / "stress_test" / "meta.json"))}
QUERIES = ["cordless drill", "power drill tool", "screwdriver tool", "hammer tool", "adjustable wrench", "pliers tool",
 "flashlight torch", "hair dryer", "computer mouse", "television remote control", "man holding smartphone", "woman holding phone",
 "hand holding smartphone", "stapler office", "closed umbrella", "man holding umbrella", "potato vegetable", "banana fruit",
 "carrot vegetable", "cucumber vegetable", "wooden spoon", "ladle kitchen", "bottle in hand", "microphone singer", "camera photographer",
 "paintbrush", "toothbrush", "ballpoint pen", "soldering iron", "garden hose nozzle", "hot glue gun craft", "selfie stick",
 "walkie talkie radio", "calculator hand", "wallet in hand", "man holding wallet", "baguette bread", "rolling pin", "hand holding tool",
 "person holding object", "man with drill", "woman with hair dryer", "child holding toy", "razor electric shaver", "stapler hand"]
UA = {"User-Agent": "weapon-detection-negatives/1.0"}
def get(url):
    for i in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30).read()
        except Exception:
            time.sleep(15 * (i + 1))
import os
T0 = time.time()
meta = json.load(open(OUT / 'meta.json')) if (OUT / 'meta.json').exists() else []
HAVE = {m['title'] for m in meta}
for q in QUERIES:
    if time.time() - T0 > 4200: break
    api = "https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action": "query", "format": "json", "generator": "search",
        "gsrsearch": q + " filetype:bitmap", "gsrnamespace": 6, "gsrlimit": 30, "prop": "imageinfo", "iiprop": "url|mime", "iiurlwidth": 960})
    d = get(api)
    if not d: continue
    n = sum(1 for m in meta if m["query"] == q)
    for p in sorted(json.loads(d).get("query", {}).get("pages", {}).values(), key=lambda x: x.get("index", 0)):
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") not in ("image/jpeg", "image/png") or p["title"] in EXCL or p["title"] in HAVE: continue
        b = get(ii.get("thumburl") or ii["url"]); time.sleep(2.5)
        if b and len(b) > 5000:
            fn = f"neg_{len(meta):04d}.jpg"; (OUT / fn).write_bytes(b)
            meta.append({"file": fn, "query": q, "title": p["title"], "page": ii.get("descriptionurl")}); n += 1
        if n >= 20: break
    print(q, n, flush=True)
    json.dump(meta, open(OUT / "meta.json", "w"), indent=1)
print("done", len(meta))
