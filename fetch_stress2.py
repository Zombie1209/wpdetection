import json, time, urllib.parse, urllib.request
from pathlib import Path
R = Path(__file__).resolve().parent
EXCL = {m["title"] for m in json.load(open(R/"stress_test/meta.json"))} | {m["title"] for m in json.load(open(R/"raw/neg/meta.json"))}
Q = {"gun": ["Desert Eagle pistol", "Walther PPK", "Ruger pistol", "Luger P08 pistol", "SIG Sauer pistol", "police officer pistol holster", "Browning pistol", "Taurus revolver"],
     "knife": ["bread knife", "paring knife", "steak knife", "machete", "dagger", "switchblade", "Opinel knife", "santoku knife"],
     "none": ["tennis racket", "walking cane", "trumpet", "guitar", "tripod camera", "bicycle pump", "tape measure", "paint roller", "hand saw", "garden trowel",
              "fishing rod", "flute", "desk lamp", "kettle", "shoe", "teapot", "wrench set", "sunglasses", "carrot", "baseball bat"]}
PER = {"gun": 3, "knife": 3, "none": 3}
UA = {"User-Agent": "weapon-detection-stress2/1.0"}
def get(u):
    for i in range(4):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=30).read()
        except Exception: time.sleep(10*(i+1))
meta = []
for cls, qs in Q.items():
    for q in qs:
        d = get("https://commons.wikimedia.org/w/api.php?" + urllib.parse.urlencode({"action":"query","format":"json","generator":"search","gsrsearch":q+" filetype:bitmap","gsrnamespace":6,"gsrlimit":12,"prop":"imageinfo","iiprop":"url|mime","iiurlwidth":960}))
        if not d: continue
        n = 0
        for p in sorted(json.loads(d).get("query",{}).get("pages",{}).values(), key=lambda x: x.get("index",0)):
            ii = (p.get("imageinfo") or [{}])[0]
            if ii.get("mime") not in ("image/jpeg","image/png") or p["title"] in EXCL: continue
            b = get(ii.get("thumburl") or ii["url"]); time.sleep(2.5)
            if b and len(b) > 5000:
                fn = f"{cls}__{q.replace(' ','_')}__{n}.jpg"; (R/"stress2/stress"/fn).write_bytes(b)
                meta.append({"file": fn, "truth": cls, "query": q, "title": p["title"]}); n += 1
            if n >= PER[cls]: break
        print(cls, q, n, flush=True)
json.dump(meta, open(R/"stress2/meta.json","w"), indent=1)
print("done", len(meta))
