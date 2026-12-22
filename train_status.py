#!/usr/bin/env python3
"""Training status every N minutes: epoch, progress, latest metrics, time left, system load.
Always prints + appends to status_<name>.log.  Optional destinations (only used if configured via environment):
  NTFY_TOPIC=<secret-topic>             push to the ntfy app/web (https://ntfy.sh/<topic>; anyone who knows the topic can read it)
  SMTP_USER / SMTP_PASS / MAIL_TO       email via Gmail SMTP (SMTP_PASS = a Gmail *app password*, never the real password)
Usage: python train_status.py --pid <training pid> --name v3 --hours 2.0 [--every 15] [--once]"""
import argparse, csv, os, re, smtplib, subprocess, sys, time, urllib.request
from email.message import EmailMessage
from pathlib import Path

R = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--pid", type=int, required=True); ap.add_argument("--name", default="v3")
ap.add_argument("--hours", type=float, default=2.0, help="the --hours cap given to the training"); ap.add_argument("--every", type=float, default=15)
ap.add_argument("--once", action="store_true"); a = ap.parse_args()

def alive(pid):
    try: os.kill(pid, 0); return True
    except OSError: return False

def etimes(pid):
    r = subprocess.run(["ps", "-o", "etimes=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return int(r) if r else None

def fmt(s): s = int(max(0, s)); return f"{s//3600}h{(s%3600)//60:02d}m"

def build(final=False):
    lines = [f"[{time.strftime('%H:%M')}] training {a.name}: " + ("FINISHED" if final else "running")]
    log = R / f"train_{a.name}.log"
    if log.exists():
        tail = log.read_bytes()[-6000:].decode(errors="ignore").replace("\r", "\n")
        m = re.findall(r"\s(\d+)/(\d+)\s+[\d.]+G\s.*?(\d+)%.*?(\d+:\d+(?::\d+)?)<(\d+:\d+(?::\d+)?)", tail)
        if m:
            ep, tot, pct, el, left = m[-1]
            lines.append(f"epoch {ep}/{tot}, {pct}% of this epoch, ~{left} left in it")
    csvp = R / "runs" / a.name / "results.csv"
    if csvp.exists():
        rows = list(csv.DictReader(open(csvp)))
        if rows:
            rows = [{k.strip(): v for k, v in r.items()} for r in rows]
            l = rows[-1]; best = max(rows, key=lambda r: float(r["metrics/mAP50-95(B)"]))
            lines.append(f"done {len(rows)} epochs | last val mAP50 {float(l['metrics/mAP50(B)']):.3f}, mAP50-95 {float(l['metrics/mAP50-95(B)']):.3f}, "
                         f"P {float(l['metrics/precision(B)']):.3f}, R {float(l['metrics/recall(B)']):.3f} | best epoch {best['epoch']} mAP50-95 {float(best['metrics/mAP50-95(B)']):.3f}")
    e = etimes(a.pid)
    if e is not None: lines.append(f"elapsed {fmt(e)} of {a.hours:g}h cap; about {fmt(a.hours*3600 - e)} left at most")
    try:
        mem = {k: int(v.split()[0]) // 1024 for k, v in (l.split(":") for l in open("/proc/meminfo")) if k in ("MemTotal", "MemAvailable")}
        lines.append(f"load {os.getloadavg()[0]:.1f} | RAM free {mem['MemAvailable']}/{mem['MemTotal']} MB")
    except Exception: pass
    return "\n".join(lines)

def send(text):
    print(text, flush=True)
    with open(R / f"status_{a.name}.log", "a") as f: f.write(text + "\n---\n")
    topic = os.environ.get("NTFY_TOPIC")
    if topic:
        try: urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=text.encode(), headers={"Title": f"training {a.name}"}), timeout=20)
        except Exception as ex: print("ntfy failed:", ex, file=sys.stderr)
    u, p, to = os.environ.get("SMTP_USER"), os.environ.get("SMTP_PASS"), os.environ.get("MAIL_TO")
    if u and p and to:
        try:
            msg = EmailMessage(); msg["Subject"] = f"training {a.name} status"; msg["From"] = u; msg["To"] = to; msg.set_content(text)
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as s: s.login(u, p); s.send_message(msg)
        except Exception as ex: print("email failed:", ex, file=sys.stderr)

if a.once: send(build(final=not alive(a.pid))); sys.exit()
while alive(a.pid):
    send(build())
    for _ in range(int(a.every * 60 / 10)):
        if not alive(a.pid): break
        time.sleep(10)
send(build(final=True))
