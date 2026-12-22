"""Weapon detector launcher: pick a video source from a small menu, see detections live.

Sources : webcam / laptop screen streamed over the network (OBS or ffmpeg) / this computer's screen / video file
Output  : a desktop window, or a browser page (MJPEG) -- the browser page works over SSH / Tailscale.

  python detector_app.py                       # interactive menu
  python detector_app.py --source net --out browser          # no menu
  python detector_app.py --source cam:0 --weights path/to/best.pt
"""
import argparse
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

HERE = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
SYSTEM = platform.system()
SHOW_W = 960  # annotated frames are downscaled to this width for display/streaming
NET_PORT = 5000
WEB_PORT = 8080


# ----------------------------------------------------------------------------- sources
class ScreenGrab:
    """Captures this computer's screen with mss."""

    @staticmethod
    def monitors():
        import mss
        with mss.mss() as s:
            return s.monitors[1:]  # [0] is "all screens combined"

    def __init__(self, monitor=1):
        import mss
        self.sct = mss.mss()
        self.mon = self.sct.monitors[min(max(monitor, 1), len(self.sct.monitors) - 1)]

    def read(self):
        return True, cv2.cvtColor(__import__("numpy").asarray(self.sct.grab(self.mon)), cv2.COLOR_BGRA2BGR)

    def release(self):
        self.sct.close()


class Latest:
    """Reads a live source in a thread and always hands out the newest frame (no growing lag)."""

    def __init__(self, src):
        self.src, self.frame, self.idx, self.alive = src, None, 0, True
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while self.alive:
            ok, f = self.src.read()
            if not ok:
                time.sleep(0.05)
                continue
            self.frame, self.idx = f, self.idx + 1

    def release(self):
        self.alive = False
        time.sleep(0.1)
        self.src.release()


def probe_cameras(max_idx=6):
    found = []
    for i in range(max_idx):
        if SYSTEM == "Linux" and not os.path.exists(f"/dev/video{i}"):
            continue
        backend = {"Linux": cv2.CAP_V4L2, "Windows": cv2.CAP_DSHOW}.get(SYSTEM, cv2.CAP_ANY)
        cap = cv2.VideoCapture(i, backend)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            found.append(i)
    return found


def my_ip():
    try:
        ip = subprocess.run(["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=3).stdout.split()
        if ip:
            return ip[0]
    except Exception:
        pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def print_stream_help(port):
    ip = my_ip()
    url = f"udp://{ip}:{port}?pkt_size=1316"
    enc = "-c:v libx264 -preset ultrafast -tune zerolatency -pix_fmt yuv420p -g 30 -f mpegts"
    print(f"""
  Send your laptop screen to this machine ({ip}), port {port}. Start the sender within ~30 s of pressing Enter.

  Option A - OBS (any OS):  Settings > Output > Output Mode: Advanced > Recording tab >
      Type: Custom Output (FFmpeg) > Output Type: Output to URL
      File path or URL: {url}      Container format: mpegts      Video encoder: libx264
      then Start Recording.  (Add a 'Display Capture' source in OBS first.)

  Option B - ffmpeg on the laptop:
      Windows : ffmpeg -f gdigrab -framerate 15 -i desktop -vf scale=1280:-2 {enc} "{url}"
      Linux   : ffmpeg -f x11grab -framerate 15 -i :0.0 -vf scale=1280:-2 {enc} "{url}"
      macOS   : ffmpeg -f avfoundation -framerate 15 -i "1" -vf scale=1280:-2 {enc} "{url}"
""")


def open_source(spec, args):
    """spec: cam:N | net | url | screen | file. Returns an object with read()/release()."""
    if spec.startswith("cam:"):
        i = int(spec[4:])
        backend = {"Linux": cv2.CAP_V4L2, "Windows": cv2.CAP_DSHOW}.get(SYSTEM, cv2.CAP_ANY)
        cap = cv2.VideoCapture(i, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return Latest(cap) if cap.isOpened() else None
    if spec == "net":
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "fflags;nobuffer|flags;low_delay")
        cap = cv2.VideoCapture(f"udp://0.0.0.0:{args.port}?fifo_size=5000000&overrun_nonfatal=1", cv2.CAP_FFMPEG)
        return Latest(cap) if cap.isOpened() else None
    if spec == "url":
        cap = cv2.VideoCapture(args.url, cv2.CAP_FFMPEG)
        return Latest(cap) if cap.isOpened() else None
    if spec == "screen":
        return Latest(ScreenGrab(args.monitor))
    if spec == "file":
        cap = cv2.VideoCapture(args.file)
        return cap if cap.isOpened() else None  # files are read frame by frame, nothing skipped
    return None


# ----------------------------------------------------------------------------- output
class Web:
    """Serves the annotated stream as MJPEG: open http://<ip>:8080 in any browser."""
    jpg = None

    class H(BaseHTTPRequestHandler):
        def end_headers(self):
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            super().end_headers()

        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path.startswith("/snap"):
                if Web.jpg is None:
                    self.send_error(503)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.end_headers()
                self.wfile.write(Web.jpg)
            elif self.path.startswith("/stream"):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = None
                try:
                    while True:
                        j = Web.jpg
                        if j is not None and j is not last:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(j) + j + b"\r\n")
                            last = j
                        else:
                            time.sleep(0.01)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
            else:
                body = (b"<html><body style='margin:0;background:#111;display:flex;justify-content:center;align-items:center;height:100vh'>"
                        b"<img src='/stream' style='max-width:70vw;max-height:92vh;object-fit:contain'></body></html>")
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(body)

    @classmethod
    def start(cls, port, host="127.0.0.1"):
        cls.jpg = None
        srv = ThreadingHTTPServer((host, port), cls.H)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


def can_show_window():
    return SYSTEM != "Linux" or bool(os.environ.get("DISPLAY"))


# ----------------------------------------------------------------------------- main loop
def find_weights(arg):
    cands = [arg] if arg else [HERE / "runs" / "weapon-yolo11" / "weights" / "best.pt", HERE / "weights" / "best.pt", HERE / "best.pt"]
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    sys.exit("No weights found. Pass --weights path/to/best.pt (or put best.pt next to this program).")


def run(src, model, args, out):
    live = isinstance(src, Latest)
    srv = Web.start(args.web_port, args.web_host) if out == "browser" else None
    if srv:
        host = my_ip() if args.web_host == "0.0.0.0" else args.web_host
        if args.web_host not in ("127.0.0.1", "localhost", "::1"):
            print("  Network sharing enabled: anyone who can reach this address can view the stream.")
        print(f"\n  Open in a browser:  http://{host}:{args.web_port}    (Ctrl+C to stop)\n")
    else:
        cv2.namedWindow("weapon detector", cv2.WINDOW_NORMAL)  # resizable: drag it to another monitor / resize freely
        cv2.resizeWindow("weapon detector", 1000, 562)
        print("  Detection window opened (drag/resize it). Press q in it to stop.")
    last, n, t0, fps = -1, 0, time.time(), 0.0
    rt = (not live) and getattr(args, "source_kind", None) == "file"   # real-time playback of video files
    vfps = (src.get(cv2.CAP_PROP_FPS) or 30) if rt else 30
    pos, t_play = 0, time.time()
    try:
        while True:
            if live:
                if src.frame is None or src.idx == last:
                    time.sleep(0.003)
                    continue
                frame, last = src.frame, src.idx
            else:
                if rt:  # keep wall-clock speed: skip frames when inference is slower than the video, wait when faster
                    due = int((time.time() - t_play) * vfps)
                    while pos < due - 1 and src.grab():
                        pos += 1
                    if pos > due + 1:
                        time.sleep((pos - due) / vfps)
                ok, frame = src.read()
                pos += 1
                if not ok:
                    if getattr(args, "loop", False) and getattr(args, "source_kind", None) == "file" and n:
                        src.set(cv2.CAP_PROP_POS_FRAMES, 0)  # replay the video until stopped
                        pos, t_play = 0, time.time()
                        continue
                    break
            res = model.predict(frame, imgsz=args.imgsz, conf=args.conf, verbose=False, half=args.half)[0]
            img = res.plot()
            if img.shape[1] > SHOW_W:
                img = cv2.resize(img, (SHOW_W, int(img.shape[0] * SHOW_W / img.shape[1])))
            if len(res.boxes):
                cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 200), -1)
                cv2.putText(img, f"WEAPON DETECTED ({len(res.boxes)})", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            n += 1
            if n % 10 == 0:
                fps, t0 = 10 / (time.time() - t0), time.time()
            cv2.putText(img, f"{fps:.1f} FPS", (img.shape[1] - 120, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            if srv:
                Web.jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            else:
                cv2.imshow("weapon detector", img)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and n >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        src.release()
        if srv:
            srv.shutdown()
            srv.server_close()
            Web.jpg = None
        else:
            cv2.destroyAllWindows()
    print(f"  stopped after {n} frames")


def ask(prompt, valid):
    while True:
        v = input(prompt).strip().lower()
        if v in valid:
            return v
        print("  ?")


def menu(args, model):
    while True:
        print("\n==== Weapon detector ====")
        cams = probe_cameras()
        opts = {}
        for i in cams:
            opts[str(len(opts) + 1)] = (f"Webcam {i}", f"cam:{i}")
        opts[str(len(opts) + 1)] = ("Laptop screen over the network (OBS / ffmpeg stream)", "net")
        opts[str(len(opts) + 1)] = ("Stream URL (rtsp:// http:// udp:// srt://)", "url")
        opts[str(len(opts) + 1)] = ("This computer's screen", "screen")
        opts[str(len(opts) + 1)] = ("Video file", "file")
        for k, (label, _) in opts.items():
            print(f"  {k}) {label}")
        print("  q) Quit")
        c = ask("Choose source: ", set(opts) | {"q"})
        if c == "q":
            return
        spec = opts[c][1]
        if spec == "net":
            print_stream_help(args.port)
            input("Press Enter to start listening... ")
        elif spec == "url":
            args.url = input("URL: ").strip()
        elif spec == "screen":
            mons = ScreenGrab.monitors()
            for i, m in enumerate(mons, 1):
                print(f"  {i}) monitor {i}: {m['width']}x{m['height']} at ({m['left']},{m['top']})")
            args.monitor = int(ask("Which monitor to capture: ", {str(i) for i in range(1, len(mons) + 1)}))
            print("  Tip: play the video on THIS monitor and drag the detection window to another one,")
            print("  otherwise the detector will capture its own window.")
        elif spec == "file":
            args.file = input("Path to video file: ").strip().strip('"')
            args.source_kind = "file"
        default_out = "w" if can_show_window() and not os.environ.get("SSH_CONNECTION") else "b"
        print(f"  Show output in: w) window   b) browser page (works over SSH)   [default {default_out}]")
        o = input("Choose: ").strip().lower() or default_out
        out = "browser" if o.startswith("b") else "window"
        if out == "window" and not can_show_window():
            print("  No display here; using the browser page.")
            out = "browser"
        print("  Opening source...")
        src = open_source(spec, args)
        if src is None:
            print("  Could not open that source (for network: start the sender, then retry).")
            continue
        run(src, model, args, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights")
    ap.add_argument("--source", help="cam:N | net | url | screen | file (skips the menu)")
    ap.add_argument("--out", choices=["window", "browser"])
    ap.add_argument("--url")
    ap.add_argument("--file")
    ap.add_argument("--port", type=int, default=NET_PORT, help="UDP port for the network stream")
    ap.add_argument("--web-port", type=int, default=WEB_PORT)
    ap.add_argument("--web-host", default="127.0.0.1", help="browser bind address; use 0.0.0.0 to share on a trusted network")
    ap.add_argument("--monitor", type=int, default=1, help="monitor number for --source screen")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--loop", action="store_true", help="with --source file: replay the video until stopped")
    args = ap.parse_args()
    args.source_kind = args.source

    from ultralytics import YOLO
    import torch
    args.half = torch.cuda.is_available()
    w = find_weights(args.weights)
    print(f"Loading {w} ...")
    model = YOLO(w)
    if args.source:
        src = open_source(args.source, args)
        if src is None:
            sys.exit("Could not open source")
        run(src, model, args, args.out or ("window" if can_show_window() else "browser"))
    else:
        menu(args, model)


if __name__ == "__main__":
    main()
