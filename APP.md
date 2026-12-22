# Detector application

## Installation

Clone the repository and activate a virtual environment as described in [README.md](README.md). For a desktop PC, use Python 3.10–3.12 and install PyTorch and torchvision for your hardware using the [official installation guide](https://pytorch.org/get-started/locally/). Then run:

```bash
pip install -r requirements-app.txt
python detector_app.py --weights weights/best.pt
```

The trained checkpoint is included in the repository. For Jetson setup, see [docs/jetson.md](docs/jetson.md).

## Input and output

The interactive menu lists detected webcams, local screen capture, a network screen stream, a stream URL, and a video file. Network screen capture prints sender instructions for OBS and FFmpeg.

Examples without the menu:

```bash
python detector_app.py --source cam:0 --out window
python detector_app.py --source file --file path/to/video.mp4 --out window
python detector_app.py --source screen --monitor 1 --out window
python detector_app.py --source url --url rtsp://camera-host/stream --out browser
python detector_app.py --source net --out browser
```

Browser output is available at `http://127.0.0.1:8080` on the detector computer. It binds to localhost by default. For remote viewing, use an SSH tunnel as described in [SECURITY.md](SECURITY.md). To share directly on a trusted network, explicitly pass `--web-host 0.0.0.0`; the stream has no authentication or TLS. Change its port with `--web-port`.

Press `q` in the desktop output window or `Ctrl+C` in the terminal to stop detection. Keep the detector window outside the captured screen area to avoid capturing its own output.

The default confidence threshold is `0.35`; adjust it with `--conf`. The default input size is `640`, matching training. Use `--max-frames` to limit a run.

## Windows packaging

With the application dependencies installed, run:

```bat
build_exe.bat
```

The output is `dist\detector_app\detector_app.exe`. Distribute the entire `dist\detector_app` folder, including `best.pt`. PyInstaller bundles PyTorch, so the output may occupy several gigabytes. Build on Windows; this script does not cross-compile.
