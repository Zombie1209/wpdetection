# Original Jetson training environment

The original run used a Jetson AGX Orin 64 GB with JetPack 5.1 / L4T R35.4 and Python 3.8. These commands document that environment; other JetPack versions need matching PyTorch builds.

## Python environment

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
pip install "numpy<1.27" --ignore-installed
pip install https://developer.download.nvidia.com/compute/redist/jp/v512/pytorch/torch-2.1.0a0+41361538.nv23.06-cp38-cp38-linux_aarch64.whl
```

System site packages supply OpenCV. If `libopenblas.so.0` is missing, install `libopenblas-base` with the system package manager. The `env.sh` helper also supports libraries unpacked under `.syslibs/`.

Build torchvision for the installed PyTorch version. The original environment used tag `v0.16.1`:

```bash
git clone --depth 1 --branch v0.16.1 https://github.com/pytorch/vision.git .tv-src
cd .tv-src
SETUPTOOLS_USE_DISTUTILS=stdlib FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="8.7" MAX_JOBS=6 python setup.py install
cd ..
pip install "ultralytics<8.4" --no-deps
pip install -r requirements-jetson.txt
python -c "import torch, torchvision; print(torch.cuda.is_available())"
```

Install the NVIDIA PyTorch build and matching torchvision before other dependencies. `--no-deps` prevents the Ultralytics installation from replacing them. Validate CUDA operations in your environment before a full training run.

## Pipeline

Source `env.sh` from Bash to activate the environment and configure local library paths. Dataset preparation requires several gigabytes of disk space and an internet connection. Downloads retry transient errors and reuse files already downloaded.

`run_all.sh` and `resume.sh` use `systemd-inhibit` to prevent sleep while training. They require a Linux environment with systemd and permission to inhibit sleep. `status.sh` reports progress, disk space, and Jetson thermal readings.

The training checkpoint is written to `runs/weapon-yolo11/weights/best.pt`. Run `finalize.sh` after evaluation to copy it and the available result plots into the versioned artifact directories.
