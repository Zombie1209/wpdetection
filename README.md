# Weapon Detection with YOLO11

A two-class object detector for **guns** and **knives**, built with Ultralytics YOLO11s. This repository includes dataset preparation, training and evaluation scripts, a trained checkpoint, and a live detection application.

The model was fine-tuned from COCO-pretrained weights on a Jetson AGX Orin 64 GB running JetPack 5.1 (L4T R35.4) and Python 3.8.

## Quick start

Clone the repository and create a virtual environment:

```bash
git clone https://github.com/Zombie1209/wpdetection.git
cd wpdetection
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\activate` on Windows. Install PyTorch and torchvision for your hardware using the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then install the application dependencies:

```bash
pip install -r requirements-app.txt
python detector_app.py --weights weights/best.pt
```

The menu supports webcams, screen capture, video files, stream URLs, and a screen streamed from another computer. Output can appear in a desktop window or a browser. See [APP.md](APP.md) for examples and Windows packaging.

## Additional training rounds

This branch preserves the v2/v3 hard-negative experiments. See [docs/experiments.md](docs/experiments.md) for checkpoints, comparison results, and reproduction inputs. The default `weights/best.pt` remains the original model.

## Evaluation

Reported results on a held-out test split of **500 images**:

| Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---|---|---|---|
| All | 0.929 | 0.800 | 0.884 | 0.620 |
| Gun | 0.928 | 0.681 | 0.826 | 0.591 |
| Knife | 0.929 | 0.919 | 0.943 | 0.649 |

Gun recall is lower than knife recall: the reported operating point misses approximately 32% of annotated guns and 8% of annotated knives. These results describe this dataset split; they do not establish performance on other cameras or environments. Similar video frames may occur across splits, which can inflate evaluation scores.

The distributed checkpoint is [weights/best.pt](weights/best.pt). See [RESULTS.md](RESULTS.md), [training curves](results/results.png), and the [test confusion matrix](results/test_confusion_matrix_normalized.png).

## Dataset

Classes are `0: gun` and `1: knife`. The preparation script combines these public sources:

| Source | Data used |
|---|---|
| [Turki-Alshuaibi/haris-weapon-detection-dataset-curated](https://huggingface.co/datasets/Turki-Alshuaibi/haris-weapon-detection-dataset-curated) | Images and YOLO annotations across the available splits, including background images |
| [shravya11/weapon-detection-dataset](https://huggingface.co/datasets/shravya11/weapon-detection-dataset) | Knife, pistol, and supported weapon annotations from the Sohas subset; Pascal VOC converted to YOLO |
| [Simuletic/cctv-knife-detection-dataset](https://huggingface.co/datasets/Simuletic/cctv-knife-detection-dataset) | Knife annotations; person annotations excluded |

Images are resized to a maximum side length of 640 pixels. Duplicate detection uses exact matches of an 8×8 difference-hash signature; it does not compare hash distances or group video sequences. Background images are capped at approximately 15% of the combined set. A seeded shuffle creates a 90/5/5 train/validation/test split.

The Haris importer skips images without label files. The CCTV importer currently treats missing label files as background, so inspect those source annotations before rebuilding the dataset. Source splits are pooled before resplitting.

The sources were recorded as CC BY 4.0 for the original run. Review their dataset cards and upstream image rights before reuse; the Haris dataset is itself a compilation. Images and annotations belong to their respective contributors. YOLO11 and the pretrained base weights are provided by [Ultralytics](https://github.com/ultralytics/ultralytics).

## Training

See [docs/jetson.md](docs/jetson.md) for the original Jetson environment. Training scripts default to CUDA device 0.

```bash
source ./env.sh
hf auth login                         # optional authenticated dataset downloads
python prepare_data.py                # download, convert, deduplicate, and split
python train.py --smoke               # one epoch on 2% of the data
nohup ./run_all.sh 2.5 > pipeline.log 2>&1 &
./status.sh
```

`train.py` uses YOLO11s, 640-pixel inputs, a batch size of 32, and a default 2.5-hour budget. Place the COCO-pretrained `yolo11s.pt` in `weights/` before training. It is available from the [Ultralytics assets release](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt).

To resume interrupted training and collect the results:

```bash
./resume.sh
```

To evaluate and collect artifacts after a completed run:

```bash
python eval_test.py
./finalize.sh
```

Evaluation writes `RESULTS.md`. Artifact collection copies the trained checkpoint and available plots into `weights/` and `results/`. Review and commit those files manually.

## Repository layout

| Path | Purpose |
|---|---|
| `prepare_data.py` | Dataset download, conversion, deduplication, and splitting |
| `train.py`, `eval_test.py` | Training and held-out evaluation |
| `run_all.sh`, `resume.sh`, `status.sh`, `finalize.sh` | Jetson pipeline helpers and artifact collection |
| `detector_app.py`, `webcam.py` | Interactive detector and minimal webcam example |
| `requirements-app.txt`, `requirements-jetson.txt` | Application and Jetson dependencies |
| `build_exe.bat` | Windows application packaging |
| `weights/`, `results/` | Trained model, metrics, and plots |

## Security and licensing

Browser output is local-only by default. See [SECURITY.md](SECURITY.md) for remote viewing, explicit network sharing, and checkpoint precautions.

Project source code is licensed under [AGPL-3.0](LICENSE). Third-party datasets and Ultralytics components retain their applicable terms; see [NOTICE.md](NOTICE.md). Third-party sample photographs are omitted because individual redistribution permissions were not established.

## Development checks

The source and privacy checks need only Python's standard library:

```bash
python -m unittest discover -s tests -v
```

Run Python and shell syntax checks locally before committing. These checks do not replace inference or training validation with the ML dependencies installed.
