# Hard-negative experiments

This branch preserves the second and third training rounds and their comparison artifacts. The original model remains the application default.

| Checkpoint | Training | Intended inference size |
|---|---|---|
| `weights/best.pt`, `weights/best_v1.pt` | Original merged dataset | 640 |
| `weights/best_v2.pt` | Added training images and hard negatives | 640 |
| `weights/best_v3.pt` | Further fine-tuning at larger resolution | 960 |

`compare_v2.json` records v1/v2 evaluation on the same held-out split. Gun recall improved from 0.681 to 0.769; knife recall changed from 0.919 to 0.898; mAP@50–95 changed from 0.620 to 0.633. `compare_v3.json` contains further comparisons at 640 and 960 pixels.

Stress sets are small and labelled from search queries rather than manually annotated. The percentage of video frames with a detection is not accuracy. The original test set may contain frames similar to training data. Treat the comparisons as exploratory.

## Reproduction inputs

`prepare_v2.py` keeps the original validation/test splits and adds training data from `fcakyon/gun-object-detection`, `PranomVignesh/HandGuns`, and Wikimedia hard negatives. Its extra raw datasets must be downloaded separately into the paths used in the script; the original dataset and pool must already exist. `fetch_neg.py` also requires a locally prepared `stress_test/meta.json` to exclude evaluation images. Wikimedia image permissions and attribution must be checked per image.

`train_v2.py` supports both later rounds through `--init`, `--imgsz`, `--name`, and the training budget. For example:

```bash
python train_v2.py --init weights/best_v1.pt --name v2 --hours 2.5
python train_v2.py --init weights/best_v2.pt --name v3 --imgsz 960 --hours 2
python detector_app.py --weights weights/best_v3.pt --imgsz 960 --conf 0.25
```

`compare_v2.py` and `compare_v3b.py` require local datasets, stress-set images and metadata. Video comparison additionally requires local demo videos. These inputs are omitted from the public repository; results cannot be fully regenerated from this checkout alone.

`render_video.py` annotates local video files. `live_demo.sh` plays two locally supplied videos in browser mode on localhost ports 8080 and 8081; remote viewing can use SSH forwarding. Setting `WEB_HOST=0.0.0.0` explicitly enables unauthenticated network sharing. `train_status.py` prints local progress and sends notifications only when its documented environment variables are configured.

Private work logs, presentation assets, and sample photographs are omitted. Model metadata contains portable paths; tensor storage is unchanged.
