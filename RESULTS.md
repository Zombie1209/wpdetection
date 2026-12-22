# Test-set results (held-out split, 500 images)

Distributed checkpoint: [`weights/best.pt`](weights/best.pt).

Original training output: `runs/weapon-yolo11/weights/best.pt`.

| class | precision | recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| all | 0.929 | 0.800 | 0.884 | 0.620 |
| gun | 0.928 | 0.681 | 0.826 | 0.591 |
| knife | 0.929 | 0.919 | 0.943 | 0.649 |

The test split contains 500 images. Gun recall is lower than knife recall; similar frames across splits may make these scores optimistic. See [README.md](README.md) for dataset preparation and limitations.
