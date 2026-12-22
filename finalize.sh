#!/usr/bin/env bash
# Collect a completed run's checkpoint and evaluation artifacts for manual review.
set -euo pipefail
cd "$(dirname "$0")"

# Check required artifacts before modifying the published results.
for file in runs/weapon-yolo11/weights/best.pt data.yaml RESULTS.md; do
  if [[ ! -f "$file" ]]; then
    echo "Missing $file. Complete training and evaluation first." >&2
    exit 1
  fi
done

mkdir -p weights results
cp runs/weapon-yolo11/weights/best.pt weights/best.pt
python3 tools/sanitize_checkpoint.py weights/best.pt
python3 tools/sanitize_checkpoint.py weights/best.pt
for file in results.csv results.png confusion_matrix.png confusion_matrix_normalized.png BoxPR_curve.png args.yaml; do
  if [[ -f "runs/weapon-yolo11/$file" ]]; then
    cp "runs/weapon-yolo11/$file" results/
  fi
done
for file in confusion_matrix_normalized.png BoxPR_curve.png; do
  if [[ -f "runs/test-eval/$file" ]]; then
    cp "runs/test-eval/$file" "results/test_$file"
  fi
done
cp data.yaml results/data.yaml

# Export portable metadata while keeping the active training configuration intact.
python3 - <<'PYTHON'
from pathlib import Path
root = str(Path.cwd()) + "/"
for name in ("args.yaml", "data.yaml"):
    path = Path("results") / name
    if path.exists():
        path.write_text(path.read_text().replace(root, ""))
PYTHON

echo "Artifacts collected. Review weights/, results/, and RESULTS.md before committing."
