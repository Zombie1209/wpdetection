#!/usr/bin/env bash
# Unattended pipeline: train -> evaluate on the held-out test split -> RESULTS.md
# Usage: nohup ./run_all.sh 2.5 > pipeline.log 2>&1 &
set -e
cd "$(dirname "$0")"
. ./env.sh
HOURS=${1:-2.5}
echo "start $(date)"
# systemd-inhibit blocks idle/suspend for as long as training runs
systemd-inhibit --what=idle:sleep --who=weapon-yolo11 --why="training" python train.py --hours "$HOURS" > train.log 2>&1
python eval_test.py
echo "done $(date)"
