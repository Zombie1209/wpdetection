#!/usr/bin/env bash
# Recovery after a reboot/crash: resume training from the last checkpoint, then evaluate and collect artifacts.
# Usage over SSH:  cd ~/wpdetection && nohup ./resume.sh > resume.log 2>&1 &
set -e
cd "$(dirname "$0")"
. ./env.sh
echo "resume start $(date)"
systemd-inhibit --what=idle:sleep --who=weapon-yolo11 --why="training" python train.py --resume > train_resume.log 2>&1
python eval_test.py
./finalize.sh
echo "done $(date)"
