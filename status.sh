#!/usr/bin/env bash
# Quick progress check (works over SSH):  ./status.sh
cd "$(dirname "$0")"
echo "== $(date)"
pgrep -f "train.py" >/dev/null && echo "training: RUNNING" || echo "training: not running"
echo "== last epochs (results.csv)"
f=runs/weapon-yolo11/results.csv
[ -f "$f" ] && (head -1 "$f" | tr -d ' ' | cut -d, -f1,8-9; tail -n 5 "$f" | tr -d ' ' | cut -d, -f1,8-9) || echo "(none yet)"
echo "== current progress"
tr '\r' '\n' < train.log 2>/dev/null | grep -E "^\S*\s+[0-9]+/[0-9]+ " | tail -1
[ -f RESULTS.md ] && { echo "== RESULTS.md"; cat RESULTS.md; }
echo "== temps / disk"
for z in /sys/devices/virtual/thermal/thermal_zone[0-1]; do echo "$(cat $z/type) $(( $(cat $z/temp)/1000 ))C"; done
df -h / | tail -1
