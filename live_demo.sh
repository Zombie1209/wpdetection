#!/bin/bash
# Start/stop the two live demo streams (v3, looping video, conf 0.25). Usage: ./live_demo.sh start|stop
cd "$(dirname "$0")"
case "$1" in
  start)
    . ./env.sh
    for pair in "demo1 8080" "demo2 8081"; do
      set -- $pair
      nohup python detector_app.py --weights weights/best_v3.pt --source file --file demo/$1.mp4 --out browser --web-host "${WEB_HOST:-127.0.0.1}" --web-port $2 --conf 0.25 --imgsz 960 --loop > demo/live_$1.log 2>&1 &
      echo $! > demo/live_$1.pid
    done
    echo "demo1 -> http://${WEB_HOST:-127.0.0.1}:8080   demo2 -> http://${WEB_HOST:-127.0.0.1}:8081";;
  stop)
    for f in demo/live_*.pid; do kill "$(cat $f)" 2>/dev/null; rm -f $f; done; echo stopped;;
esac
