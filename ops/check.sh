#!/bin/bash
set -eu
MONITOR=${MONITOR:-../monitor/bin}
uvicorn service:app --host 127.0.0.1 --port 8000 > ops/api.log 2>&1 &
pid=$!
trap 'kill "$pid" || true' EXIT
for i in {1..30}; do curl -fs http://127.0.0.1:8000/health && break; sleep 1; done
curl -fs http://127.0.0.1:8000/health
"$MONITOR/locust" -f ops/load.py --headless -u 4 -r 4 -t 15s --host=http://127.0.0.1:8000 --csv ops/load
curl -fs http://127.0.0.1:8000/metrics | grep banklift_calls_total
"$MONITOR/python" ops/watch.py
