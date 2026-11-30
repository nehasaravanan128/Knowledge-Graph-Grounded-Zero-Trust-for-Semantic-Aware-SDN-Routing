#!/usr/bin/env bash
# usage: bash start_controller.sh [enforce|collect]   (logs to output/controller.log)
cd "$(dirname "$0")"
mkdir -p output
pkill -f run_controller.py 2>/dev/null; sleep 1
KGZT_MODE="${1:-enforce}" nohup ~/kgzt-venv/bin/python run_controller.py > output/controller.log 2>&1 &
sleep 3; tail -5 output/controller.log
