#!/usr/bin/env bash
cd "$(dirname "$0")"
sudo mn -c >/dev/null 2>&1
bash start_controller.sh "${2:-enforce}"
sudo python3 demo.py "${1:-test}" 2>&1
echo "--- controller log"; tail -25 output/controller.log
