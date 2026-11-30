#!/usr/bin/env bash
# Runs the same live demo for every configuration, REPEATS times, interleaved
# (round 1 of all configs, then round 2, ...) so slow drift affects all configs alike.
#   bash run_ablation.sh [repeats]      -> output/ablation_<config>_r<n>.txt
cd "$(dirname "$0")"
REPEATS=${1:-3}
for r in $(seq "$REPEATS"); do
  for c in ${CONFIGS:-off rules_only no_graph no_rules full}; do
    echo "=== round $r: $c  $(date +%H:%M)"
    sudo mn -c >/dev/null 2>&1
    KGZT_CONFIG=$c bash start_controller.sh enforce >/dev/null
    sudo python3 demo.py demo > "output/ablation_${c}_r${r}.txt" 2>&1
    cp output/controller.log "output/ablation_${c}_r${r}_controller.log"
  done
done
pkill -f run_controller.py; sudo mn -c >/dev/null 2>&1; echo ALL_DONE
