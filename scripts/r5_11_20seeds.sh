#!/usr/bin/env bash
# R5-11: 20-seed retrain + fixed-point sweep, both benchmarks, unattended.
# Run detached:  nohup bash scripts/r5_11_20seeds.sh > ~/r5_11_20seeds.log 2>&1 &
# Downstream after both finish:  python algorithm/accuracy_finalize.py
set -e
source ~/cfc-env/bin/activate
cd ~/openlane2/cfc-accelerator/algorithm
echo "=== multiseed.py (PhysioNet, 20 seeds) start: $(date) ==="
python multiseed.py
echo "=== har_benchmark.py (UCI-HAR, 20 seeds) start: $(date) ==="
python har_benchmark.py
echo "=== R5-11 done: $(date) ==="
