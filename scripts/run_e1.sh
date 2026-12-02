#!/usr/bin/env bash
# E1: run every spawning mode on each scene, several repeats each.
# Usage:  bash scripts/run_e1.sh            (full batch)
#         SCENES="TUM/rgbd_dataset_freiburg1_desk" REPEATS=1 bash scripts/run_e1.sh   (quick check)
# Extra train.py flags can be passed through EXTRA, e.g. EXTRA="--spawn_T 0.05".
set -u
SCENES=${SCENES:-"MipNeRF360/garden MipNeRF360/bonsai MipNeRF360/counter"}
MODES=${MODES:-"clip sub_clip softmin softmax"}
REPEATS=${REPEATS:-3}
ROOT=${ROOT:-results/E1}
EXTRA=${EXTRA:-}

for scene in $SCENES; do
  case "$scene" in TUM/*) hold=30 ;; *) hold=8 ;; esac
  for run in $(seq 1 "$REPEATS"); do
    for mode in $MODES; do
      out="$ROOT/$scene/${mode}_run$run"
      if [ -f "$out/run_summary.json" ]; then echo "skip $out (done)"; continue; fi
      mkdir -p "$out"
      echo "=== $scene | $mode | run $run"
      python train.py -s "data/$scene" -m "$out" --test_hold "$hold" \
        --spawn_mode "$mode" $EXTRA 2>&1 | tee "$out/train.log" | grep -E "PSNR|\[E1\]|Error|error"
    done
  done
done
python scripts/compare_spawn.py --root "$ROOT"
