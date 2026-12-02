#!/usr/bin/env bash
# E3 batch split over GPU pairs. Each worker runs a disjoint share of the (scene, order, repeat) pairs, with
# its main process on the first GPU of its pair and its satellites on the second; both variants of a pair run
# on the same worker, one after the other. All results go to the same $ROOT; one summary at the end.
#   SCENES=... ORDERS=... VARIANTS="i3dgs atlas" nohup bash scripts/run_e3_parallel.sh > e3_run.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
PAIRS=${PAIRS:-"0:1 2:3 4:5 6:7"}       # main:satellite GPU per worker
export ROOT=${ROOT:-results/E3_baseline}
mkdir -p "$ROOT"
n=$(echo $PAIRS | wc -w); w=0; pids=()
echo "Start $(date) | $n workers: $PAIRS"
for p in $PAIRS; do
  WORKER=$w NWORKERS=$n MAIN_GPU=${p%:*} SAT_GPU=${p#*:} SUMMARY=0 \
    bash scripts/run_e3_baseline.sh > "$ROOT/worker$w.log" 2>&1 &
  pids+=($!)
  echo "worker $w: main GPU ${p%:*}, satellites GPU ${p#*:}, log $ROOT/worker$w.log (pid ${pids[-1]})"
  w=$((w + 1))
done
fail=0
for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
echo "workers finished $(date) (any failed: $fail)"
python scripts/e3_table.py --root "$ROOT" --data data > "$ROOT/e3_table.md"
python scripts/e3_summary.py --root "$ROOT" --data data
echo "ALL DONE $(date)"
