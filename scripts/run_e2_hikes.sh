#!/usr/bin/env bash
# E2 stress test on StaticHikes (long walk-throughs): aggressive offloading + out-of-order input.
#   nohup bash scripts/run_e2_hikes.sh > e2_hikes.log 2>&1 &
# Quick probe first (one run, ~10-20 min):  PROBE=1 bash scripts/run_e2_hikes.sh
cd "$(dirname "$0")/.."
export ROOT=${ROOT:-results/E2_hikes}
export SCENES=${SCENES:-"StaticHikes/forest1 StaticHikes/forest2 StaticHikes/university2"}
export ORDERS=${ORDERS:-"seq seg seg6"}
export PROFILES=${PROFILES:-"stress"}
export VARIANTS=${VARIANTS:-"sh_paired full"}
export REPEATS=${REPEATS:-2}
if [ "${PROBE:-0}" = 1 ]; then
  export SCENES=${PROBE_SCENE:-StaticHikes/forest1} ORDERS=${PROBE_ORDER:-seq} VARIANTS=sh_paired REPEATS=1
fi
exec bash scripts/run_e2_paired.sh
