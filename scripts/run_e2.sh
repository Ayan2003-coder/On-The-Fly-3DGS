#!/usr/bin/env bash
# E2: loop-closure correction of CPU hierarchy nodes + SH rotation. Repeat-major order,
# skips finished runs, safe to restart. Run under nohup:
#   nohup bash scripts/run_e2.sh > e2.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-results/E2}
SCENES=${SCENES:-"TUM/rgbd_dataset_freiburg3_long_office_household"}
REPEATS=${REPEATS:-3}
# Lower hierarchy thresholds so that Gaussians are offloaded to the CPU before the loop closes
HIER=${HIER:-"--hierarchy_merge_min_count 20000 --hierarchy_merge_ratio 0.05 --hierarchy_screen_size_threshold 1.0 --hierarchy_cam_dist_threshold 0.3"}
EXTRA=${EXTRA:-}
VARIANTS=${VARIANTS:-"lc_off lc_sh lc_async lc_async_sh lc_sync_sh"}
flags_of() {
  case "$1" in
    lc_off)      echo "--lc_cpu_fix off" ;;                     # original i3dgs
    lc_sh)       echo "--lc_cpu_fix off --lc_rotate_sh" ;;      # SH rotation only (GPU Gaussians)
    lc_async)    echo "--lc_cpu_fix async" ;;                   # CPU nodes, background thread
    lc_async_sh) echo "--lc_cpu_fix async --lc_rotate_sh" ;;    # full E2
    lc_sync_sh)  echo "--lc_cpu_fix sync --lc_rotate_sh" ;;     # full E2, blocking (timing reference)
    *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}
n_sc=$(echo $SCENES | wc -w); n_v=$(echo $VARIANTS | wc -w); total=$((n_sc * n_v * REPEATS))
echo "Start $(date) | scenes: $SCENES | variants: $VARIANTS | $total runs"
i=0; ran=0; t0=$(date +%s)
for k in $(seq 1 "$REPEATS"); do
  for scene in $SCENES; do
    case "$scene" in TUM/*) hold=30 ;; StaticHikes/*) hold=10 ;; *) hold=8 ;; esac
    for v in $VARIANTS; do
      i=$((i + 1)); out=$ROOT/$scene/${v}_run$k
      if grep -qs "PSNR:" "$out/train.log"; then echo "[$i/$total] skip $out"; continue; fi
      mkdir -p "$out"; s=$(date +%s)
      python train.py -s "data/$scene" -m "$out" --test_hold "$hold" $HIER $(flags_of "$v") $EXTRA \
        > "$out/train.log" 2>&1 || echo "  FAILED (see $out/train.log)"
      ran=$((ran + 1)); now=$(date +%s); left=$(( (total - i) * (now - t0) / ran ))
      echo "[$i/$total] $scene $v run$k: $((now - s))s | ETA $(date -d "@$((now + left))" '+%a %H:%M')"
      grep -h "PSNR:" "$out/train.log" | tail -1
      grep -h "\[LC\] summary" "$out/train.log" | tail -1
    done
  done
done
python scripts/lc_table.py --root "$ROOT"
[ -f scripts/compare_spawn.py ] && python scripts/compare_spawn.py --root "$ROOT" --baseline lc_off > /dev/null \
  && echo "quality tables: $ROOT/e1_summary.md (baseline lc_off)"
echo "ALL DONE $(date)"
