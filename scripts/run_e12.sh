#!/usr/bin/env bash
# E1 x E2 combined: 2x2 factorial on every scene, split over GPUs (one run per GPU at a time).
#   i3dgs : original (clip spawning, CPU nodes left stale) + paired evaluation (also renders the same model corrected)
#   e1    : stretch_eq spawning, CPU nodes stale + paired evaluation
#   e2    : clip spawning, E2 throughout (async CPU-node correction + SH rotation)
#   e1e2  : stretch_eq + E2 throughout
# TUM scenes use the stress offloading profile (E2 needs offloaded nodes and a loop); MipNeRF360 the default.
#   nohup bash scripts/run_e12.sh > e12.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-results/E12}
SCENES=${SCENES:-"MipNeRF360/garden MipNeRF360/bonsai MipNeRF360/counter TUM/rgbd_dataset_freiburg3_long_office_household TUM/rgbd_dataset_freiburg2_desk TUM/rgbd_dataset_freiburg2_large_with_loop"}
VARIANTS=${VARIANTS:-"i3dgs e1 e2 e1e2"}
REPEATS=${REPEATS:-3}
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
EXTRA=${EXTRA:-}
STRESS="--hierarchy_merge_min_count 5000 --hierarchy_merge_ratio 0.02 --hierarchy_screen_size_threshold 2.0 --hierarchy_cam_dist_threshold 0.1 --hierarchy_recent_kf_skip 20 --hierarchy_update_freq 5"

variant_flags() {
  case "$1" in
    i3dgs) echo "--spawn_mode clip --lc_cpu_fix off --lc_rotate_sh --lc_paired_eval" ;;
    e1)    echo "--spawn_mode stretch_eq --lc_cpu_fix off --lc_rotate_sh --lc_paired_eval" ;;
    e2)    echo "--spawn_mode clip --lc_cpu_fix async --lc_rotate_sh" ;;
    e1e2)  echo "--spawn_mode stretch_eq --lc_cpu_fix async --lc_rotate_sh" ;;
    *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}

worker() {   # $1 = worker index, $2 = number of workers, $3 = GPU
  local w=$1 n=$2 gpu=$3 i=0 k s v
  for k in $(seq 1 "$REPEATS"); do for s in $SCENES; do for v in $VARIANTS; do
    i=$((i + 1)); [ $(( (i - 1) % n )) = "$w" ] || continue
    [ -d "data/$s" ] || continue
    case "$s" in TUM/*) hold=30; prof=$STRESS ;; *) hold=8; prof="" ;; esac
    out=$ROOT/$s/${v}_run$k
    if [ -f "$out/run_summary.json" ]; then echo "[w$w] skip $out"; continue; fi
    mkdir -p "$out"; t=$(date +%s)
    CUDA_VISIBLE_DEVICES=$gpu python train.py -s "data/$s" -m "$out" --test_hold "$hold" $prof \
      $(variant_flags "$v") $EXTRA > "$out/train.log" 2>&1 || echo "[w$w] FAILED (see $out/train.log)"
    echo "[w$w] $s $v run$k: $(( $(date +%s) - t ))s | $(grep -h 'PSNR:' "$out/train.log" | tail -1 | cut -c1-120)"
  done; done; done
}

n=$(echo $GPUS | wc -w)
total=0; for s in $SCENES; do [ -d "data/$s" ] && total=$((total + $(echo $VARIANTS | wc -w) * REPEATS)); done
echo "Start $(date) | $total runs on $n GPUs: $GPUS"
w=0
for g in $GPUS; do worker $w $n $g & w=$((w + 1)); done
wait
echo "runs finished $(date)"
python scripts/compare_spawn.py --root "$ROOT" --baseline i3dgs > /dev/null && echo "quality vs i3dgs: $ROOT/e1_summary.md"
python scripts/lc_table.py --root "$ROOT" > "$ROOT/e2_paired_table.md" && echo "paired E2 table: $ROOT/e2_paired_table.md"
echo "ALL DONE $(date)"
