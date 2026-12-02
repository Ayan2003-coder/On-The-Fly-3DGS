#!/usr/bin/env bash
# E2 paired evaluation over several datasets and input orders. Repeat-major, skips finished
# runs, safe to restart:  nohup bash scripts/run_e2_paired.sh > e2_paired.log 2>&1 &
#   sh_paired : original pipeline (+ SH rotation of GPU Gaussians) with CPU nodes left stale; the final
#               model is evaluated stale, with CPU nodes corrected, and corrected + SH (same model)
#   full      : E2 throughout (async CPU-node correction + SH rotation)
#   off_paired: (optional) pure original i3dgs + paired evaluation of geometry only
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-results/E2_paired}
SCENES=${SCENES:-"TUM/rgbd_dataset_freiburg3_long_office_household TUM/rgbd_dataset_freiburg1_desk TUM/rgbd_dataset_freiburg2_xyz MipNeRF360/garden MipNeRF360/bonsai MipNeRF360/counter"}
ORDERS=${ORDERS:-"seq seg shuf"}
VARIANTS=${VARIANTS:-"sh_paired full"}
REPEATS=${REPEATS:-2}
# Offloading profiles: hier = lowered thresholds used so far; stress = offload far more, and sooner
PROFILES=${PROFILES:-"hier"}
TUM_SHUFFLE=${TUM_SHUFFLE:-0}      # fully shuffled TUM video can be very slow; off by default
profile_flags() {
  case "$1" in
    hier)   echo "--hierarchy_merge_min_count 20000 --hierarchy_merge_ratio 0.05 --hierarchy_screen_size_threshold 1.0 --hierarchy_cam_dist_threshold 0.3" ;;
    stress) echo "--hierarchy_merge_min_count 5000 --hierarchy_merge_ratio 0.02 --hierarchy_screen_size_threshold 2.0 --hierarchy_cam_dist_threshold 0.1 --hierarchy_recent_kf_skip 20 --hierarchy_update_freq 5" ;;
    default) echo "" ;;
    *) echo "unknown profile $1" >&2; exit 1 ;;
  esac
}
EXTRA=${EXTRA:-}

variant_flags() {
  case "$1" in
    off_paired) echo "--lc_cpu_fix off --lc_paired_eval" ;;
    sh_paired)  echo "--lc_cpu_fix off --lc_rotate_sh --lc_paired_eval" ;;
    full)       echo "--lc_cpu_fix async --lc_rotate_sh" ;;
    # E2 optional steps (ablations, all with paired evaluation incl. a duplicate-fusion pass)
    abl_base)   echo "--lc_cpu_fix off --lc_rotate_sh --lc_paired_eval --lc_fuse_eval" ;;
    abl_geo)    echo "--lc_cpu_fix off --lc_rotate_sh --lc_paired_eval --lc_fuse_eval --lc_interp geodesic" ;;
    abl_umey)   echo "--lc_cpu_fix off --lc_rotate_sh --lc_paired_eval --lc_fuse_eval --lc_sim3 umeyama" ;;
    full_fuse)  echo "--lc_cpu_fix async --lc_rotate_sh --lc_fuse --lc_fuse_eval" ;;
    *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}
order_flags() {
  case "$1" in
    seq)  echo "" ;;
    seg)  echo "--segment_order 0,2,1,3" ;;
    seg6) echo "--segment_order 0,3,1,4,2,5" ;;
    shuf) echo "--shuffle --shuffle_seed 1" ;;
    *) echo "unknown order $1" >&2; exit 1 ;;
  esac
}
grep -q "lc_paired_eval" args.py || { echo "e2_paired.patch not applied"; exit 1; }
if echo "$ORDERS" | grep -qE "seg|shuf"; then
  grep -q "segment_order" args.py || { echo "order.patch not applied (needed for seg/shuf orders)"; exit 1; }
fi

# Build the job list (skipping missing scenes)
jobs=()
for k in $(seq 1 "$REPEATS"); do
  for scene in $SCENES; do
    [ -d "data/$scene" ] || { [ "$k" = 1 ] && echo "skip missing scene data/$scene"; continue; }
    for o in $ORDERS; do
      case "$scene" in TUM/*|StaticHikes/*|ETH3D/*) [ "$o" = shuf ] && [ "$TUM_SHUFFLE" != 1 ] && continue ;; esac
      for p in $PROFILES; do
        for v in $VARIANTS; do jobs+=("$k|$scene|$o|$p|$v"); done
      done
    done
  done
done
total=${#jobs[@]}
echo "Start $(date) | $total runs"
i=0; ran=0; t0=$(date +%s)
for job in "${jobs[@]}"; do
  IFS='|' read -r k scene o p v <<< "$job"
  i=$((i + 1))
  case "$scene" in TUM/*|ETH3D/*) hold=30 ;; StaticHikes/*) hold=10 ;; *) hold=8 ;; esac
  tag=$o; [ "$p" != hier ] && tag=$o-$p
  out=$ROOT/$scene/$tag/${v}_run$k
  if grep -qs "PSNR:" "$out/train.log"; then echo "[$i/$total] skip $out"; continue; fi
  mkdir -p "$out"; s=$(date +%s)
  python train.py -s "data/$scene" -m "$out" --test_hold "$hold" $(profile_flags "$p") $(order_flags "$o") $(variant_flags "$v") $EXTRA \
    > "$out/train.log" 2>&1 || echo "  FAILED (see $out/train.log)"
  ran=$((ran + 1)); now=$(date +%s); left=$(( (total - i) * (now - t0) / ran ))
  echo "[$i/$total] $scene $tag $v run$k: $((now - s))s | ETA $(date -d "@$((now + left))" '+%a %H:%M')"
  grep -h "PSNR:" "$out/train.log" | tail -1 | cut -c1-160
  grep -h "\[LC\] loop\|\[PAIRED\]" "$out/train.log" | head -6
done
python scripts/lc_table.py --root "$ROOT" > "$ROOT/e2_paired_table.md" && cat "$ROOT/e2_paired_table.md"
[ -f scripts/compare_spawn.py ] && python scripts/compare_spawn.py --root "$ROOT" --baseline sh_paired > /dev/null \
  && echo "quality tables (full vs sh_paired): $ROOT/e1_summary.md"
echo "ALL DONE $(date)"
