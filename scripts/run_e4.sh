#!/usr/bin/env bash
# Monocular geometry prior (no sensor / GT depth). Variants:
#   mono[-W]   : i3dgs + depth prior (weight W, default $WEIGHT)
#   e2mono[-W] : E2 (async CPU-node correction + SH rotation) + depth prior
#   sharp-G    : i3dgs + sharpness-weighted training, --sharp_gamma G
#   extra-N    : i3dgs + N extra steps per keyframe on mostly sharp keyframes (--sharp_extra_iters N)
# The baselines i3dgs and e2 are not retrained: their E12 runs (same code path, prior off) are linked from $BASE_ROOT.
# TUM scenes use the stress offloading profile, as in E12. TUM runs also score test-view depth against the sensor depth
# (--depth_eval, evaluation only); TUM run 1 also writes the in-run test-view diagnostic.
#   depth check of the baselines first (6 runs, no linking):
#     SCENES="TUM/rgbd_dataset_freiburg3_long_office_household TUM/rgbd_dataset_freiburg2_desk TUM/rgbd_dataset_freiburg2_large_with_loop" \
#     VARIANTS="i3dgs e2" LINK="" REPEATS=1 ROOT=results/E4_depth GPUS="0 1 2 3 4 5" bash scripts/run_e4.sh
#   weight sweep : SCENES="MipNeRF360/garden TUM/rgbd_dataset_freiburg3_long_office_household" \
#                  VARIANTS="mono-0.05 mono-0.2 mono-0.5" REPEATS=1 ROOT=results/E4_sweep bash scripts/run_e4.sh
#   full batch   : WEIGHT=<chosen> nohup bash scripts/run_e4.sh > e4.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-results/E4}
BASE_ROOT=${BASE_ROOT:-results/E12}
LINK=${LINK-"i3dgs e2"}
SCENES=${SCENES:-"MipNeRF360/garden MipNeRF360/bonsai MipNeRF360/counter TUM/rgbd_dataset_freiburg3_long_office_household TUM/rgbd_dataset_freiburg2_desk TUM/rgbd_dataset_freiburg2_large_with_loop"}
VARIANTS=${VARIANTS:-"mono e2mono"}
WEIGHT=${WEIGHT:-0.2}
MODE=${MODE:-ssi}
REPEATS=${REPEATS:-3}
GPUS=${GPUS:-"0 1 2 3 4 5 6 7"}
EXTRA=${EXTRA:-}
STRESS="--hierarchy_merge_min_count 5000 --hierarchy_merge_ratio 0.02 --hierarchy_screen_size_threshold 2.0 --hierarchy_cam_dist_threshold 0.1 --hierarchy_recent_kf_skip 20 --hierarchy_update_freq 5"

variant_flags() {
  local v=$1 w=$WEIGHT
  case "$v" in *-*) w=${v#*-}; v=${v%%-*} ;; esac
  local dp="--depth_prior_weight $w --depth_prior_mode $MODE"
  case "$v" in
    mono)   echo "--spawn_mode clip --lc_cpu_fix off --lc_rotate_sh --lc_paired_eval $dp" ;;
    e2mono) echo "--spawn_mode clip --lc_cpu_fix async --lc_rotate_sh $dp" ;;
    extra)  echo "--spawn_mode clip --lc_cpu_fix off --lc_rotate_sh --lc_paired_eval --sharp_extra_iters $w" ;;
    sharp)  echo "--spawn_mode clip --lc_cpu_fix off --lc_rotate_sh --lc_paired_eval --sharp_gamma $w" ;;
    i3dgs)  echo "--spawn_mode clip --lc_cpu_fix off --lc_rotate_sh --lc_paired_eval" ;;
    e2)     echo "--spawn_mode clip --lc_cpu_fix async --lc_rotate_sh" ;;
    *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}

# link the existing baselines
for s in $SCENES; do for v in $LINK; do
  for src in "$BASE_ROOT/$s/${v}"_run*; do
    [ -f "$src/run_summary.json" ] || continue
    k=$(basename "$src"); [ "${k#${v}_run}" -le "${LINK_MAX:-$REPEATS}" ] 2>/dev/null || continue
    mkdir -p "$ROOT/$s"; [ -e "$ROOT/$s/$k" ] || ln -s "$(realpath "$src")" "$ROOT/$s/$k"
  done
done; done

worker() {   # $1 = worker index, $2 = number of workers, $3 = GPU
  local w=$1 n=$2 gpu=$3 i=0 k s v diag
  for k in $(seq 1 "$REPEATS"); do for s in $SCENES; do for v in $VARIANTS; do
    i=$((i + 1)); [ $(( (i - 1) % n )) = "$w" ] || continue
    [ -d "data/$s" ] || continue
    case "$s" in TUM/*) hold=30; prof=$STRESS ;; *) hold=8; prof="" ;; esac
    diag=""; case "$s" in TUM/*) diag="--depth_eval"; [ "$k" = 1 ] && diag="$diag --diag_testviews" ;; esac
    out=$ROOT/$s/${v}_run$k
    if [ -f "$out/run_summary.json" ]; then echo "[w$w] skip $out"; continue; fi
    mkdir -p "$out"; t=$(date +%s)
    CUDA_VISIBLE_DEVICES=$gpu python train.py -s "data/$s" -m "$out" --test_hold "$hold" $prof \
      $(variant_flags "$v") $diag $EXTRA > "$out/train.log" 2>&1 || echo "[w$w] FAILED (see $out/train.log)"
    echo "[w$w] $s $v run$k: $(( $(date +%s) - t ))s | $(grep -h 'PSNR:' "$out/train.log" | tail -1 | cut -c1-120)"
  done; done; done
}

n=$(echo $GPUS | wc -w)
total=0; for s in $SCENES; do [ -d "data/$s" ] && total=$((total + $(echo $VARIANTS | wc -w) * REPEATS)); done
echo "Start $(date) | $total runs on $n GPUs: $GPUS | weight $WEIGHT mode $MODE"
w=0
for g in $GPUS; do worker $w $n $g & w=$((w + 1)); done
wait
echo "runs finished $(date)"
python scripts/compare_spawn.py --root "$ROOT" --baseline i3dgs > /dev/null && echo "quality vs i3dgs: $ROOT/e1_summary.md"
python scripts/lc_table.py --root "$ROOT" > "$ROOT/e2_paired_table.md" 2>/dev/null && echo "paired table: $ROOT/e2_paired_table.md"
echo "ALL DONE $(date)"
