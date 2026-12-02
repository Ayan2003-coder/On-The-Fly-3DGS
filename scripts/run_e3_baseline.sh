#!/usr/bin/env bash
# E3 baseline: how original i3dgs handles disconnected parts of a capture.
# The sequence is cut into 4 equal segments A,B,C,D and fed as:
#   seq      A B C D      (reference)
#   jump     A C B D      (C arrives before the bridge B)
#   nobridge A C          (B and D never captured: C never connects)
#   permK_S  K segments in a random order (seed S), e.g. perm8_1
#   shuffleS every frame in a random order (seed S)
#   nohup bash scripts/run_e3_baseline.sh > e3_baseline.log 2>&1 &
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-results/E3_baseline}
SCENES=${SCENES:-"TUM/rgbd_dataset_freiburg3_long_office_household TUM/rgbd_dataset_freiburg2_desk TUM/rgbd_dataset_freiburg1_room TUM/rgbd_dataset_freiburg2_large_with_loop"}
ORDERS=${ORDERS:-"seq jump nobridge"}
REPEATS=${REPEATS:-1}
EXTRA=${EXTRA:-}
VARIANTS=${VARIANTS:-"i3dgs"}          # i3dgs (original) | atlas (E3: pre-warmed satellite maps on SAT_GPU)
SAT_GPU=${SAT_GPU:-1}
MAIN_GPU=${MAIN_GPU:-}                 # CUDA device of the main process (empty: inherit)
WORKER=${WORKER:-0}; NWORKERS=${NWORKERS:-1}   # run only the share of jobs of this worker (scripts/run_e3_parallel.sh)
SUMMARY=${SUMMARY:-1}
variant_flags() {
  case "$1" in
    i3dgs) echo "" ;;
    atlas) echo "--e3_satellites 1 --e3_sat_gpu $SAT_GPU" ;;
    *) echo "unknown variant $1" >&2; exit 1 ;;
  esac
}
order_flags() {
  case "$1" in
    seq)      echo "--segment_k 4 --segment_order 0,1,2,3" ;;
    jump)     echo "--segment_k 4 --segment_order 0,2,1,3" ;;
    nobridge) echo "--segment_k 4 --segment_order 0,2" ;;
    perm*)    # permK_S: the K segments in a random order drawn with seed S, e.g. perm8_1
              local k=${1#perm}; k=${k%_*}; local sd=${1#*_}
              echo "--segment_k $k --segment_order $(python -c "import random; p=list(range($k)); random.Random($sd).shuffle(p); print(','.join(map(str,p)))")" ;;
    shuffle*) # shuffleS: every frame in a random order (seed S)
              echo "--shuffle --shuffle_seed ${1#shuffle}" ;;
    *) echo "unknown order $1" >&2; exit 1 ;;
  esac
}
grep -q "segment_k" args.py || { echo "e3 patch not applied"; exit 1; }
jobs=(); pair=-1
for k in $(seq 1 "$REPEATS"); do for s in $SCENES; do
  [ -d "data/$s" ] || { [ "$k" = 1 ] && echo "skip missing data/$s"; continue; }
  for o in $ORDERS; do
    pair=$((pair + 1))                 # both variants of a scene/order/repeat run on the same worker
    [ $((pair % NWORKERS)) = "$WORKER" ] || continue
    for v in $VARIANTS; do jobs+=("$k|$s|$o|$v"); done
  done
done; done
total=${#jobs[@]}; echo "Start $(date) | $total runs"; i=0; ran=0; t0=$(date +%s)
for job in "${jobs[@]}"; do
  IFS='|' read -r k s o v <<< "$job"; i=$((i + 1))
  case "$s" in TUM/*|ETH3D/*) hold=30 ;; *) hold=8 ;; esac
  out=$ROOT/$s/$o/${v}_run$k
  if grep -qs "PSNR:" "$out/train.log"; then echo "[$i/$total] skip $out"; continue; fi
  mkdir -p "$out"; st=$(date +%s)
  env ${MAIN_GPU:+CUDA_VISIBLE_DEVICES=$MAIN_GPU} python train.py -s "data/$s" -m "$out" --test_hold "$hold" $(order_flags "$o") $(variant_flags "$v") $EXTRA > "$out/train.log" 2>&1 \
    || echo "  FAILED (see $out/train.log)"
  ran=$((ran + 1)); now=$(date +%s); left=$(( (total - i) * (now - t0) / ran ))
  echo "[$i/$total] $s $o $v run$k: $((now - st))s | ETA $(date -d "@$((now + left))" '+%a %H:%M')"
  grep -h "\[E3\]\|\[E3-MERGE\]" "$out/train.log"
done
if [ "$SUMMARY" = 1 ]; then
  python scripts/e3_table.py --root "$ROOT" --data data > "$ROOT/e3_table.md"
  python scripts/e3_summary.py --root "$ROOT" --data data
fi
echo "ALL DONE $(date)"
