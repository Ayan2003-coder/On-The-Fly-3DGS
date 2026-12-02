#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/.."
ROOT=${ROOT:-results/E1_mip360}
SCENES=${SCENES:-$(cd data && ls -d MipNeRF360/*/ | sed 's|/$||')}
REPEATS=${REPEATS:-3}
VARIANTS=("clip|--spawn_mode clip"
          "stretch|--spawn_mode stretch"
          "stretch_eq|--spawn_mode stretch_eq"
          "clip_s4|--spawn_mode clip --init_proba_scaler 4")
n_sc=$(echo $SCENES | wc -w); total=$((n_sc * REPEATS * ${#VARIANTS[@]}))
echo "Start $(date) | scenes: $(echo $SCENES) | $total runs"
done_n=0; ran=0; t0=$(date +%s)
# repeat-major order: one full pass over all scenes first, so early results cover every scene
for k in $(seq 1 "$REPEATS"); do
  for scene in $SCENES; do
    for v in "${VARIANTS[@]}"; do
      name=${v%%|*}; flags=${v#*|}
      out=$ROOT/$scene/${name}_run$k
      done_n=$((done_n + 1))
      if [ -f "$out/run_summary.json" ]; then echo "[$done_n/$total] skip $out"; continue; fi
      mkdir -p "$out"
      s=$(date +%s)
      python train.py -s "data/$scene" -m "$out" --test_hold 8 $flags > "$out/train.log" 2>&1 \
        || echo "  FAILED (see $out/train.log)"
      ran=$((ran + 1)); now=$(date +%s)
      avg=$(( (now - t0) / ran )); left=$(( (total - done_n) * avg ))
      echo "[$done_n/$total] $scene $name run$k: $((now - s))s | ETA $(date -d "@$((now + left))" '+%a %H:%M') ($((left / 60)) min left)"
      grep -h "\[E1\]" "$out/train.log" | tail -1
    done
  done
  python scripts/compare_spawn.py --root "$ROOT" > /dev/null && echo "tables updated after pass $k: $ROOT/e1_summary.md"
done
echo "ALL DONE $(date)"
