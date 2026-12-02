#!/usr/bin/env bash
cd /home/dayan/3dvis/proj/i3dgs || exit 1
for k in 4; do for scene in MipNeRF360/bonsai; do
  out=results/E1_mip360/$scene/clip_s3_run$k
  [ -f "$out/run_summary.json" ] && continue; mkdir -p "$out"
  python train.py -s data/$scene -m "$out" --test_hold 8 --spawn_mode clip --init_proba_scaler 3 > "$out/train.log" 2>&1 \
    && echo "$(date +%H:%M) $scene run$k done" || echo "$(date +%H:%M) $scene run$k FAILED (see $out/train.log)"
done; done
python scripts/compare_spawn.py --root results/E1_mip360 && echo "ALL DONE"
