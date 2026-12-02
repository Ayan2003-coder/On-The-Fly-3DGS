#!/usr/bin/env python3
"""E3: redo the satellite -> main merge offline from the exported keyframes (no retraining).

    python scripts/e3_merge.py -m results/E3_smoke -s data/TUM/rgbd_dataset_freiburg3_long_office_household
        [--k 5] [--min_cossim 0.82] [--min_matches 20] [--tau 0.05] [--min_inliers 50] [--ply]

Needs <model>/e3_export.npz (main map) and <model>/sat*/e3_export.npz, written by a run with --e3_satellites.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scene.e3_tools import (load_export, estimate_sim3, diag_line, centre, gt_centres, sim3_error, ate,  # noqa: E402
                            apply_sim3_w2c, merge_hierarchies, overlap_consistency)

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model", required=True)
ap.add_argument("-s", "--source", required=True)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--min_cossim", type=float, default=0.82)
ap.add_argument("--min_matches", type=int, default=20)
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--tau", type=float, default=0.05)
ap.add_argument("--min_inliers", type=int, default=50)
ap.add_argument("--ply", action="store_true", help="also write merged_hierarchy.ply")
a = ap.parse_args()

main = load_export(os.path.join(a.model, "e3_export.npz"))
main_c = {n: centre(main["Rt"][j]) for j, n in enumerate(main["names"])}
gt = gt_centres(a.source)
print(f"main map: {len(main_c)} keyframes, {sum(n in gt for n in main_c)} with GT ({len(gt)} images with GT)")
merged_c = dict(main_c)
cur_ply = os.path.join(a.model, "hierarchy.ply")
out = []
for path in sorted(glob.glob(os.path.join(a.model, "sat*", "e3_export.npz"))):
    sid = os.path.basename(os.path.dirname(path))
    E = load_export(path)
    sat_c = {n: centre(E["Rt"][j]) for j, n in enumerate(E["names"])}
    res = estimate_sim3(main, E, a.k, a.min_cossim, a.min_matches, a.iters, a.tau, a.min_inliers)
    print(f"{sid}: {diag_line(res['diag'])}")
    r = {"sat": sid, **{k: v for k, v in res.items() if k not in ("inlier_mask", "diag")}}
    if not res["accepted"]:
        print(f"{sid}: NOT merged ({res.get('reason')}; {res.get('inliers', 0)} inliers of {res.get('pairs', 0)})")
        out.append(r)
        continue
    msg = (f"{sid}: merged, s={res['s']:.4f}, {res['inliers']}/{res['pairs']} inliers over "
           f"{res['inlier_keyframes_moved']} satellite / {res['inlier_keyframes_ref']} main keyframes")
    if gt:
        v = sim3_error(res, main_c, sat_c, gt)
        r["vs_gt"] = v
        if v:
            msg += (f"; vs GT: rotation {v['rotation_deg']:.3f} deg, scale {v['scale_error_pct']:.2f}%, "
                    f"position {v['position_error_mean_pct_of_extent']:.2f}% of map extent "
                    f"(GT frames: main {v['gt_frames_ref']}, satellite {v['gt_frames_moved']})")
    print(msg)
    o = overlap_consistency(res, main_c, sat_c)
    r["overlap"] = o
    if o:
        print(f"{sid}: {o['frames']} keyframes in both maps, centre distance after merge median "
              f"{o['median_pct_of_extent']:.2f}% / p90 {o['p90_pct_of_extent']:.2f}% of map extent")
    for n, Rt in zip(E["names"], E["Rt"]):
        if n not in main_c:
            merged_c[n] = centre(apply_sim3_w2c(res, Rt))
    if a.ply:
        sat_ply = os.path.join(os.path.dirname(path), "hierarchy.ply")
        if os.path.exists(sat_ply) and os.path.exists(cur_ply):
            dst = os.path.join(a.model, "merged_hierarchy.ply")
            r["merge_nodes"] = merge_hierarchies(cur_ply, sat_ply, res, dst)
            cur_ply = dst
    out.append(r)
if gt:
    am, nm = ate(main_c, gt)
    ag, ng = ate(merged_c, gt)
    print(f"ATE main {am:.4f} ({nm} kf), merged {ag:.4f} ({ng} kf)")
json.dump(out, open(os.path.join(a.model, "e3_merge_offline.json"), "w"), indent=1, default=float)
