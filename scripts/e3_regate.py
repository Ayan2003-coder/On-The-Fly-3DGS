#!/usr/bin/env python3
"""E3: apply the overlap gate (--e3_max_overlap_pct) to finished atlas runs, without retraining.

A merge is withdrawn when the keyframes posed by both maps end up further apart than the threshold
(median, % of the main map's extent). Rewrites each run's e3_atlas.json (original kept as e3_atlas.orig.json)
with the satellite marked not merged and ate_merged recomputed from the saved exports.

    python scripts/e3_regate.py --root results/E3_baseline --data data [--max_overlap_pct 2.0]
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scene.e3_tools import load_export, centre, gt_centres, ate, apply_sim3_w2c  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/E3_baseline")
ap.add_argument("--data", default="data")
ap.add_argument("--max_overlap_pct", type=float, default=2.0)
a = ap.parse_args()

changed = 0
for p in sorted(glob.glob(os.path.join(a.root, "**", "e3_atlas.json"), recursive=True)):
    run = os.path.dirname(p)
    orig = os.path.join(run, "e3_atlas.orig.json")
    rep = json.load(open(orig if os.path.exists(orig) else p))  # always gate from the original decisions
    if "error" in rep:
        continue
    withdrawn = []
    for r in rep.get("satellites", []):
        o = r.get("overlap")
        if r.get("accepted") and o and o["frames"] >= 3 and o["median_pct_of_extent"] > a.max_overlap_pct:
            r["accepted"] = False
            r["reason"] = (f"maps disagree on {o['frames']} shared keyframes (median "
                           f"{o['median_pct_of_extent']:.2f}% > {a.max_overlap_pct}% of extent)")
            withdrawn.append(r["id"])
    if not withdrawn and not os.path.exists(orig):
        continue
    # ATE of the merged trajectory with only the satellites that stay merged
    scene = os.path.relpath(os.path.dirname(os.path.dirname(run)), a.root)
    gt = gt_centres(os.path.join(a.data, scene))
    mp = os.path.join(run, "e3_export.npz")
    if gt and os.path.exists(mp):
        M = load_export(mp)
        merged_c = {n: centre(M["Rt"][j]) for j, n in enumerate(M["names"])}
        for r in rep["satellites"]:
            sp = os.path.join(run, f"sat{r['id']}", "e3_export.npz")
            if r.get("accepted") and os.path.exists(sp):
                S = load_export(sp)
                sim = {"s": r["s"], "R": np.asarray(r["R"]), "t": np.asarray(r["t"])}
                for j, n in enumerate(S["names"]):
                    if n not in merged_c:
                        merged_c[n] = centre(apply_sim3_w2c(sim, S["Rt"][j]))
        rep["ate_merged"], rep["ate_merged_frames"] = ate(merged_c, gt)
    rep["regate_max_overlap_pct"] = a.max_overlap_pct
    if not os.path.exists(orig):
        shutil.copy(p, orig)
    json.dump(rep, open(p, "w"), indent=1, default=float)
    if withdrawn:
        changed += 1
        print(f"{run}: withdrew merge of sat{', sat'.join(map(str, withdrawn))}")
print(f"{changed} runs changed. Now rerun: python scripts/e3_summary.py --root {a.root} --data {a.data}")
