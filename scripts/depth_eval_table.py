"""Table of depth_eval.json (test-view geometry vs TUM sensor depth) per scene and variant, mean over runs.
    python scripts/depth_eval_table.py --root results/E4_depth
"""
import argparse, glob, json, os, re
from collections import defaultdict
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/E4")
a = ap.parse_args()
COLS = [("psnr", "PSNR", 2), ("absrel", "AbsRel", 3), ("absrel_view", "AbsRel(view)", 3), ("ssi", "shape", 3),
        ("delta125", "d<1.25", 3), ("front", "front", 3), ("behind", "behind", 3), ("empty", "empty", 3),
        ("abs_drift", "|drift|", 3), ("mono_ssi", "mono shape", 3), ("mono_better", "mono better", 3),
        ("lm_absrel", "landmark AbsRel", 3)]
CORR = ["absrel", "absrel_view", "ssi", "front", "behind", "empty", "abs_drift"]
res = defaultdict(lambda: defaultdict(list))
for p in sorted(glob.glob(os.path.join(a.root, "**", "depth_eval.json"), recursive=True)):
    rel = os.path.relpath(os.path.dirname(p), a.root)
    scene, var = os.path.dirname(rel), re.sub(r"_run\d+$", "", os.path.basename(rel))
    res[scene][var].append(json.load(open(p))["summary"])
f = lambda x, d: "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"
print("## Test-view geometry vs sensor depth (evaluation only)\n")
print("| scene | variant | runs | " + " | ".join(c[1] for c in COLS) + " |")
print("|" + "---|" * (len(COLS) + 3))
for scene in sorted(res):
    for var in sorted(res[scene]):
        S = res[scene][var]
        vals = [np.nanmean([s.get(k, np.nan) for s in S]) for k, _, _ in COLS]
        print(f"| {os.path.basename(scene)} | {var} | {len(S)} | " + " | ".join(f(v, d) for v, (_, _, d) in zip(vals, COLS)) + " |")
print("\n## Correlation of each error with per-view PSNR (negative = this error explains the PSNR loss)\n")
print("| scene | variant | " + " | ".join(CORR) + " |")
print("|" + "---|" * (len(CORR) + 2))
for scene in sorted(res):
    for var in sorted(res[scene]):
        S = res[scene][var]
        print(f"| {os.path.basename(scene)} | {var} | " + " | ".join(
            f(np.nanmean([s["corr_psnr"].get(k, np.nan) for s in S]), 2) for k in CORR) + " |")
