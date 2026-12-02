"""Sharpness-weighted training: per-view effect split by the test view's own relative sharpness.
Test views are ranked by r = S / median(S of the +-W neighbouring images in the capture), S = Laplacian variance of
the ground-truth image (8% border cropped), and split into tertiles. For each scene and variant, every test frame is
averaged over runs and compared with the same frame under the baseline.
    python scripts/sharp_tertiles.py --root results/E5 --baseline i3dgs
"""
import argparse, glob, json, os, re, statistics as st
from collections import defaultdict
import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/E5")
ap.add_argument("--baseline", default="i3dgs")
ap.add_argument("--data", default="data")
ap.add_argument("--window", type=int, default=5)
a = ap.parse_args()

runs = defaultdict(lambda: defaultdict(list))
for p in sorted(glob.glob(os.path.join(a.root, "**", "run_summary.json"), recursive=True)):
    rel = os.path.relpath(os.path.dirname(p), a.root)
    scene, var = os.path.dirname(rel), re.sub(r"_run\d+$", "", os.path.basename(rel))
    runs[scene][var].append({r["name"]: r for r in json.load(open(p)).get("frames", [])})


def lapvar(path):
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return np.nan
    h, w = g.shape
    c = g[int(.08 * h):int(.92 * h), int(.08 * w):int(.92 * w)]
    return float(cv2.Laplacian(c, cv2.CV_64F).var())


def rel_sharpness(scene, names):
    d = os.path.join(a.data, scene, "images")
    allnames = sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg"))
    pos = {n: i for i, n in enumerate(allnames)}
    out, cache = {}, {}
    for n in names:
        if n not in pos:
            continue
        i = pos[n]
        win = allnames[max(0, i - a.window):i + a.window + 1]
        for m in win:
            if m not in cache:
                cache[m] = lapvar(os.path.join(d, m))
        out[n] = cache[n] / max(np.nanmedian([cache[m] for m in win]), 1e-12)
    return out


def sign_p(w, l):
    from math import comb
    n = w + l
    if n == 0:
        return float("nan")
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def mean_frames(rs, key):
    names = set.intersection(*[set(r) for r in rs])
    return {n: st.mean(r[n][key] for r in rs) for n in names if all(key in r[n] for r in rs)}


print(f"## Sharpness-weighted training vs {a.baseline}: per test view, split by the view's relative sharpness\n")
print("Positive = better (dPSNR, dPSNR_edge: variant - baseline; dLPIPS: baseline - variant). Frames averaged over runs.\n")
print("| scene | variant | runs | views | tertile | r range | dPSNR | dLPIPS | dPSNR_edge | PSNR better | p |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for scene in sorted(runs):
    if a.baseline not in runs[scene]:
        continue
    base = runs[scene][a.baseline]
    bP, bL, bE = (mean_frames(base, k) for k in ("PSNR", "LPIPS", "PSNR_edge"))
    r = rel_sharpness(scene, list(bP))
    for var in sorted(v for v in runs[scene] if v != a.baseline):
        R = runs[scene][var]
        vP, vL, vE = (mean_frames(R, k) for k in ("PSNR", "LPIPS", "PSNR_edge"))
        names = sorted((n for n in bP if n in vP and n in r and not np.isnan(r[n])), key=lambda n: r[n])
        if len(names) < 3:
            continue
        thirds = np.array_split(np.array(names), 3)
        for lab, grp in [("all", names)] + list(zip(["blurriest", "middle", "sharpest"], thirds)):
            grp = list(grp)
            dP = [vP[n] - bP[n] for n in grp]
            dL = [bL[n] - vL[n] for n in grp if n in vL and n in bL and not np.isnan(vL[n]) and not np.isnan(bL[n])]
            dE = [vE[n] - bE[n] for n in grp if n in vE and n in bE]
            w, l = sum(x > 0 for x in dP), sum(x < 0 for x in dP)
            rr = f"{r[grp[0]]:.2f}-{r[grp[-1]]:.2f}"
            print(f"| {os.path.basename(scene)} | {var} | {len(R)}+{len(base)} | {len(grp)} | {lab} | {rr} | {np.mean(dP):+.3f} | "
                  f"{(np.mean(dL) if dL else float('nan')):+.4f} | {(np.mean(dE) if dE else float('nan')):+.3f} | {w}/{len(grp)} | {sign_p(w, l):.3f} |")
