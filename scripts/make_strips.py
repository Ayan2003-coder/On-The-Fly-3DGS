#!/usr/bin/env python3
"""Report figures: per scene, the 5 test views where a method improves most over i3dgs.
Each set is one row  GT | i3dgs | method  (full frames, with a box) and below it the same three cropped to
the region where the method's error drops most. One PNG per scene and method.

E1 (separate runs, rendered by the runs themselves):
    <e1_root>/<scene>/<base>_run*/  vs  <e1_root>/<scene>/<method>_run*/   (test_images/ + run_summary.json)
    views ranked by the per-view LPIPS gain averaged over all runs (PSNR if LPIPS missing); run 1 is shown.
E2 (same model, stale vs corrected CPU nodes, written by the paired evaluation):
    <e2_root>/**/paired_images/index.json + *_compare.png ; ranked by PSNR gain of the corrected render.

    python make_strips.py --e1_root results/E1_mip360 --e2_root results --out strips
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--e1_root", default="results/E1_mip360")
ap.add_argument("--e1_base", default="clip")
ap.add_argument("--e1_method", default="stretch_eq")
ap.add_argument("--e1_label", default="E1")
ap.add_argument("--e1_prefix", default="e1")
ap.add_argument("--skip_e2", action="store_true")
ap.add_argument("--e2_root", default="results")
ap.add_argument("--data", default="data")
ap.add_argument("--e2_skip", default=r"(^|_)e1", help="regex on the run folder name; matching runs are not used for E2 "
                "(their stale column would not be i3dgs's own spawning)")
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--width", type=int, default=1800, help="width of each row in pixels")
ap.add_argument("--out", default="strips", help="folder for all PNGs, named e1_<scene>.png / e2_<scene>.png")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
RED, BLACK, WHITE = (0, 0, 255), (0, 0, 0), (255, 255, 255)


def label(img, text, org=(8, 28), scale=0.75):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, RED, 2, cv2.LINE_AA)


def crop_box(gt, base, meth, frac=0.28):
    """Window (x, y, w, h) where the method's absolute error is lower than the baseline's by the most."""
    g, b, m = (x.astype(np.float32) / 255 for x in (gt, base, meth))
    gain = (np.abs(b - g) - np.abs(m - g)).mean(-1)
    H, W = gain.shape
    w, h = int(W * frac), int(H * frac)
    s = cv2.boxFilter(gain, -1, (w, h), normalize=True, borderType=cv2.BORDER_CONSTANT)
    s[:h // 2], s[H - h // 2:], s[:, :w // 2], s[:, W - w // 2:] = -1e9, -1e9, -1e9, -1e9
    cy, cx = np.unravel_index(np.argmax(s), s.shape)
    return cx - w // 2, cy - h // 2, w, h


def make_set(title, gt, base, meth, names):
    base = cv2.resize(base, (gt.shape[1], gt.shape[0]))
    meth = cv2.resize(meth, (gt.shape[1], gt.shape[0]))
    x, y, w, h = crop_box(gt, base, meth)
    full, crops = [], []
    for im in (gt, base, meth):
        f = im.copy()
        cv2.rectangle(f, (x, y), (x + w, y + h), (0, 255, 255), max(2, gt.shape[1] // 250))
        full.append(f)
        crops.append(cv2.resize(im[y:y + h, x:x + w], (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_CUBIC))
    rows = [np.concatenate(full, 1), np.concatenate(crops, 1)]
    rows = [cv2.resize(r, (a.width, int(r.shape[0] * a.width / r.shape[1])), interpolation=cv2.INTER_AREA) for r in rows]
    cw = a.width // 3
    bar = np.full((34, a.width, 3), 255, np.uint8)
    for i, nm in enumerate(names):
        cv2.putText(bar, nm, (8 + i * cw, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, RED if i else BLACK, 2, cv2.LINE_AA)
    head = np.full((38, a.width, 3), 235, np.uint8)
    cv2.putText(head, title, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.72, BLACK, 2, cv2.LINE_AA)
    return np.concatenate([head, bar] + rows + [np.full((14, a.width, 3), 255, np.uint8)], 0)


def gt_image(scene, name, shape):
    for p in (os.path.join(a.data, scene, "images", name), ):
        im = cv2.imread(p)
        if im is not None:
            return cv2.resize(im, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    return None


# ---------------------------------------------------------------------------------------------- E1
def frames(run):
    try:
        return {r["name"]: r for r in json.load(open(os.path.join(run, "run_summary.json")))["frames"]}
    except Exception:
        return {}


def e1():
    scenes = sorted({os.path.relpath(os.path.dirname(p), a.e1_root)
                     for p in glob.glob(os.path.join(a.e1_root, "**", f"{a.e1_base}_run*"), recursive=True)})
    for scene in scenes:
        d = os.path.join(a.e1_root, scene)
        runs_b = sorted(glob.glob(os.path.join(d, f"{a.e1_base}_run*")))
        runs_m = sorted(glob.glob(os.path.join(d, f"{a.e1_method}_run*")))
        if not runs_b or not runs_m:
            continue
        fb = [frames(r) for r in runs_b]
        fm = [frames(r) for r in runs_m]
        names = set.intersection(*[set(f) for f in fb + fm]) if fb and fm else set()
        metric = "LPIPS" if all(not np.isnan(f[n].get("LPIPS", np.nan)) for f in fb for n in list(names)[:3]) else "PSNR"
        gain = {}
        for n in names:
            vb = [f[n][metric] for f in fb]
            vm = [f[n][metric] for f in fm]
            gain[n] = (st.mean(vb) - st.mean(vm)) if metric == "LPIPS" else (st.mean(vm) - st.mean(vb))
        rb, rm = runs_b[0], runs_m[0]
        sets = []
        for n in sorted(gain, key=gain.get, reverse=True):
            pb, pm = os.path.join(rb, "test_images", n), os.path.join(rm, "test_images", n)
            ib, im = cv2.imread(pb), cv2.imread(pm)
            if ib is None or im is None:
                continue
            g = gt_image(scene, n, ib.shape)
            if g is None:
                continue
            b1, m1 = frames(rb)[n], frames(rm)[n]
            txt = lambda r: f"{r['PSNR']:.2f} dB / LPIPS {r['LPIPS']:.3f}" if "LPIPS" in r else f"{r['PSNR']:.2f} dB"
            sets.append(make_set(f"{scene} | {n} | mean {metric} gain over {len(fb)}+{len(fm)} runs: {gain[n]:+.4f}",
                                 g, ib, im, ["ground truth", f"i3dgs: {txt(b1)}",
                                             f"{a.e1_label}: {txt(m1)}"]))
            if len(sets) == a.k:
                break
        if sets:
            out = os.path.join(a.out, f"{a.e1_prefix}_{os.path.basename(scene)}.png")
            cv2.imwrite(out, np.concatenate(sets, 0))
            print(f"E1 {scene}: {len(sets)} sets -> {out}")


# ---------------------------------------------------------------------------------------------- E2
def e2():
    by_scene = defaultdict(dict)
    for idx in glob.glob(os.path.join(a.e2_root, "**", "paired_images", "index.json"), recursive=True):
        m = re.search(r"((?:TUM|MipNeRF360|ETH3D|StaticHikes)/[^/]+)", idx)
        scene = m.group(1) if m else os.path.dirname(os.path.dirname(idx))
        for e in json.load(open(idx)):
            cols = e["columns"]
            if "stale" not in cols:
                continue
            corr = next((c for c in ("geometry_sh", "geometry+sh", "geometry") if c in cols),
                        next((c for c in cols if c not in ("ground truth", "stale") and not c.endswith("_fused")), None))
            if corr is None:
                continue
            g = e["psnr"][corr] - e["psnr"]["stale"]
            path = os.path.join(os.path.dirname(idx), e["image"])
            run = os.path.relpath(os.path.dirname(os.path.dirname(idx)), a.e2_root)
            if re.search(a.e2_skip, os.path.basename(os.path.dirname(os.path.dirname(idx)))):
                continue
            key = e["frame"]
            if key not in by_scene[scene] or by_scene[scene][key][0] < g:
                by_scene[scene][key] = (g, path, cols, corr, e["psnr"], run)
    for scene, entries in sorted(by_scene.items()):
        sets = []
        for frame, (g, path, cols, corr, ps, run) in sorted(entries.items(), key=lambda kv: -kv[1][0])[:a.k]:
            img = cv2.imread(path)
            if img is None:
                continue
            w = img.shape[1] // len(cols)
            col = lambda c: img[:, cols.index(c) * w:(cols.index(c) + 1) * w]
            sets.append(make_set(f"{scene} | {frame} | {run} | PSNR gain {g:+.2f} dB",
                                 col("ground truth"), col("stale"), col(corr),
                                 ["ground truth", f"i3dgs (stale): {ps['stale']:.2f} dB",
                                  f"E2 (corrected): {ps[corr]:.2f} dB"]))
        if sets:
            out = os.path.join(a.out, f"e2_{os.path.basename(scene)}.png")
            cv2.imwrite(out, np.concatenate(sets, 0))
            print(f"E2 {scene}: {len(sets)} sets -> {out}")
    if not by_scene:
        print(f"E2: no paired_images/index.json under {a.e2_root}")


e1()
if not a.skip_e2:
    e2()
