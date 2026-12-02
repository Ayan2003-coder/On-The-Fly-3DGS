#!/usr/bin/env python3
"""E3: render the held-out test views from the merged map (main + accepted satellites), with and without
duplicate removal, and compare with the main map alone. No training.

For every atlas run with at least one accepted merge (after scripts/e3_regate.py):
  merged      main hierarchy + every accepted satellite hierarchy moved by its Sim(3)
  merged_dedup  same, with cross-map duplicate Gaussians removed (E2 Step 3 rule: mutual nearest
              neighbours, Mahalanobis < tau_d, colour difference < tau_c; the weaker copy is made transparent)
Test views (the main run's is_test frames) fall in two groups:
  A  posed by the main map's tracking: rendered at the main pose by main / merged / merged_dedup
  B  not tracked by the main map (forced in at the end, or never registered) but posed by an accepted
     satellite: main renders at its forced pose (if any), merged / merged_dedup at the satellite pose
Exposure compensation is not saved with the models, so no variant uses it; the comparison is paired.

    python scripts/e3_eval_merged.py --root results/E3_baseline --data data [--worker 0 --nworkers 4]
    python scripts/e3_eval_merged.py --root results/E3_baseline --summary      # after all workers finished
"""
import argparse
import glob
import json
import os
import re
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/E3_baseline")
ap.add_argument("--data", default="data")
ap.add_argument("--worker", type=int, default=0)
ap.add_argument("--nworkers", type=int, default=1)
ap.add_argument("--tau_d", type=float, default=1.0)
ap.add_argument("--tau_c", type=float, default=0.1)
ap.add_argument("--redo", action="store_true")
ap.add_argument("--keep_ply", action="store_true", help="keep the rebuilt merged PLYs (large)")
ap.add_argument("--summary", action="store_true", help="only aggregate existing e3_merged_eval.json files")
a = ap.parse_args()


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def runs_with_merges():
    out = []
    for p in sorted(glob.glob(os.path.join(a.root, "**", "e3_atlas.json"), recursive=True)):
        run = os.path.dirname(p)
        rep = load(p) or {}
        acc = [s for s in rep.get("satellites", []) if s.get("accepted")]
        if acc and os.path.exists(os.path.join(run, "hierarchy.ply")):
            out.append((run, acc))
    return out


# ------------------------------------------------------------------------------------------------
def summarise():
    rows = []
    for p in sorted(glob.glob(os.path.join(a.root, "**", "e3_merged_eval.json"), recursive=True)):
        r = load(p)
        if r:
            rows.append(r)
    if not rows:
        sys.exit("no e3_merged_eval.json found")
    V = ["main", "merged", "merged_dedup"]

    def mean(v):
        v = [x for x in v if x is not None]
        return (st.mean(v), len(v)) if v else (None, 0)

    def fmt(m):
        return "-" if m[0] is None else f"{m[0]:.2f}"

    md = ["# E3: test views rendered from the merged map (no training)\n",
          "PSNR (dB), no exposure compensation in any column. A: views tracked by the main map, rendered at the "
          "main pose. B: views the main map did not track (forced at the end or unregistered) but an accepted "
          "satellite did; main renders forced views at its forced pose, merged maps at the satellite pose.\n",
          "| scene | order | sats merged | dups removed | A views | A main | A merged | A merged+dedup | "
          "B views | B main (forced) | B merged | B merged+dedup |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    allA = {v: [] for v in V}
    allB = {v: [] for v in V}
    for r in rows:
        A = [f for f in r["frames"] if f["group"] == "A"]
        B = [f for f in r["frames"] if f["group"] == "B"]
        for v in V:
            allA[v] += [f[v] for f in A if f.get(v) is not None]
            allB[v] += [f[v] for f in B if f.get(v) is not None]
        md.append(f"| {r['scene']} | {r['order']} | {r['merged_sats']} | {r['duplicates_removed']} | {len(A)} | "
                  + " | ".join(fmt(mean([f.get(v) for f in A])) for v in V) + f" | {len(B)} | "
                  + f"{fmt(mean([f.get('main') for f in B]))} ({sum(f.get('main') is not None for f in B)}) | "
                  + " | ".join(fmt(mean([f.get(v) for f in B])) for v in V[1:]) + " |")
    # paired over all views
    def paired(group, x, y):
        d = [f[y] - f[x] for r in rows for f in r["frames"] if f["group"] == group
             and f.get(x) is not None and f.get(y) is not None]
        return (f"{st.mean(d):+.3f} dB over {len(d)} views, better in {sum(e > 0 for e in d)}/{len(d)}") if d else "-"
    md += ["", "Paired over all runs:",
           f"- A, merged - main: {paired('A', 'main', 'merged')}",
           f"- A, merged+dedup - main: {paired('A', 'main', 'merged_dedup')}",
           f"- A, merged+dedup - merged: {paired('A', 'merged', 'merged_dedup')}",
           f"- B, merged - main at forced pose: {paired('B', 'main', 'merged')}",
           f"- B, merged+dedup - merged: {paired('B', 'merged', 'merged_dedup')}",
           f"- B views with no main render at all (never registered): "
           f"{sum(1 for r in rows for f in r['frames'] if f['group'] == 'B' and f.get('main') is None)}"]
    text = "\n".join(md) + "\n"
    open(os.path.join(a.root, "e3_merged_eval.md"), "w").write(text)
    print(text)


if a.summary:
    summarise()
    sys.exit(0)

# ------------------------------------------------------------------------------------------------
import cv2  # noqa: E402
import torch  # noqa: E402
from fused_ssim import fused_ssim  # noqa: E402
from scene.e3_tools import merge_hierarchies  # noqa: E402
from scene.hierarchy_io import _read_ply, _write_ply  # noqa: E402
from scene.lc_fusion import find_duplicates, weaker  # noqa: E402
from utils import psnr  # noqa: E402


def make_args(scene_dir, run):
    from args import get_args
    argv = sys.argv
    sys.argv = ["train.py", "-s", scene_dir, "-m", run]
    try:
        return get_args()
    finally:
        sys.argv = argv


def load_model(ply, args):
    from scene.scene_model import SceneModel
    return SceneModel.from_scene(ply, args)


@torch.no_grad()
def render(model, Rt, f, width, height):
    Rt = torch.as_tensor(np.asarray(Rt), dtype=torch.float32, device="cuda")
    model.update_f(torch.tensor(float(f), device="cuda"))
    centre = torch.linalg.inv(Rt)[:3, 3]
    model.hierarchy.update_cut_for_test(centre, model.render_tau)
    return model.render(width, height, Rt.T, 1.0)["render"].clamp(0, 1)


def gt_image(path, width, height):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im.shape[1] != width or im.shape[0] != height:
        im = cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(im).permute(2, 0, 1).float().cuda() / 255.0


@torch.no_grad()
def dedup(ply_in, ply_out, n_main):
    v = _read_ply(ply_in)["vertex"].data.copy()
    child = [f for f in v.dtype.names if f.startswith("child_")]
    leaf = np.all(np.stack([v[c] for c in child], -1) < 0, -1) if child else np.ones(len(v), bool)
    idx = np.where(leaf)[0]
    T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().cuda()
    xyz = T(np.stack([v["x"], v["y"], v["z"]], -1)[idx])
    ls = T(np.stack([v[f"scale_{i}"] for i in range(3)], -1)[idx])
    q = T(np.stack([v[f"rot_{i}"] for i in range(4)], -1)[idx])
    dc = T(np.stack([v[f"f_dc_{i}"] for i in range(3)], -1)[idx])
    op = T(v["opacity"][idx].reshape(-1))
    side = torch.from_numpy(idx >= n_main).cuda()
    pa, pb, info = find_duplicates(xyz, ls, q, dc, ~side, side, a.tau_d, a.tau_c)
    kill = weaker(pa, pb, op).cpu().numpy() if len(pa) else np.zeros(0, int)
    v["opacity"][idx[kill]] = -20.0                             # transparent; the hierarchy stays intact
    _write_ply(ply_out, v)
    info["removed"] = int(len(kill))
    return info


def evaluate_run(run, accepted):
    order = os.path.basename(os.path.dirname(run))
    scene = os.path.relpath(os.path.dirname(os.path.dirname(run)), a.root)
    scene_dir = os.path.join(a.data, scene)
    meta = load(os.path.join(run, "metadata.json"))
    reg = load(os.path.join(run, "registration.json"))
    W, H = meta["config"]["width"], meta["config"]["height"]
    main_kf = {k["info"]["name"]: k for k in meta["keyframes"] if "name" in k["info"]}
    status = {r["name"]: r["status"] for r in reg["frames"]}
    tests = [r["name"] for r in reg["frames"] if r["is_test"]]

    # satellite poses of the views the main map did not track, moved into the main frame
    from scene.e3_tools import apply_sim3_w2c
    sat_view = {}
    cur = os.path.join(run, "hierarchy.ply")
    merged_ply = os.path.join(run, "e3_eval_merged.ply")
    n_main = len(_read_ply(cur)["vertex"].data)
    for s in accepted:
        sd = os.path.join(run, f"sat{s['id']}")
        smeta = load(os.path.join(sd, "metadata.json"))
        if not smeta or not os.path.exists(os.path.join(sd, "hierarchy.ply")):
            continue
        sim = {"s": s["s"], "R": np.asarray(s["R"]), "t": np.asarray(s["t"])}
        for k in smeta["keyframes"]:
            n = k["info"].get("name")
            if n in tests and status.get(n) != "keyframe" and n not in sat_view:
                sat_view[n] = (apply_sim3_w2c(sim, np.asarray(k["Rt"])), k.get("f", smeta["config"]["f"]))
        merge_hierarchies(cur, os.path.join(sd, "hierarchy.ply"), sim, merged_ply)
        cur = merged_ply
    if cur != merged_ply:
        return None
    dedup_ply = os.path.join(run, "e3_eval_merged_dedup.ply")
    dinfo = dedup(merged_ply, dedup_ply, n_main)

    args = make_args(scene_dir, run)
    frames = []
    jobs = []
    for n in tests:
        if status.get(n) == "keyframe" and n in main_kf:
            jobs.append((n, "A", main_kf[n]["Rt"], main_kf[n].get("f", meta["config"]["f"]), main_kf[n]))
        elif n in sat_view:
            jobs.append((n, "B", sat_view[n][0], sat_view[n][1], main_kf.get(n)))
    for n, g, *_ in jobs:
        frames.append({"name": n, "group": g, "main_status": status.get(n)})
    gts = {n: gt_image(os.path.join(scene_dir, args.images_dir, n), W, H) for n, *_ in jobs}

    for variant, ply in (("main", os.path.join(run, "hierarchy.ply")), ("merged", merged_ply),
                         ("merged_dedup", dedup_ply)):
        model = load_model(ply, args)
        for fr, (n, g, Rt, f, mk) in zip(frames, jobs):
            if variant == "main":
                if mk is None:                                   # never registered: nothing to render
                    continue
                img = render(model, mk["Rt"], mk.get("f", meta["config"]["f"]), W, H)
            else:
                img = render(model, Rt, f, W, H)
            gt = gts[n]
            fr[variant] = float(psnr(img, gt))
            fr[variant + "_ssim"] = float(fused_ssim(img[None], gt[None], train=False).item())
        del model
        torch.cuda.empty_cache()
    out = {"scene": scene, "order": order, "run": run, "merged_sats": len(accepted),
           "duplicates_removed": dinfo["removed"], "dedup": dinfo, "frames": frames}
    json.dump(out, open(os.path.join(run, "e3_merged_eval.json"), "w"), indent=1)
    if not a.keep_ply:
        for p in (merged_ply, dedup_ply):
            if os.path.exists(p):
                os.remove(p)
    return out


todo = runs_with_merges()
mine = [x for i, x in enumerate(todo) if i % a.nworkers == a.worker]
print(f"{len(todo)} runs with accepted merges; worker {a.worker} takes {len(mine)}")
for k, (run, acc) in enumerate(mine):
    if not a.redo and os.path.exists(os.path.join(run, "e3_merged_eval.json")):
        print(f"[{k + 1}/{len(mine)}] skip {run}")
        continue
    try:
        r = evaluate_run(run, acc)
        if r:
            A = [f for f in r["frames"] if f["group"] == "A"]
            B = [f for f in r["frames"] if f["group"] == "B"]
            m = lambda fs, v: (f"{st.mean([f[v] for f in fs if v in f]):.2f}" if any(v in f for f in fs) else "-")
            print(f"[{k + 1}/{len(mine)}] {run}: {r['duplicates_removed']} duplicates removed | "
                  f"A ({len(A)}) main {m(A, 'main')} merged {m(A, 'merged')} dedup {m(A, 'merged_dedup')} | "
                  f"B ({len(B)}) main {m(B, 'main')} merged {m(B, 'merged')} dedup {m(B, 'merged_dedup')}",
                  flush=True)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[{k + 1}/{len(mine)}] FAILED {run}: {type(e).__name__}: {e}", flush=True)
