#!/usr/bin/env python3
"""Diagnostic: is a bad test-view render caused by its POSE or by the GEOMETRY?

For every held-out test view of a finished run (saved model, nothing retrained) we render:
  saved      at the pose the pipeline tracked, no colour correction
  saved+col  same, with a per-view affine colour fitted to the ground truth in closed form
             (removes exposure differences, which the saved model does not keep)
  refined    pose refined photometrically with the Gaussians frozen (6D rotation + translation,
             jointly with the affine colour), `--steps` Adam steps; the standard test-time pose
             optimisation of unposed NVS
  gt         at the ground-truth pose (TUM motion capture via sparse/0), moved into the map frame
             with a Sim(3) fitted on the training keyframes' camera centres; + affine colour
Plus the sharpness of the ground-truth image (variance of the Laplacian) to check for motion blur.

Reading: refined >> saved+col  -> the test poses are off (tracking / matching);
         refined ~ saved+col and both low -> the geometry is wrong (pose priors will not help);
         gt < refined -> the map itself is distorted (drift / scale) relative to the true trajectory.

    python scripts/diag_testviews.py --runs results/E12/TUM/rgbd_dataset_freiburg3_long_office_household/i3dgs_run1 \
        [more run dirs ...] [--data data] [--steps 200] [--save_images 6]
Writes <run>/diag_testviews.json and prints a summary; all runs together in diag_testviews.md (cwd).
"""
import argparse
import json
import math
import os
import re
import statistics as st
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fused_ssim import fused_ssim  # noqa: E402
from utils import sixD2mtx, psnr  # noqa: E402
from scene.e3_tools import apply_sim3_w2c, centre  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--data", default="data")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--lr_rot", type=float, default=2e-4, help="Adam lr on the 6D rotation")
ap.add_argument("--lr_trans", type=float, default=2e-4, help="Adam lr on translation, times the scene scale")
ap.add_argument("--lr_col", type=float, default=2e-3)
ap.add_argument("--save_images", type=int, default=6, help="save GT|saved|refined|gt-pose strips for the N views that change most")
ap.add_argument("--out", default="diag_testviews.md")
a = ap.parse_args()


def make_args(scene_dir, run):
    from args import get_args
    argv = sys.argv
    sys.argv = ["train.py", "-s", scene_dir, "-m", run]
    try:
        return get_args()
    finally:
        sys.argv = argv


def scene_of(run):
    m = re.search(r"((?:TUM|MipNeRF360)/[^/]+)", run)
    return m.group(1) if m else None


def gt_image(path, W, H):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        return None
    if im.shape[1] != W or im.shape[0] != H:
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
    sharp = float(cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().cuda() / 255.0, sharp


def fit_colour(img, gt):
    """Closed-form per-channel affine fit gt ~ a*img + b; returns the corrected image."""
    out = torch.empty_like(img)
    for c in range(3):
        x, y = img[c].reshape(-1), gt[c].reshape(-1)
        A = torch.stack([x, torch.ones_like(x)], 1)
        sol = torch.linalg.lstsq(A, y[:, None]).solution[:, 0]
        out[c] = (sol[0] * img[c] + sol[1])
    return out.clamp(0, 1)


def render(model, Rt, f, W, H):
    model.update_f(torch.as_tensor(float(f), device="cuda").reshape(1))
    return model.render(W, H, Rt.T, 1.0)["render"].clamp(0, 1)


def to_Rt(r6, t):
    Rt = torch.eye(4, device="cuda")
    Rt[:3, :3] = sixD2mtx(r6)
    Rt[:3, 3] = t
    return Rt


def rot_deg(Ra, Rb):
    c = ((Ra.T @ Rb).trace() - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


def umeyama(src, dst):
    """dst ~ s R src + t (numpy)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    d = np.sign(np.linalg.det(U @ Vt))
    E = np.diag([1, 1, d])
    R = U @ E @ Vt
    s = float((sig * np.diag(E)).sum() / S.var(0).sum())
    return {"s": s, "R": R, "t": mu_d - s * R @ mu_s}


class frozen_cut:
    """During pose refinement: settle the hierarchy cut once at the starting pose, then stop cut updates
    (they write the active Gaussians in place, which breaks backward) and render from cloned parameters."""
    def __init__(self, model, Rt0):
        self.model, self.Rt0 = model, Rt0

    def __enter__(self):
        m = self.model
        with torch.no_grad():
            c = -(self.Rt0[:3, :3].T @ self.Rt0[:3, 3])
            m.hierarchy.update_cut_for_test(c, m.render_tau)
        self.orig_prep, self.orig_mode = m._prepare_render_params, m.inference_mode
        orig = self.orig_prep

        def prep(*args, **kw):
            p = orig(*args, **kw)
            return None if p is None else tuple(x.detach().clone() for x in p)
        m._prepare_render_params = prep
        m.inference_mode = False
        return self

    def __exit__(self, *exc):
        self.model._prepare_render_params = self.orig_prep
        self.model.inference_mode = self.orig_mode


def refine(model, Rt0, f, gt, W, H, scale):
    with frozen_cut(model, Rt0):
        return _refine(model, Rt0, f, gt, W, H, scale)


def _refine(model, Rt0, f, gt, W, H, scale):
    r6 = torch.nn.Parameter(Rt0[:3, :2].clone())
    t = torch.nn.Parameter(Rt0[:3, 3].clone())
    col = torch.nn.Parameter(torch.eye(3, 4, device="cuda"))
    opt = torch.optim.Adam([{"params": [r6], "lr": a.lr_rot},
                            {"params": [t], "lr": a.lr_trans * scale},
                            {"params": [col], "lr": a.lr_col}])
    best = (float("inf"), Rt0.clone())
    for _ in range(a.steps):
        opt.zero_grad()
        Rt = to_Rt(r6, t)
        img = render(model, Rt, f, W, H)
        img = (col[:, :3] @ img.reshape(3, -1) + col[:, 3:]).reshape(3, H, W)
        loss = 0.8 * (img - gt).abs().mean() + 0.2 * (1 - fused_ssim(img[None], gt[None]))
        loss.backward()
        opt.step()
        if loss.item() < best[0]:
            best = (loss.item(), Rt.detach().clone())
    return best[1]


def run_one(run):
    from scene.scene_model import SceneModel
    scene = scene_of(run)
    scene_dir = os.path.join(a.data, scene)
    meta = json.load(open(os.path.join(run, "metadata.json")))
    W, H = meta["config"]["width"], meta["config"]["height"]
    f0 = meta["config"]["f"]
    args = make_args(scene_dir, run)
    model = SceneModel.from_scene(run, args)
    kfs = [k for k in meta["keyframes"] if "name" in k["info"]]
    tests = [k for k in kfs if k["info"].get("is_test")]
    train = [k for k in kfs if not k["info"].get("is_test")]
    cs = np.stack([centre(k["Rt"]) for k in train])
    scale = float(np.median(np.linalg.norm(cs - cs.mean(0), axis=1)))

    # ground truth: info["gt_Rt"] (from sparse/0) where the dataset provides it
    sim = None
    gt_train = [(centre(k["info"]["gt_Rt"]), centre(k["Rt"])) for k in train if "gt_Rt" in k["info"]]
    if len(gt_train) >= 4:
        sim = umeyama(np.stack([g for g, _ in gt_train]), np.stack([m for _, m in gt_train]))

    try:
        inrun = {r["name"]: float(r["PSNR"]) for r in json.load(open(os.path.join(run, "run_summary.json")))["frames"]}
    except Exception:
        inrun = {}
    rows, imgs = [], []
    for k in tests:
        name = k["info"]["name"]
        g = gt_image(os.path.join(scene_dir, args.images_dir, name), W, H)
        if g is None:
            continue
        gt, sharp = g
        f = f0   # the scene focal (what i3dgs renders with); a keyframe's stored f can be its stale initial estimate
        Rt0 = torch.tensor(k["Rt"], dtype=torch.float32, device="cuda")
        r = {"name": name, "sharpness": sharp}
        if name in inrun:
            r["inrun"] = inrun[name]
        with torch.no_grad():
            img0 = render(model, Rt0, f, W, H)
            r["saved"] = float(psnr(img0, gt))
            img0c = fit_colour(img0, gt)
            r["saved_col"] = float(psnr(img0c, gt))
        with torch.enable_grad():
            Rt1 = refine(model, Rt0, f, gt, W, H, scale)
        with torch.no_grad():
            img1 = fit_colour(render(model, Rt1, f, W, H), gt)
            r["refined"] = float(psnr(img1, gt))
            R0, R1 = Rt0[:3, :3].cpu().numpy(), Rt1[:3, :3].cpu().numpy()
            r["refine_rot_deg"] = rot_deg(R0, R1)
            r["refine_trans_pct"] = 100 * float(np.linalg.norm(centre(Rt0.cpu().numpy()) - centre(Rt1.cpu().numpy()))) / scale
            img2 = None
            if sim is not None and "gt_Rt" in k["info"]:
                Rg = torch.tensor(apply_sim3_w2c(sim, np.asarray(k["info"]["gt_Rt"])), dtype=torch.float32, device="cuda")
                img2 = fit_colour(render(model, Rg, f, W, H), gt)
                r["gt"] = float(psnr(img2, gt))
                r["saved_vs_gt_rot_deg"] = rot_deg(R0, Rg[:3, :3].cpu().numpy())
                r["saved_vs_gt_trans_pct"] = 100 * float(np.linalg.norm(centre(Rt0.cpu().numpy()) - centre(Rg.cpu().numpy()))) / scale
        rows.append(r)
        imgs.append((r["refined"] - r["saved_col"], name, gt, img0c, img1, img2))
        print(f"  {name}: in-run {r.get('inrun', float('nan')):.2f} | saved {r['saved']:.2f} | +colour {r['saved_col']:.2f} | refined {r['refined']:.2f} "
              f"(moved {r['refine_rot_deg']:.2f} deg, {r['refine_trans_pct']:.2f}% of scene)"
              + (f" | gt pose {r['gt']:.2f}" if "gt" in r else ""), flush=True)

    # strips of the views that change most
    if a.save_images:
        od = os.path.join(run, "diag_images")
        os.makedirs(od, exist_ok=True)
        to8 = lambda x: cv2.cvtColor((x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        for gain, name, gt, i0, i1, i2 in sorted(imgs, key=lambda x: -x[0])[:a.save_images]:
            cols = [gt, i0, i1] + ([i2] if i2 is not None else [])
            labels = ["ground truth", "saved pose", "refined pose", "GT pose"][:len(cols)]
            strip = np.concatenate([to8(c) for c in cols], 1)
            for j, lab in enumerate(labels):
                cv2.putText(strip, lab, (8 + j * W, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(od, f"{gain:+.2f}dB_{os.path.splitext(name)[0]}.png"), strip)

    def m(key):
        v = [r[key] for r in rows if key in r]
        return (st.mean(v), len(v)) if v else (float("nan"), 0)

    sharp = np.array([r["sharpness"] for r in rows])
    gain = np.array([r["refined"] - r["saved_col"] for r in rows])
    corr = float(np.corrcoef(sharp, gain)[0, 1]) if len(rows) > 2 else float("nan")
    summ = {"run": run, "views": len(rows), "inrun": m("inrun"), "saved": m("saved"), "saved_col": m("saved_col"), "refined": m("refined"),
            "gt": m("gt"), "refine_rot_deg_median": float(np.median([r["refine_rot_deg"] for r in rows])),
            "refine_trans_pct_median": float(np.median([r["refine_trans_pct"] for r in rows])),
            "saved_vs_gt_rot_deg_median": float(np.median([r["saved_vs_gt_rot_deg"] for r in rows if "saved_vs_gt_rot_deg" in r]))
            if any("saved_vs_gt_rot_deg" in r for r in rows) else float("nan"),
            "views_gain_gt_1db": int((gain > 1).sum()), "corr_sharpness_vs_gain": corr}
    json.dump({"summary": summ, "views": rows}, open(os.path.join(run, "diag_testviews.json"), "w"), indent=1)
    del model
    torch.cuda.empty_cache()
    return summ


lines = ["| run | views | in-run | saved | +colour | refined pose | GT pose (n) | refine moves (deg / % scene) | saved vs GT (deg) | views +1 dB | corr(sharpness, gain) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for run in a.runs:
    print(f"== {run}", flush=True)
    s = run_one(run)
    lines.append(f"| {os.path.relpath(run, 'results')} | {s['views']} | {s['inrun'][0]:.2f} | {s['saved'][0]:.2f} | {s['saved_col'][0]:.2f} | "
                 f"{s['refined'][0]:.2f} | {s['gt'][0]:.2f} ({s['gt'][1]}) | {s['refine_rot_deg_median']:.2f} / "
                 f"{s['refine_trans_pct_median']:.2f} | {s['saved_vs_gt_rot_deg_median']:.2f} | {s['views_gain_gt_1db']} | "
                 f"{s['corr_sharpness_vs_gain']:+.2f} |")
text = "# Test-view diagnostic (PSNR, dB)\n\n" + "\n".join(lines) + "\n"
open(a.out, "w").write(text)
print(text)
