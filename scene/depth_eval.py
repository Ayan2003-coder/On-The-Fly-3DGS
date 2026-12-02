#
# Test-view geometry evaluation against TUM sensor depth. EVALUATION ONLY: the sensor depth is read here, after
# training, and never reaches the optimisation. Runs on the in-memory final model through the same render path as
# SceneModel.evaluate (update_cut_for_test + render_from_id).
#
# Per test view (rendered depth z_r = 1/invdepth, sensor depth z_g, valid where 0.1 m < z_g < 8 m):
#   s           global scale map->metres: median over views of median(z_g / z_r)   (one number per run)
#   drift       log(s_v / s), s_v the view's own median ratio      -> scale drift along the trajectory
#   absrel      mean |s z_r - z_g| / z_g                            -> total geometric error
#   absrel_view same with s_v                                       -> error left after removing drift
#   ssi         inverse depth, per-view scale+shift fit, mean |.|/mean -> surface-shape error
#   front       fraction with s z_r < 0.85 z_g  (rendered surface in front of the real one: floaters)
#   behind      fraction with s z_r > 1.15 z_g  (see-through / missing surfaces)
#   empty       fraction with no rendered depth
#   mono_ssi    the monocular prior (Depth Anything, this view's RGB) with the same per-view fit
#   mono_better fraction of pixels where the fitted mono depth is closer to z_g than the rendered depth
#   lm_absrel   triangulated landmarks of the view (if any), with s
#
import glob
import json
import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from utils import psnr

# OpenCV format fx, fy, cx, cy, k1, k2, p1, p2, k3 (as scripts/rectify_tum.py)
_TUM_CAM = {
    "freiburg1": [517.306408, 516.469215, 318.643040, 255.313989, 0.262383, -0.953104, -0.005358, 0.002628, 1.163314],
    "freiburg2": [520.908620, 521.007327, 325.141442, 249.701764, 0.231222, -0.784899, -0.003257, -0.000105, 0.917205],
    "freiburg3": [535.4, 539.2, 320.1, 247.6, 0.0, 0.0, 0.0, 0.0],
}


def _rectify_map(src, w, h):
    key = next((k for k in _TUM_CAM if k in src), None)
    if key is None:
        return None
    p = _TUM_CAM[key]
    K_in = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1]])
    K_out = cv2.getOptimalNewCameraMatrix(K_in, np.array(p[4:]), (w, h), 1, (w, h), True)[0]
    K_out[0, 0] = K_out[1, 1] = (K_out[0, 0] + K_out[1, 1]) / 2
    return cv2.initUndistortRectifyMap(K_in, np.array(p[4:]), None, K_out, (w, h), cv2.CV_32FC2)[0]


class _SensorDepth:
    def __init__(self, src):
        files = sorted(glob.glob(os.path.join(src, "depth", "*.png")))
        self.ts = np.array([float(os.path.splitext(os.path.basename(f))[0]) for f in files])
        self.files, self.src, self.map = files, src, None

    def __call__(self, name, W, H):
        if len(self.files) == 0:
            return None
        try:
            t = float(os.path.splitext(os.path.basename(name))[0])
        except ValueError:
            return None
        i = int(np.argmin(np.abs(self.ts - t)))
        if abs(self.ts[i] - t) > 0.03:
            return None
        d = cv2.imread(self.files[i], cv2.IMREAD_UNCHANGED)
        if d is None:
            return None
        h, w = d.shape[:2]
        if self.map is None:
            self.map = _rectify_map(self.src, w, h)
        if self.map is not None:
            d = cv2.remap(d, self.map, None, cv2.INTER_NEAREST)
        if (w, h) != (W, H):
            d = cv2.resize(d, (W, H), interpolation=cv2.INTER_NEAREST)
        return torch.from_numpy(d.astype(np.float32) / 5000.0).cuda()


def _join_cut(model):
    t = getattr(model.hierarchy, "update_thread", None)
    if t is not None and t.is_alive():
        t.join()


def _ssi_fit(x, y, w):
    """weighted least squares a*x + b ~ y."""
    sw = w.sum()
    mx, my = (w * x).sum() / sw, (w * y).sum() / sw
    var = (w * (x - mx) ** 2).sum() / sw
    a = (w * (x - mx) * (y - my)).sum() / sw / var.clamp_min(1e-12)
    return a * x + (my - a * mx)


def _colour_err(zr, zg, valid):
    """green = within 15 %, red = rendered in front, blue = rendered behind, black = no GT / no render."""
    r = (zr / zg.clamp_min(1e-6)).cpu().numpy()
    v = valid.cpu().numpy()
    img = np.zeros(r.shape + (3,), np.uint8)
    lr = np.clip(np.log(np.where(v, r, 1.0)) / np.log(2.0), -1, 1)
    img[..., 2] = np.where(v & (lr < -0.07), (255 * np.minimum(1, -lr * 2)).astype(np.uint8), 0)
    img[..., 0] = np.where(v & (lr > 0.07), (255 * np.minimum(1, lr * 2)).astype(np.uint8), 0)
    img[..., 1] = np.where(v & (np.abs(lr) <= 0.07), 160, 0)
    return img


def _vis_depth(z, lo, hi):
    z = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
    return cv2.applyColorMap((255 * (1 - z)).astype(np.uint8), cv2.COLORMAP_TURBO)


def depth_eval_in_run(model, out_dir, save_images=6):
    src = model.args.source_path
    sensor = _SensorDepth(src)
    if len(sensor.files) == 0:
        print(f"[DEPTH] no sensor depth under {src}/depth, skipped")
        return None
    W, H = model.width, model.height
    tests = [k for k in model.keyframes if k.info["is_test"]]
    est = getattr(model, "depth_estimator", None)
    per = []
    for k in tests:
        name = k.info.get("name", str(k.index))
        zg = sensor(name, W, H)
        if zg is None:
            continue
        gt = k.image.cuda()
        mask = torch.ones(H, W, dtype=torch.bool, device="cuda")
        if getattr(k, "mask", None) is not None and k.mask.numel() == H * W:
            mask = k.mask.cuda().reshape(H, W) > 0
        _join_cut(model)
        with torch.no_grad():
            if model.inference_mode:
                model.hierarchy.update_cut_for_test(k.get_centre(), model.render_tau)
            pkg = model.render_from_id(k.index)
            inv = pkg["invdepth"][0].float()
            m3 = mask[None].expand_as(gt)
            p = float(psnr(pkg["render"][m3], gt[m3]))
            mono = None
            if est is not None:
                try:
                    mi, _ = est(k.image.cuda()[None])
                    mono = F.interpolate(mi.float().reshape(1, 1, *mi.shape[-2:]), (H, W), mode="bilinear",
                                         align_corners=True)[0, 0]
                except Exception as e:
                    print(f"[DEPTH] mono estimate failed: {e}")
        _join_cut(model)
        lm = None
        try:
            dk = k.desc_kpts
            has = dk.get_has_pt3d()
            if has is not None and int(has.sum()) > 0:
                uv = dk.kpts[has].float()
                P = dk.get_pts3d()[has].float().cuda()
                Rt = k.get_Rt().detach().float()
                zl = (P @ Rt[:3, :3].T + Rt[None, :3, 3])[:, 2]
                x = uv[:, 0].round().long().clamp(0, W - 1).cuda()
                y = uv[:, 1].round().long().clamp(0, H - 1).cuda()
                lm = (zl, zg[y, x])
        except Exception:
            lm = None
        valid_g = mask & (zg > 0.1) & (zg < 8.0)
        cov = inv > 1e-6
        v = valid_g & cov
        if v.sum() < 500:
            continue
        zr = 1.0 / inv.clamp_min(1e-6)
        per.append(dict(name=name, psnr=p, zg=zg, zr=zr, inv=inv, v=v, valid_g=valid_g, cov=cov, mono=mono, lm=lm,
                        s_v=float((zg[v] / zr[v]).median())))
    if not per:
        print("[DEPTH] no test view had matching sensor depth")
        return None

    s = float(np.median([q["s_v"] for q in per]))
    rows, imgs = [], []
    for q in per:
        zg, zr, v, inv = q["zg"], q["zr"], q["v"], q["inv"]
        rel = lambda sc: float(((sc * zr[v] - zg[v]).abs() / zg[v]).mean())
        ratio = s * zr[v] / zg[v]
        w = v.float()
        fit_r = _ssi_fit(inv, 1.0 / zg.clamp_min(1e-6), w)
        ig = 1.0 / zg[v]
        err_r = (fit_r[v] - ig).abs()
        r = {"name": q["name"], "psnr": q["psnr"], "scale_view": q["s_v"], "drift": float(np.log(q["s_v"] / s)),
             "absrel": rel(s), "absrel_view": rel(q["s_v"]), "ssi": float(err_r.mean() / ig.mean()),
             "delta125": float((torch.maximum(ratio, 1 / ratio) < 1.25).float().mean()),
             "front": float((ratio < 0.85).float().mean()), "behind": float((ratio > 1.15).float().mean()),
             "empty": float((q["valid_g"] & ~q["cov"]).sum() / q["valid_g"].sum().clamp_min(1))}
        if q["mono"] is not None:
            mv = v & (q["mono"] > 0)
            if mv.sum() > 500:
                fit_m = _ssi_fit(q["mono"], 1.0 / zg.clamp_min(1e-6), mv.float())
                igm = 1.0 / zg[mv]
                err_m = (fit_m[mv] - igm).abs()
                r["mono_ssi"] = float(err_m.mean() / igm.mean())
                r["mono_better"] = float((err_m < (fit_r[mv] - igm).abs()).float().mean())
        if q["lm"] is not None:
            zl, zgl = q["lm"]
            ok = (zgl > 0.1) & (zgl < 8.0) & (zl > 0)
            if ok.sum() >= 10:
                r["lm_absrel"] = float(((s * zl[ok] - zgl[ok]).abs() / zgl[ok]).mean())
                r["lm_n"] = int(ok.sum())
        rows.append(r)
        imgs.append((r["psnr"], q))

    if save_images:
        od = os.path.join(out_dir, "depth_images")
        os.makedirs(od, exist_ok=True)
        for p, q in sorted(imgs, key=lambda x: x[0])[:save_images]:
            zg = q["zg"].cpu().numpy()
            lo, hi = np.percentile(zg[zg > 0.1], [2, 98]) if (zg > 0.1).any() else (0.5, 5)
            zr_m = (s * q["zr"]).cpu().numpy() * q["cov"].cpu().numpy()
            panels = [_vis_depth(zg, lo, hi), _vis_depth(zr_m, lo, hi)]
            if q["mono"] is not None:
                fm = _ssi_fit(q["mono"], 1.0 / q["zg"].clamp_min(1e-6), q["v"].float())
                panels.append(_vis_depth((1.0 / fm.clamp_min(1e-3)).cpu().numpy(), lo, hi))
            panels.append(_colour_err(s * q["zr"], q["zg"], q["v"]))
            strip = np.concatenate(panels, 1)
            labs = ["sensor depth", "rendered", "mono (fitted)", "error: red front / blue behind"]
            labs = labs if q["mono"] is not None else [labs[0], labs[1], labs[3]]
            for j, lab in enumerate(labs):
                cv2.putText(strip, lab, (8 + j * zg.shape[1], 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(od, f"{p:.2f}dB_{os.path.splitext(q['name'])[0]}.png"), strip)

    def mean(key):
        x = [r[key] for r in rows if key in r]
        return float(np.mean(x)) if x else float("nan")

    def corr(key, f=lambda x: x):
        x = np.array([f(r[key]) for r in rows if key in r])
        y = np.array([r["psnr"] for r in rows if key in r])
        return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")

    summ = {"views": len(rows), "scale": s, "psnr": mean("psnr"), "absrel": mean("absrel"),
            "absrel_view": mean("absrel_view"), "ssi": mean("ssi"), "delta125": mean("delta125"),
            "front": mean("front"), "behind": mean("behind"), "empty": mean("empty"),
            "abs_drift": float(np.mean([abs(r["drift"]) for r in rows])),
            "mono_ssi": mean("mono_ssi"), "mono_better": mean("mono_better"), "lm_absrel": mean("lm_absrel"),
            "lm_views": sum("lm_absrel" in r for r in rows),
            "corr_psnr": {"absrel": corr("absrel"), "absrel_view": corr("absrel_view"), "ssi": corr("ssi"),
                          "front": corr("front"), "behind": corr("behind"), "empty": corr("empty"),
                          "abs_drift": corr("drift", abs)}}
    json.dump({"summary": summ, "views": rows}, open(os.path.join(out_dir, "depth_eval.json"), "w"), indent=1)
    c = summ["corr_psnr"]
    print(f"[DEPTH] {len(rows)} views | absrel {summ['absrel']:.3f} (view-scaled {summ['absrel_view']:.3f}, shape {summ['ssi']:.3f}) "
          f"| d<1.25 {summ['delta125']:.3f} | front {summ['front']:.3f} behind {summ['behind']:.3f} empty {summ['empty']:.3f} "
          f"| |drift| {summ['abs_drift']:.3f} | mono shape {summ['mono_ssi']:.3f}, mono better on {summ['mono_better']:.3f} "
          f"| landmarks absrel {summ['lm_absrel']:.3f} ({summ['lm_views']} views)", flush=True)
    print("[DEPTH] corr with PSNR: " + " ".join(f"{k} {v:+.2f}" for k, v in c.items()), flush=True)
    return summ
