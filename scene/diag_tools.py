#
# Test-view diagnostic, run inside the pipeline on the in-memory final model (the reloaded hierarchy.ply of
# heavily offloaded runs does not render like the model i3dgs evaluates).
#   saved    : i3dgs's own test render (tracked pose, harmonised exposure)  == the reported PSNR
#   colour   : same pose, per-view affine colour optimised                  (exposure upper bound)
#   refined  : pose + affine colour optimised photometrically, Gaussians frozen (test-time pose refinement)
#   gt       : ground-truth pose (dataset poses) moved into the map with a Sim(3) fitted on train cameras
# Reading: refined >> colour -> the tracked test poses are off; refined ~ colour -> geometry, not pose.
#
import json
import math
import os

import cv2
import numpy as np
import torch

from fused_ssim import fused_ssim
from utils import sixD2mtx, psnr


class _FrozenCut:
    """Settle the hierarchy cut at the starting pose, then render from cloned parameters with cut updates
    disabled (cut updates write the active Gaussians in place, which breaks backward)."""
    def __init__(self, model, centre):
        self.m, self.c = model, centre

    def __enter__(self):
        m = self.m
        _join_cut(m)
        with torch.no_grad():
            if m.inference_mode:
                m.hierarchy.update_cut_for_test(self.c, m.render_tau)
        _join_cut(m)
        self.prep, self.mode = m._prepare_render_params, m.inference_mode
        orig = self.prep

        def prep(*a, **k):
            p = orig(*a, **k)
            return None if p is None else tuple(x.detach().clone() for x in p)
        m._prepare_render_params = prep
        m.inference_mode = False
        return self

    def __exit__(self, *exc):
        self.m._prepare_render_params = self.prep
        self.m.inference_mode = self.mode


def _join_cut(model):
    """Wait for a running asynchronous cut update (started by render() in inference mode)."""
    t = getattr(model.hierarchy, "update_thread", None)
    if t is not None and t.is_alive():
        t.join()


def _psnr_m(img, gt, mask):
    m = mask.expand_as(img)
    return psnr(img[m], gt[m])


def _Rt(r6, t):
    Rt = torch.eye(4, device="cuda")
    Rt[:3, :3] = sixD2mtx(r6)
    Rt[:3, 3] = t
    return Rt


def _apply_col(col, img):
    _, H, W = img.shape
    return ((col[:, :3] @ img.reshape(3, -1)) + col[:, 3:]).reshape(3, H, W).clamp(0, 1)


def _loss(img, gt, mask=None):
    if mask is not None:
        img, gt = img * mask, gt * mask
    return 0.8 * (img - gt).abs().mean() + 0.2 * (1 - fused_ssim(img[None], gt[None]))


def _optimise(model, Rt0, col0, gt, W, H, steps, scale, pose=True, lr_rot=2e-4, lr_trans=2e-4, lr_col=2e-3, mask=None):
    r6 = torch.nn.Parameter(Rt0[:3, :2].clone())
    t = torch.nn.Parameter(Rt0[:3, 3].clone())
    col = torch.nn.Parameter(col0.clone())
    groups = [{"params": [col], "lr": lr_col}]
    if pose:
        groups += [{"params": [r6], "lr": lr_rot}, {"params": [t], "lr": lr_trans * scale}]
    opt = torch.optim.Adam(groups)
    best = (float("inf"), Rt0.clone(), col0.clone())
    for _ in range(steps):
        opt.zero_grad()
        Rt = _Rt(r6, t) if pose else Rt0
        img = _apply_col(col, model.render(W, H, Rt.T, 1.0)["render"])
        loss = _loss(img, gt, mask)
        loss.backward()
        opt.step()
        if loss.item() < best[0]:
            best = (loss.item(), Rt.detach().clone(), col.detach().clone())
    return best[1], best[2]


def _umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    S, D = src - mu_s, dst - mu_d
    U, sig, Vt = np.linalg.svd(D.T @ S / len(src))
    E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ E @ Vt
    s = float((sig * np.diag(E)).sum() / S.var(0).sum())
    return s, R, mu_d - s * R @ mu_s


def _centre(Rt):
    return -Rt[:3, :3].T @ Rt[:3, 3]


def _rot_deg(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, float(c)))))


def diag_in_run(model, out_dir, steps=200, save_images=6):
    kfs = model.keyframes
    tests = [k for k in kfs if k.info["is_test"]]
    train = [k for k in kfs if not k.info["is_test"]]
    if not tests:
        return None
    W, H = model.width, model.height
    cs = np.stack([k.get_centre().detach().cpu().numpy() for k in train])
    scale = float(np.median(np.linalg.norm(cs - cs.mean(0), axis=1)))
    pairs = [(_centre(k.info["Rt"].cpu().numpy()), k.get_centre().detach().cpu().numpy()) for k in train if "Rt" in k.info]
    sim = _umeyama(np.stack([p for p, _ in pairs]), np.stack([q for _, q in pairs])) if len(pairs) >= 4 else None

    reported = {r["name"]: r["PSNR"] for r in getattr(model, "_eval_frame_rows", [])}
    rows, keep = [], []
    for k in tests:
        gt = k.image.cuda()
        mask = (k.mask.cuda() > 0) if getattr(k, "mask", None) is not None else torch.ones_like(gt[:1], dtype=torch.bool)
        # exactly the path of SceneModel.evaluate (update_cut_for_test + render_from_id)
        _join_cut(model)
        with torch.no_grad():
            if model.inference_mode:
                model.hierarchy.update_cut_for_test(k.get_centre(), model.render_tau)
            img_eval = model.render_from_id(k.index)["render"]
            p_eval = _psnr_m(img_eval * mask, gt * mask, mask)
        _join_cut(model)
        Rt0 = k.get_Rt().detach().clone()
        col0 = k.colour_corr.detach().clone()
        r = {"name": k.info.get("name", str(k.index)), "eval_path": p_eval,
             "reported": reported.get(k.info.get("name"), float("nan")),
             "sharpness": float(cv2.Laplacian(cv2.cvtColor((gt.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8),
                                                          cv2.COLOR_RGB2GRAY), cv2.CV_64F).var())}
        with _FrozenCut(model, k.get_centre().detach()):
            with torch.no_grad():
                img0 = _apply_col(col0, model.render(W, H, Rt0.T, 1.0)["render"])
                r["saved"] = _psnr_m(img0, gt, mask)
            with torch.enable_grad():
                _, colc = _optimise(model, Rt0, col0, gt, W, H, max(steps // 2, 1), scale, pose=False, mask=mask)
                Rt1, col1 = _optimise(model, Rt0, col0, gt, W, H, steps, scale, pose=True, mask=mask)
            with torch.no_grad():
                r["colour"] = _psnr_m(_apply_col(colc, model.render(W, H, Rt0.T, 1.0)["render"]), gt, mask)
                img1 = _apply_col(col1, model.render(W, H, Rt1.T, 1.0)["render"])
                r["refined"] = _psnr_m(img1, gt, mask)
        R0, R1 = Rt0[:3, :3].cpu().numpy(), Rt1[:3, :3].cpu().numpy()
        r["refine_rot_deg"] = _rot_deg(R0, R1)
        r["refine_trans_pct"] = 100 * float(np.linalg.norm(_centre(Rt0.cpu().numpy()) - _centre(Rt1.cpu().numpy()))) / scale
        img2 = None
        if sim is not None and "Rt" in k.info:
            s, R, t = sim
            G = k.info["Rt"].cpu().numpy().astype(np.float64)
            Rg = np.eye(4)
            Rg[:3, :3] = G[:3, :3] @ R.T
            Rg[:3, 3] = s * G[:3, 3] - G[:3, :3] @ R.T @ t
            Rg_t = torch.tensor(Rg, dtype=torch.float32, device="cuda")
            with _FrozenCut(model, torch.tensor(_centre(Rg), dtype=torch.float32, device="cuda")):
                with torch.enable_grad():
                    _, colg = _optimise(model, Rg_t, col0, gt, W, H, max(steps // 2, 1), scale, pose=False, mask=mask)
                with torch.no_grad():
                    img2 = _apply_col(colg, model.render(W, H, Rg_t.T, 1.0)["render"])
                    r["gt"] = _psnr_m(img2, gt, mask)
            r["saved_vs_gt_rot_deg"] = _rot_deg(R0, Rg[:3, :3])
            r["saved_vs_gt_trans_pct"] = 100 * float(np.linalg.norm(_centre(Rt0.cpu().numpy()) - _centre(Rg))) / scale
        rows.append(r)
        keep.append((r["refined"] - r["colour"], r["name"], gt, img0, img1, img2))
        print(f"[DIAG] {r['name']}: reported {r['reported']:.2f} | eval path {r['eval_path']:.2f} | saved {r['saved']:.2f} | colour {r['colour']:.2f} | refined {r['refined']:.2f} "
              f"(moved {r['refine_rot_deg']:.2f} deg, {r['refine_trans_pct']:.2f}% scene)"
              + (f" | gt pose {r['gt']:.2f}" if "gt" in r else ""), flush=True)

    if save_images:
        od = os.path.join(out_dir, "diag_images")
        os.makedirs(od, exist_ok=True)
        to8 = lambda x: cv2.cvtColor((x.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        for g, name, gt, i0, i1, i2 in sorted(keep, key=lambda x: -x[0])[:save_images]:
            cols = [gt, i0, i1] + ([i2] if i2 is not None else [])
            strip = np.concatenate([to8(c) for c in cols], 1)
            for j, lab in enumerate(["ground truth", "tracked pose", "refined pose", "GT pose"][:len(cols)]):
                cv2.putText(strip, lab, (8 + j * W, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(od, f"{g:+.2f}dB_{os.path.splitext(name)[0]}.png"), strip)

    m = lambda key: float(np.mean([r[key] for r in rows if key in r])) if any(key in r for r in rows) else float("nan")
    gain = np.array([r["refined"] - r["colour"] for r in rows])
    sharp = np.array([r["sharpness"] for r in rows])
    summ = {"views": len(rows), "reported": m("reported"), "eval_path": m("eval_path"), "saved": m("saved"), "colour": m("colour"), "refined": m("refined"), "gt": m("gt"),
            "gt_views": sum("gt" in r for r in rows),
            "refine_rot_deg_median": float(np.median([r["refine_rot_deg"] for r in rows])),
            "refine_trans_pct_median": float(np.median([r["refine_trans_pct"] for r in rows])),
            "saved_vs_gt_rot_deg_median": float(np.median([r["saved_vs_gt_rot_deg"] for r in rows if "saved_vs_gt_rot_deg" in r]))
            if any("saved_vs_gt_rot_deg" in r for r in rows) else float("nan"),
            "views_gain_gt_1db": int((gain > 1).sum()),
            "corr_sharpness_vs_gain": float(np.corrcoef(sharp, gain)[0, 1]) if len(rows) > 2 else float("nan")}
    json.dump({"summary": summ, "views": rows}, open(os.path.join(out_dir, "diag_testviews.json"), "w"), indent=1)
    print(f"[DIAG] summary: reported {summ['reported']:.2f} | eval path {summ['eval_path']:.2f} | saved {summ['saved']:.2f} | colour {summ['colour']:.2f} | refined {summ['refined']:.2f} | "
          f"gt pose {summ['gt']:.2f} ({summ['gt_views']}) | refine moves {summ['refine_rot_deg_median']:.2f} deg / "
          f"{summ['refine_trans_pct_median']:.2f}% | tracked vs GT {summ['saved_vs_gt_rot_deg_median']:.2f} deg | "
          f"views +1 dB {summ['views_gain_gt_1db']} | corr(sharpness, gain) {summ['corr_sharpness_vs_gain']:+.2f}", flush=True)
    return summ
