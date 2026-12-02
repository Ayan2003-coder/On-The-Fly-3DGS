#
# E3 (course project): tools for merging maps of a disconnected capture.
#   - robust Sim(3) between two maps from 3D-3D correspondences (RANSAC + Umeyama)
#   - ground-truth camera centres (COLMAP sparse/0 or raw TUM groundtruth.txt)
#   - absolute trajectory error after Sim(3) alignment
#   - merging two saved hierarchies (hierarchy.ply) with a Sim(3) applied to the second
# Convention: (s, R, t) maps a point y of the moved map to x = s R y + t in the reference map.
#

import json
import math
import os

import numpy as np
import torch

from poses.sim3 import umeyama


# ---------------------------------------------------------------------------------------
# Robust Sim(3)
# ---------------------------------------------------------------------------------------
def _umeyama_batched(x, y):
    """x, y: (K, n, 3). Returns s (K,), R (K, 3, 3), t (K, 3) with x ~ s R y + t."""
    mx, my = x.mean(1, keepdim=True), y.mean(1, keepdim=True)
    xc, yc = x - mx, y - my
    S = xc.transpose(1, 2) @ yc / x.shape[1]
    U, D, Vt = torch.linalg.svd(S)
    d = torch.sign(torch.linalg.det(U) * torch.linalg.det(Vt))
    F = torch.ones_like(D)
    F[:, 2] = d
    R = U @ torch.diag_embed(F) @ Vt
    var_y = (yc ** 2).sum(-1).mean(-1).clamp_min(1e-12)
    s = (D * F).sum(-1) / var_y
    t = mx[:, 0] - s[:, None] * (R @ my[:, 0, :, None])[..., 0]
    return s, R, t


@torch.no_grad()
def ransac_sim3(x, y, groups_x=None, groups_y=None, iters=2000, tau_rel=0.05, min_inliers=50, seed=0,
                score_n=20000):
    """Robust x ~ s R y + t. tau_rel: inlier threshold as a fraction of the robust spread of x.
    groups_*: id of the keyframe each correspondence comes from (for the 2-keyframe acceptance rule).
    Returns dict with s, R, t, inlier mask, counts and acceptance."""
    x = torch.as_tensor(x, dtype=torch.float64)
    y = torch.as_tensor(y, dtype=torch.float64)
    n = len(x)
    out = {"pairs": int(n), "accepted": False}
    if n < 3:
        return out
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = x.to(dev), y.to(dev)
    spread = (x - x.median(0).values).norm(dim=1).median().clamp_min(1e-9)
    tau = float(tau_rel * spread)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_cnt = None, -1
    chunk = 100
    # hypotheses are scored on a random subset (memory ~ chunk x score_n); the final count uses all pairs
    sub = torch.randperm(n, generator=g)[:score_n].to(dev) if n > score_n else torch.arange(n, device=dev)
    xs, ys = x[sub], y[sub]
    for a in range(0, iters, chunk):
        k = min(chunk, iters - a)
        idx = torch.randint(0, n, (k, 3), generator=g).to(dev)
        s, R, t = _umeyama_batched(x[idx], y[idx])
        pred = s[:, None, None] * (ys[None] @ R.transpose(1, 2)) + t[:, None]
        res = (pred - xs[None]).norm(dim=-1)                        # (k, len(sub))
        cnt = (res < tau).sum(1)
        cnt[~torch.isfinite(s) | (s <= 0)] = -1
        j = int(cnt.argmax())
        if int(cnt[j]) > best_cnt:
            best_cnt, best = int(cnt[j]), (s[j], R[j], t[j])
    s, R, t = best
    inl = ((s * y @ R.T + t) - x).norm(dim=1) < tau
    if inl.sum() >= 3:
        s, R, t, _ = umeyama(y[inl].float(), x[inl].float(), trim=1e9)      # umeyama(src, dst): dst ~ s R src + t
        s, R, t = s.double(), R.double(), t.double()
        inl = ((s * y @ R.T + t) - x).norm(dim=1) < tau
    res = ((s * y @ R.T + t) - x).norm(dim=1)
    out.update({"s": float(s), "R": R.cpu().numpy().tolist(), "t": t.cpu().numpy().tolist(),
                "inliers": int(inl.sum()), "inlier_ratio": float(inl.float().mean()), "tau": tau,
                "residual_median_inliers": float(res[inl].median()) if inl.any() else float("nan")})
    inl_c = inl.cpu().numpy()
    kx = len(set(np.asarray(groups_x)[inl_c].tolist())) if groups_x is not None else 2
    ky = len(set(np.asarray(groups_y)[inl_c].tolist())) if groups_y is not None else 2
    out.update({"inlier_keyframes_ref": kx, "inlier_keyframes_moved": ky})
    out["accepted"] = bool(out["inliers"] >= min_inliers and kx >= 2 and ky >= 2)
    out["inlier_mask"] = inl_c
    return out


def apply_sim3_points(sim, p):
    R = np.asarray(sim["R"])
    return sim["s"] * p @ R.T + np.asarray(sim["t"])


def apply_sim3_w2c(sim, Rt):
    """World-to-camera pose of the moved map -> pose in the reference map: R' = Rc R^T, t' = s tc - Rc R^T t."""
    Rt = np.asarray(Rt, dtype=np.float64)
    R, t, s = np.asarray(sim["R"]), np.asarray(sim["t"]), sim["s"]
    Rc, tc = Rt[:3, :3], Rt[:3, 3]
    out = np.eye(4)
    out[:3, :3] = Rc @ R.T
    out[:3, 3] = s * tc - Rc @ R.T @ t
    return out


def centre(Rt):
    Rt = np.asarray(Rt, dtype=np.float64)
    return -Rt[:3, :3].T @ Rt[:3, 3]


# ---------------------------------------------------------------------------------------
# Ground truth and trajectory error
# ---------------------------------------------------------------------------------------
def _gt_colmap(scene_dir):
    sp = os.path.join(scene_dir, "sparse", "0")
    if not os.path.isdir(sp):
        return {}
    try:
        from dataloaders.read_write_model import read_model, qvec2rotmat
        ext = ".bin" if os.path.exists(os.path.join(sp, "images.bin")) else ".txt"
        _, images, _ = read_model(sp, ext)
    except Exception:
        return {}
    return {os.path.basename(im.name): -qvec2rotmat(im.qvec).T @ im.tvec for im in images.values()}


def _gt_tum(scene_dir):
    gt = os.path.join(scene_dir, "groundtruth.txt")
    img_dir = os.path.join(scene_dir, "images")
    if not (os.path.exists(gt) and os.path.isdir(img_dir)):
        return {}
    rows = np.array([[float(v) for v in l.split()[:4]] for l in open(gt) if l.strip() and not l.startswith("#")])
    ts = rows[:, 0]
    out = {}
    for name in os.listdir(img_dir):
        try:
            t = float(os.path.splitext(name)[0])
        except ValueError:
            continue
        j = int(np.abs(ts - t).argmin())
        if abs(ts[j] - t) < 0.02:
            out[name] = rows[j, 1:4]
    return out


def gt_centres(scene_dir):
    """{image name: camera centre} from COLMAP sparse/0 or a raw TUM groundtruth.txt, whichever covers
    more images (a converted sparse/0 may hold only a subsample of the frames), else {}."""
    a, b = _gt_colmap(scene_dir), _gt_tum(scene_dir)
    return a if len(a) >= len(b) else b


def overlap_consistency(sim, ref_c, mov_c):
    """Frames registered in both maps: distance between the main map's camera centre and the moved
    satellite centre, as % of the main map's extent. A GT-free check of the merge."""
    common = [n for n in mov_c if n in ref_c]
    if not common:
        return None
    p = apply_sim3_points(sim, np.stack([mov_c[n] for n in common]))
    q = np.stack([ref_c[n] for n in common])
    ref = np.stack(list(ref_c.values()))
    ext = max(float(np.linalg.norm(ref.max(0) - ref.min(0))), 1e-9)
    e = 100 * np.linalg.norm(p - q, axis=1) / ext
    return {"frames": len(common), "median_pct_of_extent": float(np.median(e)), "mean_pct_of_extent": float(e.mean()),
            "p90_pct_of_extent": float(np.percentile(e, 90))}


def fit_to_gt(centres, gt):
    """Sim(3) taking map centres to GT centres over the common names (needs >= 3)."""
    names = [n for n in centres if n in gt]
    if len(names) < 3:
        return None, 0
    y = torch.tensor(np.stack([centres[n] for n in names]), dtype=torch.float64)
    x = torch.tensor(np.stack([gt[n] for n in names]), dtype=torch.float64)
    s, R, t, _ = umeyama(y.float(), x.float(), trim=1e9)                    # gt ~ s R centre + t
    return {"s": float(s), "R": R.double().numpy().tolist(), "t": t.double().numpy().tolist()}, len(names)


def ate(centres, gt):
    """RMSE of camera centres after Sim(3) alignment to GT (GT units), and the number of frames used."""
    sim, n = fit_to_gt(centres, gt)
    if sim is None:
        return float("nan"), n
    names = [k for k in centres if k in gt]
    p = apply_sim3_points(sim, np.stack([centres[k] for k in names]))
    q = np.stack([gt[k] for k in names])
    return float(np.sqrt(((p - q) ** 2).sum(1).mean())), n


def sim3_error(sim_est, centres_ref, centres_mov, gt):
    """Compare an estimated ref<-moved Sim(3) with the one implied by GT (each map aligned to GT separately)."""
    a, na = fit_to_gt(centres_ref, gt)
    b, nb = fit_to_gt(centres_mov, gt)
    if a is None or b is None:
        return None
    Ra, Rb = np.asarray(a["R"]), np.asarray(b["R"])
    # true moved->ref: x_ref = A^-1(B(y))
    s_true = b["s"] / a["s"]
    R_true = Ra.T @ Rb
    t_true = Ra.T @ (np.asarray(b["t"]) - np.asarray(a["t"])) / a["s"]
    R_est = np.asarray(sim_est["R"])
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R_est @ R_true.T) - 1) / 2))))
    mov = np.stack(list(centres_mov.values()))
    p_est = apply_sim3_points(sim_est, mov)
    p_true = apply_sim3_points({"s": s_true, "R": R_true, "t": t_true}, mov)
    ref = np.stack(list(centres_ref.values()))
    extent = float(np.linalg.norm(ref.max(0) - ref.min(0)))
    err = np.linalg.norm(p_est - p_true, axis=1)
    return {"rotation_deg": ang, "scale_error_pct": 100 * abs(sim_est["s"] / s_true - 1),
            "position_error_mean_pct_of_extent": 100 * float(err.mean()) / max(extent, 1e-9),
            "position_error_mean_gt_units": float(err.mean()) * a["s"],
            "gt_frames_ref": na, "gt_frames_moved": nb}


# ---------------------------------------------------------------------------------------
# Merging saved hierarchies
# ---------------------------------------------------------------------------------------
@torch.no_grad()
def merge_hierarchies(ref_ply, mov_ply, sim, out_ply):
    """Append the moved map's nodes (all levels) to the reference map with the Sim(3) applied to
    positions, orientations, log-scales and SH colour; hierarchy links and keyframe ids are offset."""
    from scene.hierarchy_io import _read_ply, _write_ply
    from scene.lc_correction import sh_rotation_blocks, rotate_sh_
    from utils import quat_to_rotmat, rotmat_to_quat
    va = _read_ply(ref_ply)["vertex"].data
    vb = _read_ply(mov_ply)["vertex"].data.copy()
    n_a = len(va)
    R = torch.tensor(sim["R"], dtype=torch.float32)
    s = float(sim["s"])
    t = torch.tensor(sim["t"], dtype=torch.float32)
    xyz = torch.from_numpy(np.stack([vb["x"], vb["y"], vb["z"]], -1).astype(np.float32))
    xyz = s * xyz @ R.T + t
    vb["x"], vb["y"], vb["z"] = xyz[:, 0].numpy(), xyz[:, 1].numpy(), xyz[:, 2].numpy()
    q = torch.from_numpy(np.stack([vb[f"rot_{i}"] for i in range(4)], -1).astype(np.float32))
    q = torch.nn.functional.normalize(q, dim=-1)
    q = rotmat_to_quat(R[None] @ quat_to_rotmat(q))
    for i in range(4):
        vb[f"rot_{i}"] = q[:, i].numpy()
    for i in range(3):
        vb[f"scale_{i}"] = vb[f"scale_{i}"] + math.log(s)
    rest = sorted([f for f in vb.dtype.names if f.startswith("f_rest_")], key=lambda f: int(f.split("_")[-1]))
    if rest:                                   # hierarchy PLYs are coefficient-major: index = coeff * 3 + channel
        fr = torch.from_numpy(np.stack([vb[f] for f in rest], -1).astype(np.float32)).reshape(len(vb), -1, 3)
        blocks = sh_rotation_blocks(R[None].double())
        for c in range(0, len(fr), 262144):
            part = fr[c:c + 262144]
            rotate_sh_(part, blocks, torch.zeros(len(part), dtype=torch.long))
        fr = fr.reshape(len(vb), -1).numpy()
        for j, f in enumerate(rest):
            vb[f] = fr[:, j]
    links = [f for f in vb.dtype.names if f.startswith("child_")] + ["parent", "id_in_hierarchy"]
    for f in links:
        if f in vb.dtype.names:
            vb[f] = np.where(vb[f] >= 0, vb[f] + n_a, vb[f])
    if "kf_id" in vb.dtype.names:
        vb["kf_id"] = vb["kf_id"] + (int(va["kf_id"].max()) + 1 if len(va) else 0)
    names = [f for f in va.dtype.names if f in vb.dtype.names]
    merged = np.empty(n_a + len(vb), dtype=[(f, va.dtype[f]) for f in names])
    for f in names:
        merged[f] = np.concatenate([va[f], vb[f].astype(va.dtype[f])])
    _write_ply(out_ply, merged)
    return {"ref_nodes": int(n_a), "moved_nodes": int(len(vb)), "merged_nodes": int(len(merged))}


# ---- map-to-map correspondences from exported keyframes (live merge and offline re-merge) -----
def load_export(path):
    """Keyframes written by _e3_export: names, Rt, offsets, kpts, feats, pts3d, has, vpr."""
    E = np.load(path, allow_pickle=True)
    out = {k: E[k] for k in E.files}
    out["names"] = [str(n) for n in E["names"]]
    return out


@torch.no_grad()
def match_exports(ref, mov, k=5, min_cossim=0.82, min_matches=20, dev=None, max_per_pair=300):
    """3D-3D correspondences between two maps. For every keyframe of `mov`, the k most VPR-similar
    keyframes of `ref` are matched by mutual nearest neighbours on the descriptors (cosine > min_cossim);
    matched keypoints with a 3D point in both maps give one correspondence. No epipolar filter: the
    Sim(3) RANSAC that follows is the geometric check. Returns X (ref points), Y (mov points), the
    ref / mov keyframe of each correspondence, and diagnostics."""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    ro, mo = ref["offsets"].astype(np.int64), mov["offsets"].astype(np.int64)
    rf, mf = T(ref["feats"]).float(), T(mov["feats"]).float()
    rp, mp = T(ref["pts3d"]).float(), T(mov["pts3d"]).float()
    rh, mh = T(ref["has"]).bool(), T(mov["has"]).bool()
    rv, mv = T(ref["vpr"]).float(), T(mov["vpr"]).float()
    n_ref, n_mov = len(ref["names"]), len(mov["names"])
    vpr_ok = rv.dim() == 3 and mv.dim() == 3 and rv.shape[-1] == mv.shape[-1] and rv.shape[-1] > 1
    diag = {"mov_kf": n_mov, "ref_kf": n_ref, "vpr_ok": bool(vpr_ok), "tried": 0, "matches": [],
            "accepted_pairs": 0, "with_3d": [], "mov_has3d_frac": float(mh.float().mean()) if len(mh) else 0.0,
            "ref_has3d_frac": float(rh.float().mean()) if len(rh) else 0.0}
    X, Y, gX, gY = [], [], [], []
    for j in range(n_mov):
        a, b = int(mo[j]), int(mo[j + 1])
        if b - a < 8:
            continue
        fm = mf[a:b]
        if vpr_ok:
            sim = (rv @ mv[j].T).reshape(n_ref, -1).max(1).values
            cand = sim.topk(min(k, n_ref)).indices.tolist()
        else:                                                   # no usable VPR: try every ref keyframe
            cand = range(n_ref)
        for i in cand:
            c, d = int(ro[i]), int(ro[i + 1])
            if d - c < 8:
                continue
            cs = fm @ rf[c:d].T
            b12, m12 = cs.max(1)
            m21 = cs.max(0).indices
            ok = (m21[m12] == torch.arange(len(fm), device=dev)) & (b12 > min_cossim)
            nm = int(ok.sum())
            diag["tried"] += 1
            diag["matches"].append(nm)
            if nm < min_matches:
                continue
            diag["accepted_pairs"] += 1
            im = torch.nonzero(ok)[:, 0]
            ir = m12[im]
            both = mh[a + im] & rh[c + ir]
            n3 = int(both.sum())
            diag["with_3d"].append(n3)
            if n3 == 0:
                continue
            im, ir = im[both], ir[both]
            if n3 > max_per_pair:                               # keep pairs balanced; bounds memory
                keep = torch.randperm(n3, device=dev)[:max_per_pair]
                im, ir, n3 = im[keep], ir[keep], max_per_pair
            X.append(rp[c + ir])
            Y.append(mp[a + im])
            gX += [i] * n3
            gY += [j] * n3
    if X:
        X, Y = torch.cat(X).cpu(), torch.cat(Y).cpu()
    return X, Y, gX, gY, diag


def diag_line(d):
    m = np.asarray(d["matches"]) if d["matches"] else np.zeros(1)
    w = np.asarray(d["with_3d"]) if d["with_3d"] else np.zeros(1)
    return (f"{d['mov_kf']} satellite kf vs {d['ref_kf']} main kf (VPR {'ok' if d['vpr_ok'] else 'MISSING'}), "
            f"{d['tried']} pairs tried, matches median {np.median(m):.0f} max {m.max():.0f}, "
            f"{d['accepted_pairs']} pairs with >= min matches, 3D-3D per pair median {np.median(w):.0f} "
            f"total {int(w.sum())}; keypoints with 3D: satellite {100 * d['mov_has3d_frac']:.0f}%, "
            f"main {100 * d['ref_has3d_frac']:.0f}%")


def estimate_sim3(ref, mov, k=5, min_cossim=0.82, min_matches=20, iters=2000, tau_rel=0.05, min_inliers=50):
    """ref <- mov Sim(3) from two exports; always returns a dict with 'accepted' and 'diag'."""
    X, Y, gX, gY, diag = match_exports(ref, mov, k, min_cossim, min_matches)
    if len(X) == 0:
        return {"accepted": False, "reason": "no 3D-3D correspondences between the maps", "pairs": 0, "diag": diag}
    res = ransac_sim3(X, Y, gX, gY, iters=iters, tau_rel=tau_rel, min_inliers=min_inliers)
    res["diag"] = diag
    if not res["accepted"]:
        res["reason"] = "too few consistent correspondences"
    return res
