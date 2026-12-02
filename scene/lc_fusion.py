#
# E2 (course project), Step 3: duplicate surfaces near a loop.
# After a loop closure the revisited surface exists twice: Gaussians spawned on the old side of
# the welding window and on the new side. A pair is a duplicate if the two Gaussians are mutual
# 3D nearest neighbours across the sides, their Mahalanobis distance under the summed covariances
# is below tau_d, and their base colours agree within tau_c. Fusion keeps the copy with the higher
# opacity (proxy for rendering contribution) and drives the other's opacity below i3dgs's pruning
# threshold, so the normal pruning removes it; this keeps the hierarchy bookkeeping intact.
#

import torch
import torch.nn.functional as F

from utils import quat_to_rotmat

SH_C0 = 0.28209479177387814


def side_masks(kf_id, old_ids, new_ids, margin):
    """Gaussians spawned by keyframes within `margin` of the old / new side of a loop."""
    kf = kf_id.reshape(-1).long()
    offs = torch.arange(-margin, margin + 1, device=kf.device)

    def expand(ids):
        ids = torch.as_tensor(list(ids), device=kf.device, dtype=torch.long)
        return (ids[:, None] + offs[None]).reshape(-1).unique()

    a = torch.isin(kf, expand(old_ids))
    b = torch.isin(kf, expand(new_ids))
    both = a & b
    return a & ~both, b & ~both


def _hash(k):
    return k[..., 0] * 73856093 ^ k[..., 1] * 19349663 ^ k[..., 2] * 83492791


def _near_other_side(xyz_q, xyz_ref, v):
    """True for query points whose voxel or any of its 26 neighbours holds a reference point."""
    ref = _hash(torch.floor(xyz_ref / v).long()).unique()
    kq = torch.floor(xyz_q / v).long()
    r = torch.arange(-1, 2, device=xyz_q.device)
    offs = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    out = torch.zeros(len(xyz_q), dtype=torch.bool, device=xyz_q.device)
    for o in offs:
        out |= torch.isin(_hash(kq + o), ref)
    return out


def _nn(q, ref, budget=4e7):
    chunk = max(1, int(budget // max(len(ref), 1)))
    d_out, i_out = [], []
    for a in range(0, len(q), chunk):
        d, i = torch.cdist(q[a:a + chunk], ref).min(dim=1)
        d_out.append(d)
        i_out.append(i)
    return torch.cat(d_out), torch.cat(i_out)


@torch.no_grad()
def find_duplicates(xyz, log_scaling, quat, f_dc, mask_a, mask_b, tau_d=1.0, tau_c=0.1):
    """Returns index pairs (pa, pb) of duplicates between the masked sets (indices into the inputs)."""
    dev = xyz.device
    empty = torch.zeros(0, dtype=torch.long, device=dev)
    ia, ib = torch.where(mask_a)[0], torch.where(mask_b)[0]
    if len(ia) == 0 or len(ib) == 0:
        return empty, empty, {"side_a": int(len(ia)), "side_b": int(len(ib)), "candidates": 0, "pairs": 0}
    # Keep only Gaussians with the other side nearby (voxel = 5x the median Gaussian extent, 27-neighbourhood)
    ext = torch.exp(log_scaling[torch.cat([ia, ib])]).amax(-1)
    v = float(5 * ext.median().clamp_min(1e-6))
    xa, xb = xyz[ia], xyz[ib]
    ia, ib = ia[_near_other_side(xa, xb, v)], ib[_near_other_side(xb, xa, v)]
    info = {"side_a": int(mask_a.sum()), "side_b": int(mask_b.sum()), "candidates": int(len(ia) + len(ib)), "pairs": 0}
    if len(ia) == 0 or len(ib) == 0:
        return empty, empty, info
    # Mutual nearest neighbours across the sides
    _, ja = _nn(xyz[ia], xyz[ib])
    _, jb = _nn(xyz[ib], xyz[ia])
    mutual = jb[ja] == torch.arange(len(ia), device=dev)
    pa, pb = ia[mutual], ib[ja[mutual]]
    if len(pa) == 0:
        return empty, empty, info

    # Mahalanobis distance under Sigma_a + Sigma_b
    def cov(idx):
        R = quat_to_rotmat(F.normalize(quat[idx], dim=-1))
        s2 = torch.exp(2 * log_scaling[idx])
        return R @ torch.diag_embed(s2) @ R.transpose(-1, -2)
    S = cov(pa) + cov(pb) + 1e-12 * torch.eye(3, device=dev)
    delta = (xyz[pa] - xyz[pb])[..., None]
    d2 = (delta.transpose(-1, -2) @ torch.linalg.solve(S, delta))[..., 0, 0]
    rgb_a = SH_C0 * f_dc[pa].reshape(len(pa), -1)[:, :3]
    rgb_b = SH_C0 * f_dc[pb].reshape(len(pb), -1)[:, :3]
    ok = (d2 < tau_d ** 2) & ((rgb_a - rgb_b).abs().amax(-1) < tau_c)
    info["pairs"] = int(ok.sum())
    return pa[ok], pb[ok], info


def weaker(pa, pb, opacity_logit):
    """Of each pair, the copy with the lower opacity."""
    oa = opacity_logit[pa].reshape(-1)
    ob = opacity_logit[pb].reshape(-1)
    return torch.where(oa < ob, pa, pb).unique()


def kill_logit(prune_threshold):
    p = min(1e-3, 0.5 * prune_threshold)
    return float(torch.log(torch.tensor(p / (1 - p))))
