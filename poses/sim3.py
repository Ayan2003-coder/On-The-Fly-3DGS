#
# E2 (course project), Step 4 ablation: Sim(3) geodesic interpolation and Umeyama fitting.
# Convention: a transform (s, R, t) maps p -> s R p + t.
#

import torch


def _hat(w):
    z = torch.zeros_like(w[..., 0])
    return torch.stack([
        torch.stack([z, -w[..., 2], w[..., 1]], -1),
        torch.stack([w[..., 2], z, -w[..., 0]], -1),
        torch.stack([-w[..., 1], w[..., 0], z], -1),
    ], -2)


def so3_exp(w):
    """(N, 3) axis-angle -> (N, 3, 3)."""
    th = w.norm(dim=-1)
    K = _hat(w)
    small = th < 1e-8
    ths = torch.where(small, torch.ones_like(th), th)
    A = torch.where(small, 1 - th ** 2 / 6, torch.sin(ths) / ths)
    B = torch.where(small, 0.5 - th ** 2 / 24, (1 - torch.cos(ths)) / ths ** 2)
    I = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(K)
    return I + A[..., None, None] * K + B[..., None, None] * (K @ K)


def so3_log(R):
    """(N, 3, 3) -> (N, 3) axis-angle (rotations below ~180 deg)."""
    c = ((R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2).clamp(-1, 1)
    th = torch.acos(c)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    small = th < 1e-4
    f = torch.where(small, 0.5 + th ** 2 / 12, th / (2 * torch.sin(torch.where(small, torch.ones_like(th), th))))
    return f[..., None] * v


def _sim3_W(om, sig):
    """Left Jacobian-like matrix of Sim(3) (Sophus calcW): t = W(omega, sigma) u."""
    th = om.norm(dim=-1)
    Om = _hat(om)
    Om2 = Om @ Om
    s = torch.exp(sig)
    eps = 1e-6
    ss = sig.abs() < eps
    st = th < eps
    one = torch.ones_like(th)
    th_ = torch.where(st, one, th)
    sig_ = torch.where(ss, one, sig)
    C = torch.where(ss, one, (s - 1) / sig_)
    # sigma ~ 0
    A0 = torch.where(st, 0.5 * one, (1 - torch.cos(th_)) / th_ ** 2)
    B0 = torch.where(st, one / 6, (th_ - torch.sin(th_)) / th_ ** 3)
    # sigma != 0
    a = s * torch.sin(th_)
    b = s * torch.cos(th_)
    c = th_ ** 2 + sig_ ** 2
    A1 = torch.where(st, ((sig_ - 1) * s + 1) / sig_ ** 2, (a * sig_ + (1 - b) * th_) / (th_ * c))
    B1 = torch.where(st, (s * 0.5 * sig_ ** 2 + s - 1 - sig_ * s) / sig_ ** 3,
                     (C - ((b - 1) * sig_ + a * th_) / c) / th_ ** 2)
    A = torch.where(ss, A0, A1)
    B = torch.where(ss, B0, B1)
    I = torch.eye(3, dtype=om.dtype, device=om.device).expand_as(Om)
    return A[..., None, None] * Om + B[..., None, None] * Om2 + C[..., None, None] * I


@torch.no_grad()
def sim3_geodesic(s, R, t, w):
    """T(w) = exp(w log T) for one Sim(3) (s scalar, R (3,3), t (3,)) and weights w (N,).
    Returns scales (N,), rotations (N, 3, 3), translations (N, 3) in the input dtype."""
    dt = R.dtype
    s, R, t, w = (x.double() for x in (torch.as_tensor(s, device=R.device), R, t, w))
    sig = torch.log(s).reshape(1)
    om = so3_log(R[None])
    u = torch.linalg.solve(_sim3_W(om, sig), t[None, :, None])[..., 0]          # (1, 3)
    om_w = w[:, None] * om
    sig_w = w * sig
    R_w = so3_exp(om_w)
    t_w = (_sim3_W(om_w, sig_w) @ (w[:, None] * u)[..., None])[..., 0]
    return torch.exp(sig_w).to(dt), R_w.to(dt), t_w.to(dt)


@torch.no_grad()
def umeyama(x, y, trim=3.0):
    """Closed-form Sim(3) with y ~ s R x + t (Umeyama 1991), refitted once on the points whose
    residual is below trim x median. Returns s (scalar tensor), R (3,3), t (3,), residual median."""
    def fit(x, y):
        mx, my = x.mean(0), y.mean(0)
        xc, yc = x - mx, y - my
        S = yc.T @ xc / len(x)
        U, D, Vt = torch.linalg.svd(S)
        F = torch.eye(3, dtype=x.dtype, device=x.device)
        F[2, 2] = torch.sign(torch.linalg.det(U) * torch.linalg.det(Vt))
        R = U @ F @ Vt
        s = (D * F.diagonal()).sum() / (xc ** 2).sum(1).mean()
        return s, R, my - s * R @ mx
    x, y = x.double(), y.double()
    s, R, t = fit(x, y)
    r = (y - (s * x @ R.T + t)).norm(dim=1)
    keep = r <= trim * r.median()
    if keep.sum() >= 10:
        s, R, t = fit(x[keep], y[keep])
        r = (y[keep] - (s * x[keep] @ R.T + t)).norm(dim=1)
    return s.float(), R.float(), t.float(), float(r.median())
