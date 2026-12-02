"""Checks for the monocular depth prior (run in the i3dgs env on a GPU):
  1. the precomputed-colour pass equals the rasteriser's own invdepth output;
  2. it has gradients w.r.t. positions / opacities / scales (the native invdepth has none);
  3. a finite-difference check of d(sum invdepth)/d(z) on one Gaussian;
  4. the scale/shift-invariant loss is ~0 for an affinely related target and > 0 otherwise.
    python scripts/test_depth_prior.py
"""
import math
import os
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer, rasterize_gaussians
from utils import getProjectionMatrix, focal2fov

torch.manual_seed(0)
W, H, f, N = 160, 120, 150.0, 3000
fov = focal2fov(f, W), focal2fov(f, H)
proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fov[0], fovY=fov[1]).transpose(0, 1).cuda()
V = torch.eye(4, device="cuda")                      # camera at origin looking down +z
settings = GaussianRasterizationSettings(H, W, math.tan(fov[0] / 2), math.tan(fov[1] / 2), torch.zeros(3, device="cuda"),
                                         1.0, V @ proj, 0, torch.zeros(3, device="cuda"), False, False)

xyz = torch.cat([torch.rand(N, 2, device="cuda") * 2 - 1, torch.rand(N, 1, device="cuda") * 3 + 2], 1)
xyz[:, :2] *= xyz[:, 2:]
xyz.requires_grad_(True)
op_raw = torch.full((N, 1), 0.5, device="cuda", requires_grad=True)
ls = torch.full((N, 3), math.log(0.03), device="cuda", requires_grad=True)
rot = torch.tensor([[1.0, 0, 0, 0]], device="cuda").repeat(N, 1).requires_grad_(True)
dc = torch.rand(N, 1, 3, device="cuda")
sh = torch.zeros(N, 0, 3, device="cuda")


def native():
    r = GaussianRasterizer(settings)
    return r(xyz, torch.zeros_like(xyz), torch.sigmoid(op_raw), dc, sh, torch.exp(ls), F.normalize(rot, dim=-1), V)


def precomp(x=None):
    x = xyz if x is None else x
    z = x @ V[:3, 2] + V[3, 2]
    inv = (1 / z.clamp_min(1e-4))[:, None].expand(-1, 3).contiguous()
    e = torch.empty(0, device="cuda")
    return rasterize_gaussians(x, torch.zeros_like(x), e, e, inv, torch.sigmoid(op_raw), torch.exp(ls),
                               F.normalize(rot, dim=-1), e, V, settings)


ok = True
_, inv_native, _, _ = native()
col, _, _, _ = precomp()
err = (col[0] - inv_native[0]).abs().max().item()
print(f"1. max |precomp - native invdepth| = {err:.2e} (max invdepth {inv_native.max().item():.3f})")
ok &= err < 1e-4

col[:1].sum().backward()
g = [t.grad.abs().sum().item() for t in (xyz, op_raw, ls)]
print(f"2. |grad| xyz {g[0]:.3e} opacity {g[1]:.3e} scale {g[2]:.3e}")
ok &= all(v > 0 for v in g)

i = int(((xyz[:, 2] < 2.5) & (xyz[:, :2].norm(dim=1) < 0.5)).nonzero()[0])
an = xyz.grad[i, 2].item()
with torch.no_grad():
    eps = 1e-3
    xp, xm = xyz.detach().clone(), xyz.detach().clone()
    xp[i, 2] += eps; xm[i, 2] -= eps
    fd = (precomp(xp)[0][:1].sum() - precomp(xm)[0][:1].sum()).item() / (2 * eps)
print(f"3. d/dz of Gaussian {i}: analytic {an:.4e} finite diff {fd:.4e}")
ok &= abs(an - fd) <= 0.2 * abs(fd) + 1e-3


def ssi_loss(D, M, w):
    sw = w.sum(); Dd = D.detach()
    mm, md = (w * M).sum() / sw, (w * Dd).sum() / sw
    a = (w * (M - mm) * (Dd - md)).sum() / sw / ((w * (M - mm) ** 2).sum() / sw)
    T = a * M + (md - a * mm)
    return ((w * (D - T).abs()).sum() / sw / ((w * Dd).sum() / sw)).item()


D = inv_native.detach()
w = (D > 1e-6).float()
M_aff = (D - 0.1) / 2.5
l0, l1 = ssi_loss(D, M_aff, w), ssi_loss(D, torch.rand_like(D), w)
print(f"4. ssi loss affine target {l0:.2e}, random target {l1:.3f}")
ok &= l0 < 1e-4 and l1 > 0.05
print("ALL PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
