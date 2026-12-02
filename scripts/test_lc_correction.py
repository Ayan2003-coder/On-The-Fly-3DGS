"""E2 self-test (CPU only, ~1 min): SH rotation and the CPU-node loop-closure corrector.

    python scripts/test_lc_correction.py            # all tests
    python scripts/test_lc_correction.py --n 2000000 --bench   # + throughput benchmark

Simulates the real sequence of events on a fake hierarchy: loop closures, reloads of CPU
nodes (racing with the background worker), write-back of active nodes, creation of new
nodes, then checks every CPU node against an independently computed ground truth.
"""
import argparse
import os
import sys
import threading
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scene.lc_correction import StaleNodeCorrector, sh_rotation_blocks, rotate_sh_, _sh_basis  # noqa: E402
from utils import quat_to_rotmat, rotmat_to_quat  # noqa: E402

torch.set_grad_enabled(False)
OK = True


def check(name, cond, detail=""):
    global OK
    OK &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def rand_rot(k, g):
    q = torch.randn(k, 4, generator=g, dtype=torch.float64)
    return quat_to_rotmat(q / q.norm(dim=-1, keepdim=True)).float()


# ------------------------------------------------------------------------------------
def test_sh():
    print("SH rotation")
    g = torch.Generator().manual_seed(0)
    R = rand_rot(8, g).double()
    D = [b.double() for b in sh_rotation_blocks(R)]
    c = torch.randn(8, 15, 3, generator=g, dtype=torch.float64)
    c2 = c.clone()
    rotate_sh_(c2, D, torch.arange(8))
    d = torch.randn(8, 300, 3, generator=g, dtype=torch.float64)
    d = d / d.norm(dim=-1, keepdim=True)
    col_before = torch.einsum("knj,kjc->knc", _sh_basis(d), c)
    col_after = torch.einsum("knj,kjc->knc", _sh_basis(torch.einsum("kij,knj->kni", R, d)), c2)
    err = (col_after - col_before).abs().max().item()
    check("colour seen from R d after == colour seen from d before", err < 1e-5, f"(max err {err:.2e})")
    orth = max((b @ b.transpose(1, 2) - torch.eye(b.shape[1], dtype=b.dtype)).abs().max().item() for b in D)
    check("blocks orthogonal", orth < 1e-5, f"({orth:.2e})")
    I = sh_rotation_blocks(torch.eye(3)[None])
    check("identity rotation -> identity", max((b[0] - torch.eye(b.shape[1])).abs().max().item() for b in I) < 1e-5)


# ------------------------------------------------------------------------------------
class FakeHierarchy:
    def __init__(self, n, cap, n_kf, n_active, g):
        self.gaussian_nodes = {
            "xyz": {"val": torch.randn(cap, 3, generator=g)},
            "rotation": {"val": torch.randn(cap, 4, generator=g)},
            "scaling": {"val": torch.randn(cap, 3, generator=g) - 3},
            "f_rest": {"val": torch.randn(cap, 15, 3, generator=g)},
            "kf_id": {"val": torch.randint(0, n_kf, (cap,), generator=g, dtype=torch.int32)},
        }
        self.cpu_nodes_count = n
        self.update_lock = threading.Lock()
        self.active = torch.randperm(n, generator=g)[:n_active]

    @property
    def id_in_hierarchy(self):
        return self.active.int()


def make_loop(n_kf, g):
    k = n_kf // 2
    kf = torch.randint(0, n_kf, (k,), generator=g, dtype=torch.int32)        # with duplicates
    return {"kf_id_tensor": kf, "all_scales": torch.exp(0.1 * torch.randn(k, generator=g)),
            "all_dR": rand_rot(k, g), "all_dt": 0.3 * torch.randn(k, 3, generator=g)}


def apply_truth(truth, loop, n, rotate_sh):
    """Independent reference: the first occurrence of each keyframe id defines its transform."""
    kf_list = loop["kf_id_tensor"].tolist()
    first = {}
    for i, k in enumerate(kf_list):
        first.setdefault(k, i)
    kfs = truth["kf_id"][:n].long()
    D = sh_rotation_blocks(loop["all_dR"]) if rotate_sh else None
    for k, i in first.items():
        m = torch.where(kfs == k)[0]
        if len(m) == 0:
            continue
        s, R, t = loop["all_scales"][i], loop["all_dR"][i], loop["all_dt"][i]
        truth["xyz"][m] = s * truth["xyz"][m] @ R.T + t
        truth["R"][m] = R @ truth["R"][m]
        truth["scaling"][m] += torch.log(s)
        if D is not None:
            sub = truth["f_rest"][m]
            rotate_sh_(sub, D, torch.full((len(m),), i, dtype=torch.long))
            truth["f_rest"][m] = sub


def scenario(mode, rotate_sh, n=60000, seed=1, race=True, paired=False):
    g = torch.Generator().manual_seed(seed)
    n_kf, cap = 120, n + 20000
    h = FakeHierarchy(n, cap, n_kf, n // 10, g)
    nodes = h.gaussian_nodes
    initial = {k: v["val"].clone() for k, v in nodes.items()}
    truth = {"xyz": nodes["xyz"]["val"].clone(), "scaling": nodes["scaling"]["val"].clone(),
             "f_rest": nodes["f_rest"]["val"].clone(), "kf_id": nodes["kf_id"]["val"].clone(),
             "R": quat_to_rotmat(nodes["rotation"]["val"])}
    args = SimpleNamespace(lc_cpu_fix=mode, lc_rotate_sh=rotate_sh, lc_move_gaussians=True,
                           lc_fix_chunk=4096, model_path="", lc_paired_eval=paired)
    corr = StaleNodeCorrector(h, args)

    def reload(ids):                         # cut update: correct, then the nodes become active
        with h.update_lock:
            corr.ensure_corrected(ids.int())
        h.active = torch.unique(torch.cat([h.active, ids]))

    written = torch.zeros(cap, dtype=torch.bool)

    def cpu_ids():
        m = torch.ones(h.cpu_nodes_count, dtype=torch.bool)
        m[h.active] = False
        return torch.where(m)[0]

    def write_back(ids):                     # active nodes offloaded with their (correct) GPU values
        written[ids] = True
        with h.update_lock:
            nodes["xyz"]["val"][ids] = truth["xyz"][ids]
            nodes["scaling"]["val"][ids] = truth["scaling"][ids]
            nodes["f_rest"]["val"][ids] = truth["f_rest"][ids]
            nodes["rotation"]["val"][ids] = rotmat_to_quat(truth["R"][ids])
        h.active = h.active[~torch.isin(h.active, ids)]

    # loop 1
    loop1 = make_loop(n_kf, g)
    apply_truth(truth, loop1, h.cpu_nodes_count, rotate_sh)
    corr.register_loop(loop1, kf_index=1)
    cpu = cpu_ids()
    if race:                                  # reloads while the worker is busy
        for _ in range(5):
            reload(cpu[torch.randperm(len(cpu), generator=g)[:800]])
            time.sleep(0.002)
    write_back(h.active[torch.randperm(len(h.active), generator=g)[:1500]])
    # new nodes created from (corrected) GPU data
    new = torch.arange(n, n + 5000)
    h.cpu_nodes_count += 5000
    # (their truth rows already equal their stored values: they are created after loop 1)
    # loop 2
    loop2 = make_loop(n_kf, g)
    apply_truth(truth, loop2, h.cpu_nodes_count, rotate_sh)
    corr.register_loop(loop2, kf_index=2)
    if race:
        cpu = cpu_ids()
        reload(cpu[torch.randperm(len(cpu), generator=g)[:2000]])
    corr.finish()

    n_all = h.cpu_nodes_count
    ids = cpu_ids()
    if mode == "off":
        keep = ids[~written[ids]]
        untouched = all(torch.equal(nodes[k]["val"][keep], initial[k][keep]) for k in nodes)
        check("off: CPU nodes left stale (original behaviour)", untouched)
        check("off: stale reloads counted", corr.stats["stale_reloaded_uncorrected"] > 0,
              f"({corr.stats['stale_reloaded_uncorrected']})")
        if paired:
            sh = h.lc_shadow
            tag = f"paired{'+sh' if rotate_sh else ''}"
            check(f"{tag}: shadow built", sh is not None and len(sh["ids"]) > 0,
                  f"({0 if sh is None else len(sh['ids'])} stale nodes)")
            # stored value, replaced by the shadow where there is one, must equal the truth everywhere
            fixed = {k: nodes[k]["val"][ids].clone() for k in ("xyz", "rotation", "scaling", "f_rest")}
            pos = torch.searchsorted(sh["ids"], ids).clamp(max=len(sh["ids"]) - 1)
            has = sh["ids"][pos] == ids
            for k in ("xyz", "rotation", "scaling", "f_rest"):
                if sh[k] is not None:
                    fixed[k][has] = sh[k][pos[has]]
            ex = (fixed["xyz"] - truth["xyz"][ids]).abs().max().item()
            er = (quat_to_rotmat(fixed["rotation"]) - truth["R"][ids]).abs().max().item()
            es = (fixed["scaling"] - truth["scaling"][ids]).abs().max().item()
            check(f"{tag}: stale nodes + shadow == ground truth (position, orientation, scale)",
                  max(ex, er) < 1e-4 and es < 1e-5, f"({ex:.1e}, {er:.1e}, {es:.1e})")
            if rotate_sh:
                ef = (fixed["f_rest"] - truth["f_rest"][ids]).abs().max().item()
                check(f"{tag}: SH", ef < 1e-4, f"({ef:.1e})")
            check(f"{tag}: model itself left untouched", all(
                torch.equal(nodes[k]["val"][keep], initial[k][keep]) for k in nodes))
        return corr.stats
    ex = (nodes["xyz"]["val"][ids] - truth["xyz"][ids]).abs().max().item()
    es = (nodes["scaling"]["val"][ids] - truth["scaling"][ids]).abs().max().item()
    er = (quat_to_rotmat(nodes["rotation"]["val"][ids]) - truth["R"][ids]).abs().max().item()
    tag = f"{mode}{'+sh' if rotate_sh else ''}"
    check(f"{tag}: every CPU node position == ground truth", ex < 1e-4, f"(max err {ex:.2e}, {len(ids)} nodes)")
    check(f"{tag}: scale", es < 1e-5, f"({es:.2e})")
    check(f"{tag}: orientation", er < 1e-4, f"({er:.2e})")
    if rotate_sh:
        ef = (nodes["f_rest"]["val"][ids] - truth["f_rest"][ids]).abs().max().item()
        check(f"{tag}: SH coefficients", ef < 1e-4, f"({ef:.2e})")
    else:
        check(f"{tag}: SH untouched", torch.equal(nodes["f_rest"]["val"][:n], initial["f_rest"][:n]))
    s = corr.stats
    print(f"         corrected: background {s['corrected_background']}, on reload {s['corrected_on_reload']}, "
          f"sync {s['corrected_sync']}, at finish {s['corrected_at_finish']}")
    return s


def test_sim3():
    print("Sim(3) geodesic interpolation and Umeyama (step 4)")
    from poses.sim3 import sim3_geodesic, umeyama, so3_exp
    g = torch.Generator().manual_seed(5)

    def mat(s, R, t):
        M = torch.eye(4, dtype=torch.float64).repeat(len(s), 1, 1)
        M[:, :3, :3] = s[:, None, None] * R
        M[:, :3, 3] = t
        return M
    e1 = e2 = e3 = 0.0
    for _ in range(50):
        s = torch.exp(0.3 * torch.randn(1, generator=g, dtype=torch.float64))[0]
        R = so3_exp(0.8 * torch.randn(1, 3, generator=g, dtype=torch.float64))[0]
        t = torch.randn(3, generator=g, dtype=torch.float64)
        w = torch.rand(2, generator=g, dtype=torch.float64)
        one = mat(*sim3_geodesic(s, R, t, torch.ones(1, dtype=torch.float64)))[0]
        e1 = max(e1, (one - mat(s[None], R[None], t[None])[0]).abs().max().item())
        e2 = max(e2, (mat(*sim3_geodesic(s, R, t, torch.zeros(1, dtype=torch.float64)))[0] - torch.eye(4, dtype=torch.float64)).abs().max().item())
        Ta, Tb = mat(*sim3_geodesic(s, R, t, w[:1])), mat(*sim3_geodesic(s, R, t, w[1:]))
        Tab = mat(*sim3_geodesic(s, R, t, w.sum()[None]))
        e3 = max(e3, (Ta @ Tb - Tab).abs().max().item())
    check("geodesic: w=1 gives T, w=0 gives identity", e1 < 1e-9 and e2 < 1e-12, f"({e1:.1e}, {e2:.1e})")
    check("geodesic: T(a) T(b) = T(a+b)", e3 < 1e-9, f"({e3:.1e})")
    s0, R0, t0 = 1.07, so3_exp(torch.tensor([[0.02, -0.03, 0.05]]))[0], torch.tensor([0.1, -0.2, 0.05])
    x = 2 * torch.randn(2000, 3, generator=g)
    y = s0 * x @ R0.T + t0 + 0.005 * torch.randn(2000, 3, generator=g)
    y[:200] += torch.randn(200, 3, generator=g)                        # 10% outliers
    s, R, t, res = umeyama(x, y)
    check("umeyama recovers s, R, t despite 10% outliers",
          abs(float(s) - s0) < 1e-3 and (R - R0).abs().max() < 1e-3 and (t - t0).abs().max() < 2e-3,
          f"(scale err {abs(float(s) - s0):.1e})")


def test_duplicates():
    print("Duplicate detection (step 3)")
    from scene.lc_fusion import find_duplicates, side_masks, weaker
    g = torch.Generator().manual_seed(7)
    n = 3000
    xyz_a = 4 * torch.rand(n, 3, generator=g)
    sc_a = torch.log(0.02 + 0.01 * torch.rand(n, 3, generator=g))
    q_a = torch.randn(n, 4, generator=g)
    dc_a = torch.randn(n, 1, 3, generator=g)
    # side B: 500 true duplicates (small offset, same colour), 300 with a different colour,
    # 300 offset by ~10 sigma, and 1000 unrelated Gaussians elsewhere
    dup, col, far = torch.arange(0, 500), torch.arange(500, 800), torch.arange(800, 1100)
    xyz_b = torch.cat([xyz_a[dup] + 0.004 * torch.randn(500, 3, generator=g),
                       xyz_a[col] + 0.004 * torch.randn(300, 3, generator=g),
                       xyz_a[far] + 0.25 * torch.nn.functional.normalize(torch.randn(300, 3, generator=g), dim=-1),
                       4 * torch.rand(1000, 3, generator=g) + torch.tensor([10.0, 0, 0])])
    nb = len(xyz_b)
    sc_b = torch.cat([sc_a[dup], sc_a[col], sc_a[far], torch.log(0.02 * torch.ones(1000, 3))])
    q_b = torch.cat([q_a[dup], q_a[col], q_a[far], torch.randn(1000, 4, generator=g)])
    dc_b = torch.cat([dc_a[dup], dc_a[col] + 2.0, dc_a[far], torch.randn(1000, 1, 3, generator=g)])
    xyz = torch.cat([xyz_a, xyz_b]); sc = torch.cat([sc_a, sc_b]); q = torch.cat([q_a, q_b]); dc = torch.cat([dc_a, dc_b])
    kf = torch.cat([torch.full((n,), 10), torch.full((nb,), 200)])
    ma, mb = side_masks(kf, [8, 9, 10], [199, 200], margin=1)
    pa, pb, info = find_duplicates(xyz, sc, q, dc, ma, mb, tau_d=1.0, tau_c=0.1)
    found = set(zip(pa.tolist(), pb.tolist()))
    truth = {(int(i), n + j) for j, i in enumerate(dup.tolist())}
    rec = len(found & truth) / len(truth)
    prec = len(found & truth) / max(len(found), 1)
    check("finds planted duplicates (recall >= 0.95)", rec >= 0.95, f"(recall {rec:.3f}, {info})")
    check("ignores colour mismatches, ~7-sigma offsets and other regions (precision >= 0.99)", prec >= 0.99,
          f"(precision {prec:.3f})")
    op = torch.randn(len(xyz), 1, generator=g)
    k = set(weaker(pa, pb, op).tolist())
    expect = {a if op[a] < op[b] else b for a, b in zip(pa.tolist(), pb.tolist())}
    check("fusion removes exactly the less opaque copy of each pair", k == expect, f"({len(k)} removed)")


def bench(n):
    print(f"Throughput ({n} CPU nodes, one loop affecting ~all of them, SH on)")
    g = torch.Generator().manual_seed(3)
    h = FakeHierarchy(n, n, 200, 0, g)
    h.active = torch.zeros(0, dtype=torch.long)
    corr = StaleNodeCorrector(h, SimpleNamespace(lc_cpu_fix="sync", lc_rotate_sh=True, lc_move_gaussians=True,
                                                 lc_fix_chunk=65536, model_path=""))
    loop = make_loop(200, g)
    loop["kf_id_tensor"] = torch.arange(200, dtype=torch.int32)
    loop["all_scales"], loop["all_dR"], loop["all_dt"] = (torch.ones(200), rand_rot(200, g), torch.zeros(200, 3))
    t0 = time.perf_counter()
    corr.register_loop(loop)
    dt = time.perf_counter() - t0
    print(f"  {n / dt / 1e6:.2f} M nodes/s ({dt:.2f} s) with {torch.get_num_threads()} CPU threads")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2_000_000)
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    test_sh()
    print("CPU-node corrector (fake hierarchy, 2 loops, reloads racing the worker)")
    for mode, sh in [("sync", False), ("sync", True), ("async", False), ("async", True)]:
        scenario(mode, sh)
    scenario("off", False)
    test_sim3()
    test_duplicates()
    print("Paired evaluation shadow ('off' mode)")
    scenario("off", False, paired=True)
    scenario("off", True, paired=True)
    if a.bench:
        bench(a.n)
    print("ALL PASSED" if OK else "SOME TESTS FAILED")
    sys.exit(0 if OK else 1)
