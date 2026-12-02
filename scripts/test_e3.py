"""E3 self-test (no dataset, ~1 min). Run from the i3dgs folder:  python scripts/test_e3.py"""
import math
import os
import sys
import tempfile
import types

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from scene.e3_atlas import Atlas, satellite_argv          # noqa: E402
from scene.e3_tools import ransac_sim3, merge_hierarchies, gt_centres, sim3_error, apply_sim3_points, estimate_sim3  # noqa: E402

torch.set_grad_enabled(False)
OK = True


def check(name, cond, detail=""):
    global OK
    OK &= bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")


def rot(v):
    v = np.asarray(v, float)
    th = np.linalg.norm(v)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / th
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


# ------------------------------------------------------------------------------------
def test_argv():
    print("Satellite command line")
    argv = ["-s", "data/X", "-m", "out", "--test_hold", "30", "--segment_k", "4", "--segment_order", "0,2,1,3",
            "--e3_satellites", "1", "--e3_sat_gpu=1", "--shuffle", "--lc_rotate_sh", "--model_path=o2"]
    out = satellite_argv(argv)
    check("main-only flags removed, the rest kept", out == ["-s", "data/X", "--test_hold", "30", "--lc_rotate_sh"], str(out))


# ------------------------------------------------------------------------------------
class FakeProc:
    def __init__(self):
        self.pid = 0

    def wait(self):
        return 0


def make_atlas(tmp, n_standby=1, max_sats=4):
    args = types.SimpleNamespace(e3_min_group=0, num_keyframes_miniba_bootstrap=8, e3_link_k=5, e3_min_matches=100,
                                 e3_satellites=n_standby, e3_sat_gpu="1", e3_keep_standby=True,
                                 e3_max_satellites=max_sats)

    def matcher(a, b, rot_idx, remove_outliers=False):
        n = 150 if a.group == b.group else 3                    # frames of the same place match
        return types.SimpleNamespace(idx=torch.arange(n))
    task = types.SimpleNamespace(args=args, model_path=tmp, matcher=matcher, _e3={"reg": {}, "status": {}})
    task._e3_state = lambda: task._e3

    launched = []

    def fake_launch(self):
        k = self.n_launched
        self.n_launched += 1
        d = os.path.join(tmp, f"sat{k}")
        os.makedirs(d, exist_ok=True)
        q = os.path.join(d, "queue.txt")
        open(q, "w").close()
        launched.append(k)
        return {"id": k, "dir": d, "queue": q, "proc": FakeProc(), "log": open(os.devnull, "w"),
                "launched_t": 0.0, "members": [], "vpr": [], "kpts": [], "assigned_t": None}
    Atlas._launch = fake_launch
    return Atlas(task), task, launched


def shelved(name, group, centroids, g):
    v = centroids[group] + 0.05 * torch.randn(centroids.shape[1], generator=g)
    return {"info": {"name": name}, "vpr_feature": torch.nn.functional.normalize(v, dim=0)[None],
            "kpts": types.SimpleNamespace(group=group)}


def test_grouping():
    print("Shelf grouping: 16 shelved frames forming two disconnected groups of 8")
    g = torch.Generator().manual_seed(0)
    cent = torch.nn.functional.normalize(torch.randn(3, 256, generator=g), dim=1)
    with tempfile.TemporaryDirectory() as tmp:
        atlas, task, launched = make_atlas(tmp)
        check("one standby launched at start", launched == [0])
        order = [("a", i) for i in range(8)] + [("b", i) for i in range(8)]
        rng = np.random.default_rng(0)
        rng.shuffle(order)                                      # the two places interleave on the shelf
        for grp, i in order:
            atlas.on_shelved(shelved(f"{grp}{i}", 0 if grp == "a" else 1, cent, g))
        check("two satellites started, one per group", len(atlas.sats) == 2, f"({len(atlas.sats)})")
        groups = [set(s["members"]) for s in atlas.sats]
        expect = [{f"a{i}" for i in range(8)}, {f"b{i}" for i in range(8)}]
        check("each satellite received exactly one group", sorted(groups, key=min) == expect)
        check("first group used the pre-warmed standby, second a fresh standby", atlas.stats["cold_starts"] == 0,
              f"(cold starts {atlas.stats['cold_starts']}, launched {launched})")
        # later frames of each place are routed to their satellite
        for grp, gi in (("a", 0), ("b", 1)):
            atlas.on_shelved(shelved(f"{grp}_late", gi, cent, g))
        sat_of = {n: s["id"] for s in atlas.sats for n in s["members"]}
        check("later frames routed to the right satellite",
              sat_of.get("a_late") == sat_of.get("a0") and sat_of.get("b_late") == sat_of.get("b0"))
        q0 = open(atlas.sats[0]["queue"]).read().split()
        check("queue file lists the group then the routed frame", len(q0) == 9 and q0[-1].endswith("_late"), str(q0[-2:]))
        # 7 frames of a third place: not enough for a satellite; a frame the main map registered does not count
        for i in range(7):
            atlas.on_shelved(shelved(f"c{i}", 2, cent, g))
        check("a group of 7 waits on the shelf", len(atlas.sats) == 2)
        task._e3["reg"]["c_main"] = {}
        atlas.on_shelved(shelved("c_main", 2, cent, g))         # shelved once, but already in the main map
        check("frames registered by the main map are not counted", len(atlas.sats) == 2)
        atlas.on_shelved(shelved("c7", 2, cent, g))
        check("the 8th frame of the third place starts a third satellite", len(atlas.sats) == 3)
        atlas.on_shelved(shelved("a0", 0, cent, g))
        check("a re-shelved frame is not processed twice", sum("a0" in s["members"] for s in atlas.sats) == 1)
    with tempfile.TemporaryDirectory() as tmp:                  # satellite cap
        atlas, task, launched = make_atlas(tmp, max_sats=1)
        for grp, gi in (("a", 0), ("b", 1)):
            for i in range(8):
                atlas.on_shelved(shelved(f"{grp}{i}", gi, cent, g))
        check("cap of 1: second group stays on the shelf, no extra standby",
              len(atlas.sats) == 1 and atlas.stats["groups_over_cap"] >= 1 and launched == [0],
              f"(sats {len(atlas.sats)}, over cap {atlas.stats['groups_over_cap']}, launched {launched})")


# ------------------------------------------------------------------------------------
def test_ransac():
    print("Inter-map Sim(3) (RANSAC + Umeyama)")
    rng = np.random.default_rng(1)
    y = rng.normal(size=(600, 3)) * 2
    T = {"s": 0.6, "R": rot([.7, -.1, .3]), "t": np.array([.2, .5, -.4])}
    x = apply_sim3_points(T, y) + rng.normal(size=y.shape) * 0.005
    x[:240] += rng.normal(size=(240, 3)) * 2                      # 40% wrong matches
    gx = rng.integers(0, 10, 600)
    gy = rng.integers(0, 10, 600)
    r = ransac_sim3(torch.tensor(x), torch.tensor(y), gx, gy, iters=2000)
    check("accepted, inliers found", r["accepted"] and abs(r["inliers"] - 360) < 25, f"({r['inliers']} / 600, true 360)")
    check("scale and rotation recovered", abs(r["s"] - 0.6) < 2e-3 and np.abs(np.asarray(r["R"]) - T["R"]).max() < 3e-3,
          f"(scale {r['s']:.4f})")
    r2 = ransac_sim3(torch.tensor(x[:300]), torch.tensor(y[:300]), np.zeros(300), np.zeros(300))
    check("rejected when inliers come from a single keyframe", not r2["accepted"])


def test_gt_and_error():
    print("Ground truth and Sim(3) error")
    rng = np.random.default_rng(2)
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(os.path.join(d, "images"))
        ts = np.arange(100) * 0.033 + 1000.0
        G = rng.normal(size=(100, 3))
        with open(os.path.join(d, "groundtruth.txt"), "w") as f:
            f.write("# timestamp tx ty tz qx qy qz qw\n")
            for t, c in zip(ts, G):
                f.write(f"{t + 0.004:.4f} {c[0]} {c[1]} {c[2]} 0 0 0 1\n")
        for t in ts:
            open(os.path.join(d, "images", f"{t:.6f}.png"), "w").close()
        gt = gt_centres(d)
        check("raw TUM groundtruth.txt associated by timestamp", len(gt) == 100)
        names = sorted(gt)
        A = {"s": 0.5, "R": rot([.2, .1, .9]), "t": np.array([3., 0, 1])}
        B = {"s": 2.0, "R": rot([-.5, .3, .2]), "t": np.array([-1., 4, 2])}
        inv = lambda T, p: (p - T["t"]) @ T["R"] / T["s"]          # map coordinates whose GT is p
        ref = {n: inv(A, gt[n]) for n in names[:60]}
        mov = {n: inv(B, gt[n]) for n in names[40:]}
        # exact moved->ref transform
        s_t = B["s"] / A["s"]                                    # ref = A^-1(B(mov))
        R_t = A["R"].T @ B["R"]
        t_t = A["R"].T @ (B["t"] - A["t"]) / A["s"]
        e = sim3_error({"s": s_t, "R": R_t, "t": t_t}, ref, mov, gt)
        check("exact transform gives zero error", e["rotation_deg"] < 1e-3 and e["scale_error_pct"] < 1e-3
              and e["position_error_mean_pct_of_extent"] < 1e-3, str({k: round(v, 6) for k, v in e.items()}))
        e2 = sim3_error({"s": s_t * 1.05, "R": R_t, "t": t_t}, ref, mov, gt)
        check("5% scale error is reported as 5%", abs(e2["scale_error_pct"] - 5) < 0.01)


def test_merge_ply():
    print("Merging two saved hierarchies")
    from scene.hierarchy_io import _write_ply, _read_ply
    from scene.lc_correction import _sh_basis
    rng = np.random.default_rng(3)
    fields = (["x", "y", "z"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)] + ["opacity"]
              + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)] + ["kf_id"]
              + [f"child_{i}" for i in range(4)] + ["parent", "id_in_hierarchy"])

    def make(n, kf0):
        dt = [(f, "i4") if f in ("kf_id", "parent", "id_in_hierarchy") or f.startswith("child_") else (f, "f4") for f in fields]
        v = np.zeros(n, dtype=dt)
        for f in fields:
            v[f] = rng.normal(size=n)
        v["kf_id"] = kf0 + np.arange(n) % 5
        for i in range(4):
            v[f"child_{i}"] = -1
        v["parent"] = -1
        v["parent"][4:] = 0                                     # nodes 4.. are children of node 0
        v["child_0"][0] = 4
        v["id_in_hierarchy"] = np.arange(n)
        return v
    with tempfile.TemporaryDirectory() as d:
        a, b = make(10, 0), make(8, 0)
        _write_ply(os.path.join(d, "a.ply"), a)
        _write_ply(os.path.join(d, "b.ply"), b)
        sim = {"s": 1.3, "R": rot([.4, -.6, .2]).tolist(), "t": [0.5, -1.0, 2.0]}
        info = merge_hierarchies(os.path.join(d, "a.ply"), os.path.join(d, "b.ply"), sim, os.path.join(d, "m.ply"))
        m = _read_ply(os.path.join(d, "m.ply"))["vertex"].data
        check("node count", len(m) == 18 and info["merged_nodes"] == 18)
        pb = np.stack([b["x"], b["y"], b["z"]], -1)
        pm = np.stack([m["x"][10:], m["y"][10:], m["z"][10:]], -1)
        check("moved positions = s R p + t", np.abs(pm - apply_sim3_points(sim, pb)).max() < 1e-4)
        check("reference map untouched", np.abs(m["x"][:10] - a["x"]).max() == 0)
        check("hierarchy links offset", int(m["child_0"][10]) == 14 and int(m["parent"][14]) == 10
              and int(m["id_in_hierarchy"][17]) == 17 and int(m["child_1"][10]) == -1)
        check("keyframe ids kept distinct", int(m["kf_id"][10:].min()) > int(m["kf_id"][:10].max()))
        check("log-scale shifted by log s", np.abs(m["scale_0"][10:] - (b["scale_0"] + math.log(1.3))).max() < 1e-5)
        # view-dependent colour: seen from the rotated direction it must be unchanged
        R = torch.tensor(sim["R"], dtype=torch.float64)
        d0 = torch.nn.functional.normalize(torch.randn(50, 3, dtype=torch.float64), dim=1)
        c_old = torch.tensor(np.stack([b[f"f_rest_{i}"] for i in range(45)], -1), dtype=torch.float64).reshape(8, 15, 3)
        c_new = torch.tensor(np.stack([m[f"f_rest_{i}"][10:] for i in range(45)], -1), dtype=torch.float64).reshape(8, 15, 3)
        col_old = torch.einsum("nj,kjc->knc", _sh_basis(d0), c_old)
        col_new = torch.einsum("nj,kjc->knc", _sh_basis(d0 @ R.T), c_new)
        err = (col_new - col_old).abs().max().item()
        check("SH colour rotated consistently", err < 1e-4, f"({err:.1e})")


def _export(names, pts_world, ids, feats_bank, vpr_bank, Rt, has_frac, rng):
    """Synthetic export: keyframe j sees landmarks ids[j]; descriptors are per-landmark (+ noise)."""
    kp, ft, p3, hs, offs = [], [], [], [], [0]
    for j, idx in enumerate(ids):
        f = feats_bank[idx] + rng.normal(size=(len(idx), feats_bank.shape[1])) * 0.02
        ft.append((f / np.linalg.norm(f, axis=1, keepdims=True)).astype(np.float16))
        kp.append(rng.uniform(0, 600, (len(idx), 2)).astype(np.float32))
        p3.append(pts_world[idx].astype(np.float32))
        hs.append(rng.uniform(size=len(idx)) < has_frac)
        offs.append(offs[-1] + len(idx))
    return {"names": names, "Rt": np.stack(Rt), "offsets": np.array(offs), "kpts": np.concatenate(kp),
            "feats": np.concatenate(ft), "pts3d": np.concatenate(p3), "has": np.concatenate(hs),
            "vpr": np.stack(vpr_bank)}


def test_export_merge():
    print("Merge from exports (descriptor matching + VPR shortlist + RANSAC)")
    rng = np.random.default_rng(3)
    L = rng.normal(size=(3000, 3)) * 2                              # landmarks, main-map frame
    F = rng.normal(size=(3000, 64))
    F /= np.linalg.norm(F, axis=1, keepdims=True)
    T = {"s": 1.7, "R": rot([.2, .9, -.4]), "t": np.array([1.0, -2.0, .5])}   # main <- sat
    Ti = {"s": 1 / T["s"], "R": T["R"].T, "t": -T["R"].T @ T["t"] / T["s"]}
    Ls = apply_sim3_points(Ti, L)                                   # same landmarks, satellite frame
    place = rng.normal(size=(30, 2, 16)).astype(np.float32)         # VPR descriptor per place (S=2)
    place /= np.linalg.norm(place, axis=-1, keepdims=True)
    blocks = [np.arange(100 * p, 100 * p + 300) % 3000 for p in range(30)]
    eye = [np.eye(4)] * 30
    main = _export([f"m{p}" for p in range(30)], L, blocks, F, list(place), eye, 0.6, rng)
    # satellite sees places 10..19 with different keypoint subsets
    sb = [rng.choice(blocks[p], 250, replace=False) for p in range(10, 20)]
    sat = _export([f"s{p}" for p in range(10)], Ls, sb, F, list(place[10:20] + 0.01), eye[:10], 0.6, rng)
    r = estimate_sim3(main, sat, k=3, min_cossim=0.82, min_matches=20)
    d = r["diag"]
    check("VPR shortlist used, matches found", d["vpr_ok"] and d["accepted_pairs"] > 0 and sum(d["with_3d"]) > 100,
          f"({d['accepted_pairs']} pairs, {sum(d['with_3d'])} 3D-3D)")
    check("accepted, Sim(3) recovered", r["accepted"] and abs(r["s"] - 1.7) < 1e-2
          and np.abs(np.asarray(r["R"]) - T["R"]).max() < 1e-2, f"(s {r.get('s', float('nan')):.4f})")
    rnd = rng.normal(size=sat["feats"].shape)
    sat_bad = dict(sat, feats=(rnd / np.linalg.norm(rnd, axis=1, keepdims=True)).astype(np.float16))
    r3 = estimate_sim3(main, sat_bad)
    check("unrelated descriptors -> not merged", not r3["accepted"], f"({r3.get('reason')})")


if __name__ == "__main__":
    test_argv()
    test_grouping()
    test_ransac()
    test_gt_and_error()
    test_merge_ply()
    test_export_merge()
    print("ALL PASSED" if OK else "SOME TESTS FAILED")
    sys.exit(0 if OK else 1)
