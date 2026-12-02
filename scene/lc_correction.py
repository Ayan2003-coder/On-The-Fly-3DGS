#
# E2 (course project): loop-closure correction of hierarchy nodes held in CPU memory,
# and rotation of the view-dependent colour (SH) of every corrected Gaussian.
#
# i3dgs applies the per-keyframe Sim(3) loop-closure correction only to the active
# Gaussians on the GPU. Nodes offloaded to the CPU hierarchy keep their old pose and are
# reloaded stale. StaleNodeCorrector tracks, for every CPU node, how many loop closures
# have already been applied to it ("epoch"), corrects pending nodes in a background
# thread, and corrects any pending node synchronously just before it is reloaded, so a
# stale node never reaches the GPU.
#
# Locking: every access to the CPU node store and to the corrector state happens under
# hierarchy.update_lock (already held by the cut update; hierarchy creation is wrapped in
# it as well). The worker releases the lock between chunks.
#

import json
import math
import os
import threading
import time

import torch
import torch.nn.functional as F

from utils import quat_to_rotmat, rotmat_to_quat

# ---------------------------------------------------------------------------------------
# Spherical-harmonics rotation (bands 1..3, same basis and signs as the rasterizer)
# ---------------------------------------------------------------------------------------
_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
       -0.4570457994644658, 1.445305721320277, -0.5900435899266435)
SH_BANDS = (slice(0, 3), slice(3, 8), slice(8, 15))


def _sh_basis(d):
    """Real SH basis for bands 1..3 as evaluated in computeColorFromSH: (..., 3) -> (..., 15)."""
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    xx, yy, zz = x * x, y * y, z * z
    return torch.stack([
        -_C1 * y, _C1 * z, -_C1 * x,
        _C2[0] * x * y, _C2[1] * y * z, _C2[2] * (2 * zz - xx - yy), _C2[3] * x * z, _C2[4] * (xx - yy),
        _C3[0] * y * (3 * xx - yy), _C3[1] * x * y * z, _C3[2] * y * (4 * zz - xx - yy),
        _C3[3] * z * (2 * zz - 3 * xx - 3 * yy), _C3[4] * x * (4 * zz - xx - yy),
        _C3[5] * z * (xx - yy), _C3[6] * x * (xx - 3 * yy),
    ], dim=-1)


def _fibonacci_sphere(n, dtype=torch.float64):
    i = torch.arange(n, dtype=dtype) + 0.5
    phi = torch.acos(1 - 2 * i / n)
    theta = math.pi * (1 + 5 ** 0.5) * i
    return torch.stack([torch.cos(theta) * torch.sin(phi), torch.sin(theta) * torch.sin(phi), torch.cos(phi)], -1)


@torch.no_grad()
def sh_rotation_blocks(R, n_bands=3):
    """Per-band SH rotation matrices for rotations R (K, 3, 3).

    If the scene is rotated by R, a Gaussian seen from direction d is now seen from R d.
    The colour must not change, so the new coefficients c' satisfy f'(R d) = f(d), i.e.
    f'(x) = f(R^T x). With sample directions x_m: A c' = B c, A = Y(x), B = Y(R^T x),
    so c' = pinv(A) B c. Exact because each band is rotation invariant.
    Returns a list of (K, 2l+1, 2l+1) float32 tensors on R's device, for l = 1..n_bands.
    """
    dev = R.device
    Rd = R.detach().to("cpu", torch.float64)
    X = _fibonacci_sphere(64)
    A = _sh_basis(X)                                         # (M, 15)
    B = _sh_basis(torch.einsum("mj,kji->kmi", X, Rd))        # (K, M, 15) = Y(R^T x)
    return [(torch.linalg.pinv(A[:, b]) @ B[:, :, b]).to(dev, torch.float32) for b in SH_BANDS[:n_bands]]


@torch.no_grad()
def rotate_sh_(f_rest, blocks, idx):
    """In place: f_rest (N, n_coeffs, 3) <- per-band D[idx] @ f_rest. idx (N,) indexes the blocks."""
    n_bands = min(len(blocks), int(round(math.sqrt(f_rest.shape[1] + 1))) - 1)
    for b, D in zip(SH_BANDS[:n_bands], blocks[:n_bands]):
        f_rest[:, b] = torch.bmm(D[idx], f_rest[:, b])
    return f_rest


# ---------------------------------------------------------------------------------------
# Corrector for CPU hierarchy nodes
# ---------------------------------------------------------------------------------------
class StaleNodeCorrector:
    """mode: 'off'   original i3dgs (only counts stale nodes that get reloaded),
             'sync'  correct all affected CPU nodes in the main thread at loop closure,
             'async' correct them in a background thread, and on demand before a reload."""

    KEYS = ("xyz", "rotation", "scaling", "f_rest")

    def __init__(self, hierarchy, args):
        self.h = hierarchy
        self.mode = getattr(args, "lc_cpu_fix", "off")
        if not getattr(args, "lc_move_gaussians", True):
            self.mode = "off"                 # nothing is corrected on the GPU either
        self.rotate_sh = bool(getattr(args, "lc_rotate_sh", False))
        self.chunk = int(getattr(args, "lc_fix_chunk", 65536))
        # Paired evaluation: in 'off' mode, keep corrected copies of the still-stale nodes so the
        # final model can be evaluated twice (stale vs corrected), see paired_eval()
        self.paired = bool(getattr(args, "lc_paired_eval", False)) and self.mode == "off"
        # Step 3: evaluate the final model once more with duplicates across each loop removed
        self.fuse_eval = bool(getattr(args, "lc_fuse_eval", False))
        self.fuse_cfg = {"margin": int(getattr(args, "lc_fuse_kf_margin", 5)),
                         "tau_d": float(getattr(args, "lc_fuse_tau_d", 1.0)),
                         "tau_c": float(getattr(args, "lc_fuse_tau_c", 0.1)),
                         "prune_threshold": float(getattr(args, "prune_opacity_threshold", 0.05))}
        self.out_dir = getattr(args, "model_path", "")
        self.loops = []                       # per loop: kf (sorted), s, R, t, D (SH blocks or None)
        self.epoch = torch.zeros(0, dtype=torch.int32)   # loops already applied, per CPU node
        self.queue = torch.zeros(0, dtype=torch.long)    # pending node ids (async)
        self.qpos = 0
        self.pending_since = []               # registration times of loops not yet drained
        self.enabled = True
        self.stats = {
            "mode": self.mode, "rotate_sh": self.rotate_sh, "loops": [],
            "corrected_background": 0, "corrected_on_reload": 0, "corrected_sync": 0, "corrected_at_finish": 0,
            "stale_reloaded_uncorrected": 0,          # 'off' mode: stale nodes that reached the GPU
            "worker_time_s": 0.0, "main_thread_time_s": 0.0, "drain_latency_s": [],
        }
        self._disp_sum = 0.0
        self._disp_n = 0
        self._disp_max = 0.0
        self._disp_sample = []
        self._wake = threading.Event()
        self._stop = False
        self._thread = None
        if self.mode == "async":
            self._thread = threading.Thread(target=self._worker, daemon=True, name="lc-corrector")
            self._thread.start()

    # -- bookkeeping (update_lock held) -------------------------------------------------
    def _grow(self):
        n = self.h.cpu_nodes_count
        if n > len(self.epoch):
            # Nodes created since the last check were written from corrected GPU data
            self.epoch = torch.cat([self.epoch, torch.full((n - len(self.epoch),), len(self.loops), dtype=torch.int32)])

    def _active_ids(self):
        act = self.h.id_in_hierarchy.long().cpu()
        return act[(act >= 0) & (act < len(self.epoch))]

    # -- public API ----------------------------------------------------------------------
    @torch.no_grad()
    def register_loop(self, params, kf_index=-1):
        """Called by the main thread right after a loop closure moved the GPU Gaussians."""
        if not self.enabled or not params:
            return
        t0 = time.perf_counter()
        kf = params["kf_id_tensor"].long().cpu()
        order = torch.argsort(kf, stable=True)
        kf_sorted = kf[order]
        keep = torch.ones_like(kf_sorted, dtype=torch.bool)
        keep[1:] = kf_sorted[1:] != kf_sorted[:-1]        # first occurrence, as the GPU path
        sel = order[keep]
        R = params["all_dR"].detach().float().cpu()[sel]
        loop = {
            "kf": kf_sorted[keep],
            "s": params["all_scales"].detach().float().cpu().reshape(-1)[sel],
            "R": R,
            "t": params["all_dt"].detach().float().cpu().reshape(-1, 3)[sel],
            "D": sh_rotation_blocks(R) if self.rotate_sh else None,
            "sides": (list(params.get("old_kf_ids", [])), list(params.get("new_kf_ids", []))),
        }
        with self.h.update_lock:
            self._grow()
            n = len(self.epoch)
            L = len(self.loops) + 1
            act = self._active_ids()
            self.epoch[act] = L                           # corrected on the GPU just now
            self.loops.append(loop)
            node_kf = self.h.gaussian_nodes["kf_id"]["val"][:n].long()
            new = torch.where(torch.isin(node_kf, loop["kf"]) & (self.epoch < L))[0]
            ang = torch.rad2deg(torch.acos(((R.diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2).clamp(-1, 1)))
            info = {"keyframe": kf_index, "cpu_nodes": n, "affected_cpu_nodes": int(len(new)),
                    "active_corrected_on_gpu": int(len(act)), "loop_keyframes": int(len(loop["kf"])),
                    "rot_deg_median": float(ang.median()), "rot_deg_max": float(ang.max()),
                    "trans_median": float(loop["t"].norm(dim=-1).median()),
                    "scale_min": float(loop["s"].min()), "scale_max": float(loop["s"].max())}
            dup = params.get("dup_info")
            if dup:
                info["dup_pairs_active"] = dup.get("pairs", 0)
                info["fused_active"] = dup.get("fused", 0)
            if self.mode == "sync":
                done = self._correct_chunked(new, "corrected_sync")
                info["sync_time_s"] = time.perf_counter() - t0
                self.stats["main_thread_time_s"] += info["sync_time_s"]
                info["corrected"] = done
            elif self.mode == "async":
                rest = self.queue[self.qpos:]
                self.queue = torch.unique(torch.cat([rest, new]))
                self.qpos = 0
                self.pending_since.append(time.perf_counter())
            self.stats["loops"].append(info)
        print(f"\n[LC] loop at keyframe {kf_index}: {info['affected_cpu_nodes']} affected CPU nodes "
              f"(of {n}), {info['active_corrected_on_gpu']} active; rotation median {info['rot_deg_median']:.2f} deg "
              f"max {info['rot_deg_max']:.2f} deg; mode={self.mode}, rotate_sh={self.rotate_sh}",
              flush=True)
        if self.mode == "async":
            self._wake.set()

    @torch.no_grad()
    def ensure_corrected(self, ids):
        """Caller holds update_lock. Bring the given CPU nodes up to date before they are read."""
        if not self.enabled or not self.loops or ids.numel() == 0:
            return
        t0 = time.perf_counter()
        self._grow()
        self._correct_locked(ids.long().cpu(), "corrected_on_reload")
        self.stats["main_thread_time_s"] += time.perf_counter() - t0

    def finish(self):
        """Drain all pending corrections, stop the worker and write lc_stats.json."""
        if not self.enabled:
            return
        if self._thread is not None:
            self._stop = True
            self._wake.set()
            self._thread.join()
            self._thread = None
        with self.h.update_lock:
            if self.mode == "async" and self.qpos < len(self.queue):
                self._grow()
                self._correct_chunked(self.queue[self.qpos:], "corrected_at_finish")
                self.qpos = len(self.queue)
                self._mark_drained()
        if self.paired and self.loops:
            self._build_shadow()
        if self.fuse_eval and self.loops:
            sh = getattr(self.h, "lc_shadow", None) or {"ids": torch.zeros(0, dtype=torch.long), "xyz": None,
                                                        "rotation": None, "scaling": None, "f_rest": None}
            sh["sides"] = [lp["sides"] for lp in self.loops if lp["sides"][0] and lp["sides"][1]]
            sh["fuse"] = self.fuse_cfg
            self.h.lc_shadow = sh
        self.enabled = False
        s = self.stats
        disp = torch.tensor(self._disp_sample) if self._disp_sample else torch.zeros(1)
        s["corrected_total"] = (s["corrected_background"] + s["corrected_on_reload"]
                                + s["corrected_sync"] + s["corrected_at_finish"])
        s["displacement_mean"] = self._disp_sum / max(self._disp_n, 1)
        s["displacement_median"] = float(disp.median())
        s["displacement_max"] = self._disp_max
        lat = s["drain_latency_s"]
        print(f"[LC] summary: mode={self.mode}, rotate_sh={self.rotate_sh}, loops={len(self.loops)}, "
              f"corrected {s['corrected_total']} (background {s['corrected_background']}, "
              f"on reload {s['corrected_on_reload']}, sync {s['corrected_sync']}, at finish {s['corrected_at_finish']}), "
              f"stale reloaded uncorrected {s['stale_reloaded_uncorrected']}, "
              f"worker {s['worker_time_s']:.2f}s, main thread {s['main_thread_time_s']:.2f}s, "
              f"max drain latency {max(lat) if lat else 0:.2f}s, "
              f"shift median {s['displacement_median']:.4f} max {s['displacement_max']:.4f}", flush=True)
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            with open(os.path.join(self.out_dir, "lc_stats.json"), "w") as f:
                json.dump(s, f, indent=2)

    @torch.no_grad()
    def _build_shadow(self):
        """Corrected copies of every node still stale at the end ('off' mode), kept aside."""
        parts = {"ids": [], "xyz": [], "rotation": [], "scaling": [], "f_rest": []}
        with self.h.update_lock:
            self._grow()
            L = len(self.loops)
            pending = torch.where(self.epoch < L)[0]
            for a in range(0, len(pending), self.chunk):
                ids = pending[a:a + self.chunk]
                moved, vals, xyz0 = self._compute(ids, self.epoch[ids])
                if vals is None or not moved.any():
                    continue
                parts["ids"].append(ids[moved])
                for k in ("xyz", "rotation", "scaling", "f_rest"):
                    if vals[k] is not None:
                        parts[k].append(vals[k][moved])
                self._record_shift((vals["xyz"][moved] - xyz0[moved]).norm(dim=-1))
        if not parts["ids"]:
            self.h.lc_shadow = None
            self.stats["paired_stale_nodes"] = 0
            return
        shadow = {k: (torch.cat(v) if v else None) for k, v in parts.items()}
        order = torch.argsort(shadow["ids"])                    # sorted ids for searchsorted
        self.h.lc_shadow = {k: (v[order] if v is not None else None) for k, v in shadow.items()}
        self.stats["paired_stale_nodes"] = int(len(order))

    def stop(self):
        """Stop without draining (used on reset)."""
        self._stop = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self.enabled = False

    # -- worker ----------------------------------------------------------------------
    def _mark_drained(self):
        now = time.perf_counter()
        self.stats["drain_latency_s"] += [now - t for t in self.pending_since]
        self.pending_since = []

    def _worker(self):
        while True:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            if self._stop:
                return
            while not self._stop:
                with self.h.update_lock:
                    if self.qpos >= len(self.queue):
                        if self.pending_since:
                            self._mark_drained()
                        break
                    t0 = time.perf_counter()
                    ids = self.queue[self.qpos:self.qpos + self.chunk]
                    self.qpos += len(ids)
                    self._grow()
                    self._correct_locked(ids, "corrected_background")
                    self.stats["worker_time_s"] += time.perf_counter() - t0
                time.sleep(0)                               # let the main thread take the lock

    # -- the correction itself (update_lock held) -----------------------------------------
    def _correct_chunked(self, ids, counter):
        done = 0
        for a in range(0, len(ids), self.chunk):
            done += self._correct_locked(ids[a:a + self.chunk], counter)
        return done

    @torch.no_grad()
    def _compute(self, ids, e):
        """Corrected values for nodes ids (with epochs e < number of loops), without writing them.
        Returns (moved mask, values dict or None, old xyz)."""
        nodes = self.h.gaussian_nodes
        kf = nodes["kf_id"]["val"][ids].long()
        L = len(self.loops)
        hits = []                                   # which pending loops actually move each node
        for j in range(int(e.min()), L):
            lp = self.loops[j]
            pos = torch.searchsorted(lp["kf"], kf).clamp(max=len(lp["kf"]) - 1)
            hit = (lp["kf"][pos] == kf) & (e <= j)
            if hit.any():
                hits.append((lp, hit, pos[hit]))
        moved = torch.zeros(len(ids), dtype=torch.bool)
        for _, hit, _ in hits:
            moved |= hit
        if not hits:
            return moved, None, None
        xyz = nodes["xyz"]["val"][ids]
        rot = F.normalize(nodes["rotation"]["val"][ids], dim=-1)
        scl = nodes["scaling"]["val"][ids]
        frs = nodes["f_rest"]["val"][ids] if self.rotate_sh else None
        xyz0 = xyz.clone()
        for lp, hit, p in hits:
            s, R, t = lp["s"][p], lp["R"][p], lp["t"][p]
            xyz[hit] = s[:, None] * torch.bmm(R, xyz[hit].unsqueeze(-1)).squeeze(-1) + t
            rot[hit] = rotmat_to_quat(torch.bmm(R, quat_to_rotmat(rot[hit])))
            scl[hit] = scl[hit] + torch.log(s)[:, None]               # log-space scaling
            if frs is not None:
                sub = frs[hit]
                rotate_sh_(sub, lp["D"], p)
                frs[hit] = sub
        return moved, {"xyz": xyz, "rotation": rot, "scaling": scl, "f_rest": frs}, xyz0

    def _record_shift(self, d):
        if d.numel():
            self._disp_sum += float(d.sum())
            self._disp_n += d.numel()
            self._disp_max = max(self._disp_max, float(d.max()))
            if len(self._disp_sample) < 200_000:
                self._disp_sample += d[:4096].tolist()

    @torch.no_grad()
    def _correct_locked(self, ids, counter):
        if ids.numel() == 0:
            return 0
        ids = ids[ids < len(self.epoch)]
        e = self.epoch[ids]
        L = len(self.loops)
        stale = e < L
        ids, e = ids[stale], e[stale]
        if ids.numel() == 0:
            return 0
        moved, vals, xyz0 = self._compute(ids, e)

        if self.mode == "off":
            # Original behaviour: nothing is moved; count the stale nodes reaching the GPU
            if counter == "corrected_on_reload":
                self.stats["stale_reloaded_uncorrected"] += int(moved.sum())
            self.epoch[ids] = L
            return 0

        if vals is not None:
            m = moved
            nodes = self.h.gaussian_nodes
            for k, v in vals.items():
                if v is not None:
                    nodes[k]["val"][ids[m]] = v[m]
            self._record_shift((vals["xyz"][m] - xyz0[m]).norm(dim=-1))
        self.epoch[ids] = L
        n_moved = int(moved.sum())
        self.stats[counter] += n_moved
        return n_moved


# ---------------------------------------------------------------------------------------
# Paired evaluation: the same final model rendered with the CPU nodes stale and corrected
# ---------------------------------------------------------------------------------------
def _sign_test_p(wins, n):
    """Two-sided binomial sign test."""
    if n == 0:
        return float("nan")
    k = min(wins, n - wins)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


@torch.no_grad()
def paired_eval(sm, shadow, out_dir, ref_metrics=None):
    """Render the test frames of the final model several times; same model, so run-to-run noise cancels.
    Passes: 'stale' (what i3dgs reports) -> 'geometry' (stale CPU nodes corrected) -> 'geometry_sh'
    (+ SH rotation); with no stale nodes the first pass is 'as_is'. With Step 3 requested, one more pass
    on top of the last: duplicates across each loop removed ('<last>_fused')."""
    from fused_ssim import fused_ssim
    from utils import psnr
    from scene.lc_fusion import side_masks, find_duplicates, weaker, kill_logit

    h = sm.hierarchy
    nodes = h.gaussian_nodes
    ids = shadow["ids"]
    kfs = [kf for kf in sm.keyframes if kf.info["is_test"]]
    fuse = shadow.get("fuse") if shadow.get("sides") else None
    if (len(ids) == 0 and fuse is None) or not kfs or sm.args.skip_gs:
        print("[PAIRED] nothing to compare (no stale nodes, no loop sides, or no test frames)", flush=True)
        return None
    all_keys = [k for k in ("xyz", "rotation", "scaling", "f_rest") if shadow.get(k) is not None]
    geo = ["xyz", "rotation", "scaling"]
    if len(ids):
        passes = [("stale", []), ("geometry", geo)]
        if "f_rest" in all_keys:
            passes.append(("geometry_sh", geo + ["f_rest"]))
    else:
        passes = [("as_is", [])]
    sm._ensure_lpips()
    sm.harmonize_test_exposure()
    is_stale = torch.zeros(max(h.cpu_nodes_count, (int(ids.max()) + 1) if len(ids) else 0), dtype=torch.bool)
    if len(ids):
        is_stale[ids] = True
    orig = {k: nodes[k]["val"][ids].clone() for k in all_keys}

    def write_rows(key, idx, vals):          # idx: sorted unique CPU ids; store + any active GPU copies
        nodes[key]["val"][idx] = vals
        act = h.id_in_hierarchy.long().cpu()
        pos = torch.where(torch.isin(act, idx))[0]
        if pos.numel():
            rows_ = torch.searchsorted(idx, act[pos])
            dst = h.active_gaussians[key]["val"]
            dst[pos.to(dst.device)] = vals[rows_].to(dst.device, dst.dtype)

    def write(use_shadow):
        for k in all_keys:
            write_rows(k, ids, shadow[k] if k in use_shadow else orig[k])

    def run():
        out = []
        for kf in kfs:
            h.update_cut_for_test(kf.get_centre(), sm.render_tau)
            act = h.id_in_hierarchy.long().cpu()
            act = act[(act >= 0) & (act < len(is_stale))]
            gt = kf.image.cuda()
            img = sm.render_from_id(kf.index)["render"]
            mask = kf.mask.cuda() if kf.mask is not None else torch.ones_like(img[:1] > 0)
            mask = mask.expand_as(img)
            img, gt = img * mask, gt * mask
            out.append({
                "index": int(kf.index), "name": kf.info["name"],
                "psnr": float(psnr(img[mask], gt[mask])),
                "ssim": float(fused_ssim(img[None], gt[None], train=False).item()),
                "lpips": float(sm.lpips(img[None], gt[None]).item()) if sm.lpips is not None else float("nan"),
                "stale_in_cut": int(is_stale[act].sum()), "cut_size": int(len(act)),
            })
        return out

    rows = {}
    for name, keys in passes:
        write(keys)
        rows[name] = run()

    dup_info = None
    kill = None
    if fuse is not None:
        base_name, base_keys = passes[-1]
        write(base_keys)
        n = h.cpu_nodes_count
        leaf = (nodes["children"]["val"][:n] < 0).all(-1)
        kf_ids = nodes["kf_id"]["val"][:n]
        ma = torch.zeros(n, dtype=torch.bool)
        mb = torch.zeros(n, dtype=torch.bool)
        for old_ids, new_ids in shadow["sides"]:
            a, b = side_masks(kf_ids, old_ids, new_ids, fuse["margin"])
            ma |= a
            mb |= b
        both = ma & mb
        ma &= ~both & leaf
        mb &= ~both & leaf
        cand = torch.where(ma | mb)[0]
        sub = lambda key: nodes[key]["val"][cand].cuda()
        pa, pb, dup_info = find_duplicates(sub("xyz"), sub("scaling"), sub("rotation"), sub("f_dc"),
                                           ma[cand].cuda(), mb[cand].cuda(), fuse["tau_d"], fuse["tau_c"])
        kill = cand[weaker(pa, pb, sub("opacity")).cpu()].sort().values
        dup_info["removed"] = int(len(kill))
        if len(kill):
            op_orig = nodes["opacity"]["val"][kill].clone()
            kill_vals = torch.full_like(op_orig, kill_logit(fuse["prune_threshold"]))
            write_rows("opacity", kill, kill_vals)
            rows[base_name + "_fused"] = run()
            write_rows("opacity", kill, op_orig)
        print(f"[PAIRED] duplicates across loops (leaves): old side {dup_info['side_a']}, new side {dup_info['side_b']}, "
              f"pairs {dup_info['pairs']}, removed {dup_info['removed']}", flush=True)
    # Per-frame values of every pass (to locate where the correction helps or hurts)
    if out_dir:
        with open(os.path.join(out_dir, "paired_frames.json"), "w") as f:
            json.dump(rows, f, indent=1)
    # Report figures: for the frames that change most, save one image per frame with the columns
    # ground truth | each pass (stale, corrected geometry, + SH, + fusion)
    save_k = int(getattr(sm.args, "lc_paired_save_k", 4))
    fused_name = passes[-1][0] + "_fused"
    if out_dir and save_k > 0:
        from utils import batch_write_imgs
        order = lambda a, b: sorted(range(len(kfs)), key=lambda i: rows[a][i]["psnr"] - rows[b][i]["psnr"])
        pick = []
        if "geometry" in rows:
            pick += order(passes[0][0], "geometry")[:save_k]
        if fused_name in rows:
            pick += [i for i in order(passes[-1][0], fused_name) if i not in pick][:save_k]
        if pick:
            states = [(name, keys, False) for name, keys in passes]
            if fused_name in rows:
                states.append((fused_name, passes[-1][1], True))
            imgs = {}
            for name, keys, fused_state in states:
                write(keys)
                if fused_state:
                    write_rows("opacity", kill, kill_vals)
                imgs[name] = []
                for i in pick:
                    h.update_cut_for_test(kfs[i].get_centre(), sm.render_tau)
                    imgs[name].append(sm.render_from_id(kfs[i].index)["render"].clamp(0, 1).cpu())
                if fused_state:
                    write_rows("opacity", kill, op_orig)
            d = os.path.join(out_dir, "paired_images")
            os.makedirs(d, exist_ok=True)
            out_imgs, out_paths, index = [], [], []
            for j, i in enumerate(pick):
                kf = kfs[i]
                out_imgs.append(torch.cat([kf.image.cpu().clamp(0, 1)] + [imgs[n][j] for n, _, _ in states], dim=2))
                out_paths.append(os.path.join(d, os.path.splitext(kf.info["name"])[0] + "_compare.png"))
                index.append({"image": os.path.basename(out_paths[-1]), "frame": kf.info["name"],
                              "columns": ["ground truth"] + [n for n, _, _ in states],
                              "psnr": {n: rows[n][i]["psnr"] for n, _, _ in states}})
            batch_write_imgs(out_imgs, out_paths)
            with open(os.path.join(d, "index.json"), "w") as f:
                json.dump(index, f, indent=1)
            print(f"[PAIRED] saved {len(out_imgs)} comparison images to {d}", flush=True)
    write([])                                   # leave the saved model exactly as i3dgs made it

    mean = lambda xs: sum(xs) / len(xs)

    def compare(a_name, b_name, sel):
        a = [rows[a_name][i] for i in sel]
        b = [rows[b_name][i] for i in sel]
        if not sel:
            return {"frames": 0}
        dp = [y["psnr"] - x["psnr"] for x, y in zip(a, b)]
        wins = sum(d > 0 for d in dp)
        return {"frames": len(sel),
                "psnr_a": mean([x["psnr"] for x in a]), "psnr_b": mean([y["psnr"] for y in b]),
                "d_psnr": mean(dp), "d_psnr_max": max(dp), "d_psnr_min": min(dp),
                "d_ssim": mean([y["ssim"] - x["ssim"] for x, y in zip(a, b)]),
                "d_lpips": mean([x["lpips"] - y["lpips"] for x, y in zip(a, b)]),   # positive = b better
                "frames_psnr_better": wins, "frames_psnr_worse": sum(d < 0 for d in dp),
                "p_sign": _sign_test_p(wins, sum(d != 0 for d in dp))}

    first = passes[0][0]
    all_idx = list(range(len(kfs)))
    hit_idx = [i for i, r in enumerate(rows[first]) if r["stale_in_cut"] > 0]
    res = {"stale_nodes": int(len(ids)), "test_frames": len(kfs),
           "frames_rendering_stale_nodes": len(hit_idx),
           "stale_nodes_in_cut_mean": mean([r["stale_in_cut"] for r in rows[first]]),
           "stale_psnr": mean([r["psnr"] for r in rows[first]]), "first_pass": first}
    if ref_metrics and "PSNR" in ref_metrics:
        res["i3dgs_reported_psnr"] = float(ref_metrics["PSNR"])
    lines = []
    for name, _ in passes[1:]:
        res[name] = {"all_frames": compare(first, name, all_idx),
                     "frames_rendering_stale_nodes": compare(first, name, hit_idx)}
        lines.append(name)
    if "geometry_sh" in rows:
        res["sh_on_top_of_geometry"] = {"all_frames": compare("geometry", "geometry_sh", all_idx),
                                        "frames_rendering_stale_nodes": compare("geometry", "geometry_sh", hit_idx)}
        lines.append("sh_on_top_of_geometry")
    if dup_info is not None:
        fused = passes[-1][0] + "_fused"
        res["duplicates"] = dup_info
        if fused in rows:
            res["fusion"] = {"all_frames": compare(passes[-1][0], fused, all_idx)}
            lines.append("fusion")
            if first != passes[-1][0]:
                res["fusion_vs_first"] = {"all_frames": compare(first, fused, all_idx)}
                lines.append("fusion_vs_first")

    if len(ids):
        print(f"[PAIRED] {len(ids)} stale CPU nodes; rendered in {len(hit_idx)}/{len(kfs)} test frames "
              f"(mean {res['stale_nodes_in_cut_mean']:.0f} per frame); stale-pass PSNR {res['stale_psnr']:.3f}"
              + (f" (i3dgs reported {res['i3dgs_reported_psnr']:.3f})" if "i3dgs_reported_psnr" in res else ""),
              flush=True)
    for name in lines:
        a = res[name]["all_frames"]
        line = (f"[PAIRED] {name}: all frames {a['d_psnr']:+.4f} dB (better {a['frames_psnr_better']} / "
                f"worse {a['frames_psnr_worse']}, sign p {a['p_sign']:.3g}), SSIM {a['d_ssim']:+.5f}, "
                f"LPIPS {a['d_lpips']:+.5f}")
        b = res[name].get("frames_rendering_stale_nodes", {"frames": 0})
        if b["frames"]:
            line += f"; frames with stale nodes {b['d_psnr']:+.4f} dB (best {b['d_psnr_max']:+.3f}, worst {b['d_psnr_min']:+.3f})"
        print(line, flush=True)
    res["frames"] = {name: r for name, r in rows.items()}
    if out_dir:
        with open(os.path.join(out_dir, "lc_paired.json"), "w") as f:
            json.dump(res, f, indent=1)
    return res
