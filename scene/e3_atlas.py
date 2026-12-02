#
# E3 (course project): parallel maps for disconnected parts of a capture.
#
# Main process (this class): every newly shelved frame is
#   1. routed to an existing satellite map if it verifies against one of its recent frames, or
#   2. linked to other free shelved frames (VPR shortlist + verified feature matches); a connected
#      group of >= min_group frames starts a satellite map.
# A satellite is a separate i3dgs process (pre-warmed, on its own GPU) that reads frame names from a
# queue file. At the end of the capture the main process tells satellites to finish, then estimates
# each satellite's Sim(3) to the main map (RANSAC + Umeyama on 3D-3D correspondences from feature
# matches between satellite and main keyframes) and writes a merged trajectory and model.
#

import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

from scene.e3_tools import (apply_sim3_w2c, centre, gt_centres, sim3_error, ate, merge_hierarchies,
                            load_export, estimate_sim3, diag_line, overlap_consistency)

# flags of the main run that must not be passed to a satellite (with their number of values)
_MAIN_ONLY = {"-m": 1, "--model_path": 1, "--e3_satellites": 1, "--e3_sat_gpu": 1, "--e3_queue": 1,
              "--segment_order": 1, "--segment_k": 1, "--shuffle": 0, "--no-shuffle": 0, "--shuffle_seed": 1,
              "--start_at": 1, "--viewer_mode": 1}


def satellite_argv(argv):
    out, i = [], 0
    while i < len(argv):
        a = argv[i]
        key = a.split("=", 1)[0]
        if key in _MAIN_ONLY:
            i += 1 + (0 if "=" in a else _MAIN_ONLY[key])
            continue
        out.append(a)
        i += 1
    return out


class Atlas:
    KEEP_KPTS = 30            # recent member frames kept per satellite for routing checks

    def __init__(self, task):
        self.task = task
        a = task.args
        self.args = a
        self.root = task.model_path
        self.min_group = a.e3_min_group or a.num_keyframes_miniba_bootstrap
        self.k = a.e3_link_k
        self.min_matches = a.e3_min_matches
        self.nodes = {}
        self.parent = {}
        self.sats = []
        self.standby = []
        self.n_launched = 0
        self.stats = {"shelved_seen": 0, "routed": 0, "pairs_verified": 0, "pairs_linked": 0,
                      "main_thread_s": 0.0, "satellites": [], "cold_starts": 0,
                      "groups_over_cap": 0}
        os.makedirs(self.root, exist_ok=True)
        for _ in range(a.e3_satellites):
            self.standby.append(self._launch())

    # ---- processes ---------------------------------------------------------------------
    def _launch(self):
        k = self.n_launched
        self.n_launched += 1
        d = os.path.join(self.root, f"sat{k}")
        os.makedirs(d, exist_ok=True)
        queue = os.path.join(d, "queue.txt")
        open(queue, "w").close()
        cmd = ([sys.executable, os.path.abspath(sys.argv[0])] + satellite_argv(sys.argv[1:])
               + ["-m", d, "--e3_queue", queue])
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.args.e3_sat_gpu))
        log = open(os.path.join(d, "train.log"), "w")
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=os.getcwd())
        print(f"\n[E3] satellite sat{k} launched on GPU {self.args.e3_sat_gpu} (pid {proc.pid}, standby)", flush=True)
        return {"id": k, "dir": d, "queue": queue, "proc": proc, "log": log, "launched_t": time.time(),
                "members": [], "vpr": [], "kpts": [], "assigned_t": None}

    def _write(self, sat, lines):
        with open(sat["queue"], "a") as f:
            for l in lines:
                f.write(l + "\n")
            f.flush()
            os.fsync(f.fileno())

    # ---- grouping ----------------------------------------------------------------------
    def _main_has(self, n):
        e = self.task._e3_state()
        return n in e["reg"] or e["status"].get(n) == "redundant"

    def _find(self, n):
        while self.parent[n] != n:
            self.parent[n] = self.parent[self.parent[n]]
            n = self.parent[n]
        return n

    def _verified(self, a, b):
        self.stats["pairs_verified"] += 1
        try:
            m = self.task.matcher(a, b, 0, remove_outliers=True)
        except Exception:
            return False
        return len(m.idx) >= self.min_matches

    @staticmethod
    def _sims(vpr, bank):
        """max cosine similarity of the query slots against each stored entry (each (Nq, D))."""
        B = torch.stack(bank)                                   # (m, Nq_b, D)
        return (B.reshape(-1, B.shape[-1]) @ vpr.T).reshape(len(bank), -1).max(1).values

    @torch.no_grad()
    def on_shelved(self, shelf_dict):
        info = shelf_dict["info"]
        name = info["name"]
        if name in self.nodes:
            return                                              # re-shelved after a failed retry
        t0 = time.perf_counter()
        vpr = shelf_dict["vpr_feature"].reshape(-1, shelf_dict["vpr_feature"].shape[-1]).float()
        kp = shelf_dict["kpts"]
        self.nodes[name] = {"vpr": vpr, "kpts": kp, "t": time.time(), "sat": None}
        self.parent[name] = name
        self.stats["shelved_seen"] += 1

        # 1) route to an existing satellite
        for sat in self.sats:
            if not sat["kpts"]:
                continue
            sims = self._sims(vpr, sat["vpr"][-len(sat["kpts"]):])
            for j in sims.topk(min(3, len(sims))).indices.tolist():
                if self._verified(kp, sat["kpts"][j]):
                    self._assign(sat, [name])
                    self.stats["routed"] += 1
                    self.stats["main_thread_s"] += time.perf_counter() - t0
                    return

        # 2) link with free shelved frames; start a satellite when a group is large enough
        free = [n for n in self.nodes if n != name and self.nodes[n]["sat"] is None and not self._main_has(n)]
        if free:
            sims = self._sims(vpr, [self.nodes[n]["vpr"] for n in free])
            for j in sims.topk(min(self.k, len(free))).indices.tolist():
                other = free[j]
                if self._find(other) == self._find(name):
                    continue
                if self._verified(kp, self.nodes[other]["kpts"]):
                    self.parent[self._find(other)] = self._find(name)
                    self.stats["pairs_linked"] += 1
        root = self._find(name)
        group = [n for n in self.nodes if self.nodes[n]["sat"] is None and not self._main_has(n)
                 and self._find(n) == root]
        if len(group) >= self.min_group:
            if len(self.sats) >= self.args.e3_max_satellites:   # cap reached: the group stays on the shelf (i3dgs)
                self.stats["groups_over_cap"] += 1
            else:
                group.sort(key=lambda n: self.nodes[n]["t"])
                self._start(group)
        self.stats["main_thread_s"] += time.perf_counter() - t0

    def _start(self, group):
        cold = not self.standby
        sat = self.standby.pop(0) if self.standby else self._launch()
        if cold:
            self.stats["cold_starts"] += 1
        sat["assigned_t"] = time.time()
        sat["cold"] = cold
        self.sats.append(sat)
        self._assign(sat, group)
        print(f"\n[E3] group of {len(group)} connected shelved frames -> satellite sat{sat['id']} "
              f"({'cold start' if cold else 'pre-warmed'})", flush=True)
        if self.args.e3_keep_standby and len(self.sats) + len(self.standby) < self.args.e3_max_satellites:
            self.standby.append(self._launch())                 # keep one ready for the next group

    def _assign(self, sat, names):
        self._write(sat, names)
        for n in names:
            node = self.nodes[n]
            node["sat"] = sat["id"]
            sat["members"].append(n)
            sat["vpr"].append(node["vpr"])
            sat["kpts"].append(node["kpts"])
        sat["kpts"] = sat["kpts"][-self.KEEP_KPTS:]

    # ---- end of capture: finish satellites and merge ---------------------------------------
    def finish(self):
        for sat in self.sats:
            self._write(sat, ["#END"])
        for sb in self.standby:
            self._write(sb, ["#ABORT"])
        t0 = time.time()
        for s in self.sats + self.standby:
            s["proc"].wait()
            s["log"].close()
        wait_s = time.time() - t0
        sm = self.task.scene_model
        main_names = [kf.info["name"] for kf in sm.keyframes]
        main_c = {kf.info["name"]: centre(kf.get_Rt().detach().cpu().numpy()) for kf in sm.keyframes}
        gt = gt_centres(self.args.source_path)
        report = {"stats": self.stats, "satellite_wait_after_capture_s": wait_s, "satellites": [],
                  "gt_images": len(gt), "main_keyframes": len(main_names),
                  "main_keyframes_with_gt": sum(n in gt for n in main_names)}
        print(f"[E3-MERGE] main map {len(main_names)} keyframes, {report['main_keyframes_with_gt']} with GT "
              f"({len(gt)} images with GT)", flush=True)
        main_export = os.path.join(self.root, "e3_export.npz")
        self.task._e3_export(main_export)                       # also lets scripts/e3_merge.py redo the merge offline
        main_E = load_export(main_export) if os.path.exists(main_export) else None
        traj = [{"name": n, "map": "main", "Rt": sm.keyframes[i].get_Rt().detach().cpu().numpy().tolist()}
                for i, n in enumerate(main_names)]
        merged_c = dict(main_c)
        cur_ply = os.path.join(self.root, "hierarchy.ply")
        for sat in self.sats:
            r = {"id": sat["id"], "members_sent": len(sat["members"]), "cold": sat.get("cold", False),
                 "start_delay_s": sat["assigned_t"] - sat["launched_t"]}
            try:
                cur_ply = self._merge_one(sat, r, main_E, main_c, merged_c, traj, gt, cur_ply)
            except Exception as e:                              # one satellite never takes the run down
                import traceback
                traceback.print_exc()
                r.update({"accepted": False, "reason": f"error: {type(e).__name__}: {e}"})
                print(f"[E3-MERGE] sat{sat['id']}: not merged ({r['reason']})", flush=True)
            report["satellites"].append(r)
        self._write_report(report, main_c, merged_c, traj, gt)
        return report

    def _merge_one(self, sat, r, main_E, main_c, merged_c, traj, gt, cur_ply):
        if True:
            t1 = time.time()
            res, sat_c, sat_Rt = self._estimate(sat, main_E)
            r["merge_estimate_s"] = time.time() - t1
            if res is not None:
                r.update({k: v for k, v in res.items() if k != "inlier_mask"})
                if "diag" in res:
                    print(f"[E3-MERGE] sat{sat['id']} correspondences: {diag_line(res['diag'])}", flush=True)
            if res is not None and res["accepted"]:
                r["overlap"] = overlap_consistency(res, main_c, sat_c)
                o = r["overlap"]
                if o and o["frames"] >= 3 and o["median_pct_of_extent"] > self.args.e3_max_overlap_pct:
                    res["accepted"] = r["accepted"] = False             # the maps disagree where both have poses
                    r["reason"] = (f"maps disagree on {o['frames']} shared keyframes (median "
                                   f"{o['median_pct_of_extent']:.2f}% > {self.args.e3_max_overlap_pct}% of extent)")
            if res is None or not res["accepted"]:
                print(f"[E3-MERGE] sat{sat['id']}: not merged ({r.get('reason', 'too few consistent correspondences')}; "
                      f"{r.get('inliers', 0)} inliers of {r.get('pairs', 0)})", flush=True)
                return cur_ply
            if gt:
                r["vs_gt"] = sim3_error(res, main_c, sat_c, gt)
            for n, Rt in sat_Rt.items():
                if n not in main_c:                             # frames registered only by the satellite
                    P = apply_sim3_w2c(res, Rt)
                    traj.append({"name": n, "map": f"sat{sat['id']}", "Rt": P.tolist()})
                    merged_c[n] = centre(P)
            sat_ply = os.path.join(sat["dir"], "hierarchy.ply")
            if os.path.exists(sat_ply) and os.path.exists(cur_ply):
                out = os.path.join(self.root, "merged_hierarchy.ply")
                r["merge_nodes"] = merge_hierarchies(cur_ply, sat_ply, res, out)
                cur_ply = out
            v = r.get("vs_gt")
            print(f"[E3-MERGE] sat{sat['id']}: merged, s={res['s']:.4f}, {res['inliers']}/{res['pairs']} inliers "
                  f"over {res['inlier_keyframes_moved']} satellite / {res['inlier_keyframes_ref']} main keyframes"
                  + (f"; vs GT: rotation {v['rotation_deg']:.3f} deg, scale {v['scale_error_pct']:.2f}%, "
                     f"position {v['position_error_mean_pct_of_extent']:.2f}% of map extent "
                     f"(GT frames: main {v['gt_frames_ref']}, satellite {v['gt_frames_moved']})" if v else ""), flush=True)
            o = r["overlap"]
            if o:
                print(f"[E3-MERGE] sat{sat['id']}: {o['frames']} keyframes in both maps, centre distance after merge "
                      f"median {o['median_pct_of_extent']:.2f}% / p90 {o['p90_pct_of_extent']:.2f}% of map extent",
                      flush=True)
        return cur_ply

    def _write_report(self, report, main_c, merged_c, traj, gt):
        if gt:
            report["ate_main"], report["ate_main_frames"] = ate(main_c, gt)
            report["ate_merged"], report["ate_merged_frames"] = ate(merged_c, gt)
            print(f"[E3-MERGE] ATE main map {report['ate_main']:.4f} ({report['ate_main_frames']} kf), "
                  f"merged {report['ate_merged']:.4f} ({report['ate_merged_frames']} kf)", flush=True)
        report["combined"] = self._combined_registration()
        with open(os.path.join(self.root, "merged_trajectory.json"), "w") as f:
            json.dump(traj, f)
        with open(os.path.join(self.root, "e3_atlas.json"), "w") as f:
            json.dump(report, f, indent=1, default=float)
        for seg, s in report["combined"].items():
            fb = "never" if s["first_feedback_s"] is None else f"{s['first_feedback_s']:.1f} s (by {s['first_feedback_by']})"
            print(f"[E3] with satellites, segment {seg}: registered {100 * s['registered_fraction']:.1f}% "
                  f"(main {100 * s['registered_main_fraction']:.1f}%), first feedback {fb}", flush=True)

    def abort(self, err):
        """After an error in finish(): stop every satellite, still record registration and latency."""
        for s in self.sats + self.standby:
            try:
                s["proc"].kill()
                s["log"].close()
            except Exception:
                pass
        report = {"error": err, "stats": self.stats, "satellites": [{"id": s["id"], "accepted": False,
                                                                     "reason": "finish failed"} for s in self.sats]}
        try:
            report["combined"] = self._combined_registration()
        except Exception:
            pass
        with open(os.path.join(self.root, "e3_atlas.json"), "w") as f:
            json.dump(report, f, indent=1, default=float)

    def _estimate(self, sat, main_E):
        path = os.path.join(sat["dir"], "e3_export.npz")
        if not os.path.exists(path):
            return {"accepted": False, "reason": "satellite produced no map", "pairs": 0}, {}, {}
        E = load_export(path)
        sat_Rt = {n: E["Rt"][j] for j, n in enumerate(E["names"])}
        sat_c = {n: centre(E["Rt"][j]) for j, n in enumerate(E["names"])}
        if main_E is None:
            return {"accepted": False, "reason": "main map export missing", "pairs": 0}, sat_c, sat_Rt
        a = self.args
        res = estimate_sim3(main_E, E, k=a.e3_merge_k, min_cossim=getattr(a, "match_min_cossim", 0.82),
                            iters=a.e3_ransac_iters, tau_rel=a.e3_ransac_tau, min_inliers=a.e3_min_inliers)
        return res, sat_c, sat_Rt

    def _combined_registration(self):
        """Per segment of the main run: registered in the main map or in any satellite, and the earliest
        feedback (first keyframe of that segment in any map) after the segment's first frame arrived."""
        try:
            main = json.load(open(os.path.join(self.root, "registration.json")))
        except Exception:
            return {}
        reg = {}                                                # name -> (t_abs, map)
        ok = set()
        for r in main["frames"]:
            if r["status"] in ("keyframe", "redundant"):
                ok.add(r["name"])
            if r["status"] in ("keyframe", "forced") and r.get("reg_t_abs") is not None:
                reg[r["name"]] = (r["reg_t_abs"], "main")
        main_ok = set(ok)
        for sat in self.sats:
            try:
                srows = json.load(open(os.path.join(sat["dir"], "registration.json")))["frames"]
            except Exception:
                continue
            for r in srows:
                if r["status"] in ("keyframe", "redundant"):
                    ok.add(r["name"])
                if r["status"] == "keyframe" and r.get("reg_t_abs") is not None:
                    if r["name"] not in reg or r["reg_t_abs"] < reg[r["name"]][0]:
                        reg[r["name"]] = (r["reg_t_abs"], f"sat{sat['id']}")
        out = {}
        for seg in sorted({r["segment"] for r in main["frames"]}):
            rows = [r for r in main["frames"] if r["segment"] == seg]
            first = min(rows, key=lambda r: r["frame"])
            hits = [reg[r["name"]] for r in rows if r["name"] in reg]
            fb = min(hits) if hits else None
            out[chr(65 + seg)] = {
                "frames": len(rows),
                "registered_fraction": sum(r["name"] in ok for r in rows) / len(rows),
                "registered_main_fraction": sum(r["name"] in main_ok for r in rows) / len(rows),
                "first_feedback_s": (fb[0] - first["t_abs"]) if fb else None,
                "first_feedback_by": fb[1] if fb else None,
            }
        return out
