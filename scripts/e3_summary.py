#!/usr/bin/env python3
"""E3: per-run metrics, averaged over seeds and repeats, with paired atlas - i3dgs differences.

Orders are grouped into families: perm8_1 .. perm8_5 -> perm8, shuffle1 .. -> shuffle; seq / jump / nobridge
stay as they are. A pair is the same scene, order (incl. seed) and repeat under both variants.

    python scripts/e3_summary.py --root results/E3_baseline --data data
writes <root>/e3_runs.csv and <root>/e3_summary.md
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/E3_baseline")
ap.add_argument("--data", default="data")
ap.add_argument("--base", default="i3dgs")
a = ap.parse_args()


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def frame_psnr(run_dir):
    s = load(os.path.join(run_dir, "run_summary.json")) or {}
    return {r["name"]: float(r["PSNR"]) for r in s.get("frames", [])}


_gt_cache = {}


def ate_of(run_dir, scene):
    try:
        from scene.e3_tools import gt_centres, ate, centre
        if scene not in _gt_cache:
            _gt_cache[scene] = gt_centres(os.path.join(a.data, scene))
        gt = _gt_cache[scene]
        meta = load(os.path.join(run_dir, "metadata.json"))
        if not meta or not gt:
            return None
        c = {k["info"]["name"]: centre(k["Rt"]) for k in meta["keyframes"] if "name" in k["info"]}
        return ate(c, gt)[0]
    except Exception:
        return None


def family(order):
    return re.sub(r"_?\d+$", "", order) if re.match(r"(perm\d+_\d+|shuffle\d+)$", order) else order


def run_metrics(run, scene, order, variant, k):
    reg = load(os.path.join(run, "registration.json"))
    if not reg:
        return None
    atlas = load(os.path.join(run, "e3_atlas.json")) or {}
    frames = reg["frames"]
    n = len(frames)
    ok_main = {r["name"] for r in frames if r["status"] in ("keyframe", "redundant")}
    ok_any, ok_global = set(ok_main), set(ok_main)
    merged_ids = {s["id"] for s in atlas.get("satellites", []) if s.get("accepted")}
    psnr = frame_psnr(run)
    status = {r["name"]: r["status"] for r in frames}
    for sd in sorted(glob.glob(os.path.join(run, "sat*"))):
        sid = int(re.sub(r"\D", "", os.path.basename(sd)) or -1)
        srows = (load(os.path.join(sd, "registration.json")) or {}).get("frames", [])
        names = {r["name"] for r in srows if r["status"] in ("keyframe", "redundant")}
        ok_any |= names
        if sid in merged_ids:
            ok_global |= names
        for nm, v in frame_psnr(sd).items():          # test views posed only by a satellite
            if nm not in psnr or status.get(nm) == "forced":
                psnr[nm] = v
    # feedback latency per segment; a segment that never gets feedback counts until the end of the capture
    comb = atlas.get("combined", {})
    t_end = max(r["t"] for r in frames)
    lat, never = [], 0
    for key, s in reg["segments"].items():
        c = comb.get(key)
        fb = c["first_feedback_s"] if c else s["first_feedback_s"]
        if fb is None:
            never += 1
            first = min((r for r in frames if r["segment"] == ord(key) - 65), key=lambda r: r["frame"])
            fb = t_end - first["t"]
        lat.append(fb)
    tests = [r["name"] for r in frames if r["is_test"]]
    tv = [psnr[t] for t in tests if t in psnr]
    log = os.path.join(run, "train.log")
    m = re.findall(r"PSNR: ([0-9.]+)", open(log, errors="ignore").read()) if os.path.exists(log) else []
    sats = atlas.get("satellites", [])
    ov = [s["overlap"]["median_pct_of_extent"] for s in sats if s.get("accepted") and s.get("overlap")]
    return {
        "scene": scene, "family": family(order), "order": order, "variant": variant, "repeat": k,
        "registered_any_pct": 100 * len(ok_any & set(status)) / n,
        "registered_global_pct": 100 * len(ok_global & set(status)) / n,
        "latency_mean_s": st.mean(lat), "latency_max_s": max(lat), "segments_never": never,
        "forced": sum(r["status"] == "forced" for r in frames),
        "psnr_model": float(m[-1]) if m else None,
        "psnr_test_views": st.mean(tv) if tv else None, "test_views_rendered_pct": 100 * len(tv) / max(len(tests), 1),
        "ate_main": ate_of(run, scene), "ate_merged": atlas.get("ate_merged"),
        "satellites": len(sats) if atlas else None, "merged": len(merged_ids) if atlas else None,
        "overlap_median_pct": st.mean(ov) if ov else None,
        "grouping_ms": (1000 * atlas["stats"]["main_thread_s"] / max(atlas["stats"]["shelved_seen"], 1)) if atlas else None,
    }


rows = []
for p in sorted(glob.glob(os.path.join(a.root, "**", "registration.json"), recursive=True)):
    run = os.path.dirname(p)
    if re.fullmatch(r"sat\d+", os.path.basename(run)):
        continue
    mm = re.fullmatch(r"(.+)_run(\d+)", os.path.basename(run))
    if not mm:
        continue
    order = os.path.basename(os.path.dirname(run))
    scene = os.path.relpath(os.path.dirname(os.path.dirname(run)), a.root)
    r = run_metrics(run, scene, order, mm.group(1), int(mm.group(2)))
    if r:
        rows.append(r)
if not rows:
    sys.exit("no runs found under " + a.root)

with open(os.path.join(a.root, "e3_runs.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

METRICS = ["registered_global_pct", "registered_any_pct", "latency_mean_s", "latency_max_s", "segments_never",
           "forced", "psnr_model", "psnr_test_views", "test_views_rendered_pct", "ate_main", "ate_merged",
           "satellites", "merged", "overlap_median_pct", "grouping_ms"]
PAIRED = [("registered_global_pct", +1), ("latency_mean_s", -1), ("latency_max_s", -1),
          ("psnr_test_views", +1), ("psnr_model", +1), ("ate_main", -1)]


def ms(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return "-"
    return f"{st.mean(v):.3g}" + (f" ± {st.stdev(v):.2g}" if len(v) > 1 else "") + f" (n={len(v)})"


out = ["# E3: isolated (i3dgs vs i3dgs + satellite maps)\n",
       "mean ± std over seeds and repeats. registered_global: in the main map or in a satellite that was merged; "
       "registered_any: also counts satellites that stayed separate. latency: time from a segment's first frame "
       "to its first keyframe in any map, averaged over segments (a segment never registered counts until the end "
       "of the capture).\n"]
groups = defaultdict(list)
for r in rows:
    groups[(r["scene"], r["family"], r["variant"])].append(r)
fam_order = lambda f: {"seq": 0, "jump": 1, "nobridge": 2}.get(f, 3 if f.startswith("perm") else 4)
for scene in sorted({r["scene"] for r in rows}):
    out.append(f"\n## {scene}\n")
    fams = sorted({r["family"] for r in rows if r["scene"] == scene}, key=lambda f: (fam_order(f), f))
    variants = sorted({r["variant"] for r in rows if r["scene"] == scene}, key=lambda v: (v != a.base, v))
    out.append("| order | variant | runs | " + " | ".join(METRICS) + " |")
    out.append("|---|---|---|" + "---|" * len(METRICS))
    for fam in fams:
        for v in variants:
            g = groups.get((scene, fam, v), [])
            if g:
                out.append(f"| {fam} | {v} | {len(g)} | " + " | ".join(ms([x[m] for x in g]) for m in METRICS) + " |")
    # paired differences: same scene, order (seed) and repeat
    out.append("\nPaired difference (variant - " + a.base + ", same order/seed/repeat); 'better' = pairs where the variant is better\n")
    out.append("| order | variant | pairs | " + " | ".join(f"Δ {m} (better)" for m, _ in PAIRED) + " |")
    out.append("|---|---|---|" + "---|" * len(PAIRED))
    for fam in fams:
        base = {(x["order"], x["repeat"]): x for x in groups.get((scene, fam, a.base), [])}
        for v in variants:
            if v == a.base:
                continue
            pairs = [(x, base[(x["order"], x["repeat"])]) for x in groups.get((scene, fam, v), [])
                     if (x["order"], x["repeat"]) in base]
            if not pairs:
                continue
            cells = []
            for m, sign in PAIRED:
                d = [x[m] - b[m] for x, b in pairs if x[m] is not None and b[m] is not None]
                better = sum(sign * e > 1e-9 for e in d)
                cells.append(f"{ms(d)} ({better}/{len(d)})" if d else "-")
            out.append(f"| {fam} | {v} | {len(pairs)} | " + " | ".join(cells) + " |")
text = "\n".join(out) + "\n"
open(os.path.join(a.root, "e3_summary.md"), "w").write(text)
print(text)
print(f"Wrote {a.root}/e3_runs.csv and {a.root}/e3_summary.md")
