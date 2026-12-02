"""E2: summarise lc_stats.json (and run time / PSNR from run_summary.json when present).
Layout: <root>/<scene>/<variant>_run<k>/lc_stats.json"""
import argparse, glob, json, os, re, statistics as st
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/E2")
a = ap.parse_args()
rows = defaultdict(lambda: defaultdict(list))
for p in sorted(glob.glob(os.path.join(a.root, "**", "lc_stats.json"), recursive=True)):
    run_dir = os.path.dirname(p)
    scene = os.path.relpath(os.path.dirname(run_dir), a.root)
    var = re.sub(r"_run\d+$", "", os.path.basename(run_dir))
    s = json.load(open(p))
    lat = s.get("drain_latency_s") or [0.0]
    r = {"loops": len(s["loops"]),
         "affected CPU nodes": sum(l["affected_cpu_nodes"] for l in s["loops"]),
         "corrected": s.get("corrected_total", 0),
         "on reload": s["corrected_on_reload"],
         "stale reloaded": s["stale_reloaded_uncorrected"],
         "worker s": s["worker_time_s"],
         "main-thread s": s["main_thread_time_s"],
         "max drain s": max(lat),
         "shift median": s.get("displacement_median", 0.0)}
    rots = [l["rot_deg_median"] for l in s["loops"] if "rot_deg_median" in l]
    if rots:
        r["loop rot deg"] = st.median(rots)
    if any("dup_pairs_active" in l for l in s["loops"]):
        r["dup pairs at loop"] = sum(l.get("dup_pairs_active", 0) for l in s["loops"])
        r["fused at loop"] = sum(l.get("fused_active", 0) for l in s["loops"])
    pj = os.path.join(run_dir, "lc_paired.json")
    if os.path.exists(pj):
        q = json.load(open(pj))
        g = q.get("geometry")
        r["stale nodes at end"] = q["stale_nodes"]
        if g:
            r["test frames w/ stale"] = q["frames_rendering_stale_nodes"]
            r["paired dPSNR"] = g.get("all_frames", {}).get("d_psnr", float("nan"))
            r["paired dPSNR (stale frames)"] = g.get("frames_rendering_stale_nodes", {}).get("d_psnr", float("nan"))
            r["paired dLPIPS"] = g.get("all_frames", {}).get("d_lpips", float("nan"))
        if "sh_on_top_of_geometry" in q:
            r["SH extra dPSNR"] = q["sh_on_top_of_geometry"]["all_frames"].get("d_psnr", float("nan"))
        if "duplicates" in q:
            r["dup pairs at end"] = q["duplicates"].get("pairs", 0)
            fu = q.get("fusion", {}).get("all_frames", {})
            r["fusion dPSNR"] = fu.get("d_psnr", 0.0)
            r["fusion dLPIPS"] = fu.get("d_lpips", 0.0)
    elif "paired_stale_nodes" in s:
        r["stale nodes at end"] = s["paired_stale_nodes"]
    log = os.path.join(run_dir, "train.log")
    if os.path.exists(log):
        txt = open(log, errors="ignore").read()
        m = re.findall(r"R°: ([0-9.eE+-]+), t: ([0-9.eE+-]+)", txt)
        if m:
            r["pose R deg"], r["pose t"] = float(m[-1][0]), float(m[-1][1])
        m = re.findall(r"linear vs geodesic: centre diff median ([0-9.eE+-]+) max ([0-9.eE+-]+)", txt)
        if m:
            r["lin-vs-geo kf diff max"] = max(float(x[1]) for x in m)
        m = re.findall(r"umeyama on \d+ landmarks: scale ([0-9.]+) \(per-keyframe median ([0-9.]+)\)", txt)
        if m:
            r["umeyama - perkf scale"] = float(m[-1][0]) - float(m[-1][1])
    summ = os.path.join(run_dir, "run_summary.json")
    if os.path.exists(summ):
        j = json.load(open(summ))
        r["time s"] = j.get("time", float("nan"))
        r["PSNR"] = j.get("metrics", {}).get("PSNR", float("nan"))
        r["LPIPS"] = j.get("metrics", {}).get("LPIPS", float("nan"))
    for k, v in r.items():
        rows[scene][var].append((k, v))

def fmt(xs):
    xs = [x for x in xs if x == x]
    if not xs:
        return "-"
    m = st.mean(xs)
    if abs(m) >= 1000:
        return f"{m:,.0f}" + (f" ± {st.stdev(xs):,.0f}" if len(xs) > 1 else "")
    if len(xs) > 1:
        return f"{m:.4g} ± {st.stdev(xs):.2g}"
    return f"{m:.4g}"

for scene, vs in rows.items():
    keys = list(dict.fromkeys(k for v in vs.values() for k, _ in v))
    print(f"\n### {scene}\n")
    print("| variant | runs | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for var in sorted(vs):
        n = sum(1 for k, _ in vs[var] if k == "loops")
        print(f"| {var} | {n} | " + " | ".join(fmt([v for k2, v in vs[var] if k2 == k]) for k in keys) + " |")
