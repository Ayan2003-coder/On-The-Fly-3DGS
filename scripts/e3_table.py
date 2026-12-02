"""E3: per scene / order / variant / segment summary.
Layout: <root>/<scene>/<order>/<variant>_run<k>/  (registration.json, run_summary.json, metadata.json,
e3_atlas.json and sat*/ for atlas runs)."""
import argparse, glob, json, os, re, sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="results/E3_baseline")
ap.add_argument("--data", default="data", help="dataset root, for ground-truth trajectory error")
a = ap.parse_args()


def load(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def frame_psnr(run_dir):
    s = load(os.path.join(run_dir, "run_summary.json")) or {}
    return {r["name"]: float(r["PSNR"]) for r in s.get("frames", [])}


def ate_of(run_dir, scene):
    try:
        from scene.e3_tools import gt_centres, ate, centre
        meta = load(os.path.join(run_dir, "metadata.json"))
        gt = gt_centres(os.path.join(a.data, scene))
        if not meta or not gt:
            return None
        c = {k["info"]["name"]: centre(k["Rt"]) for k in meta["keyframes"] if "name" in k["info"]}
        return ate(c, gt)[0]
    except Exception:
        return None


by_scene = defaultdict(list)
for p in sorted(glob.glob(os.path.join(a.root, "**", "registration.json"), recursive=True)):
    run = os.path.dirname(p)
    if re.fullmatch(r"sat\d+", os.path.basename(run)):
        continue                                     # satellites are reported through their main run
    order = os.path.basename(os.path.dirname(run))
    scene = os.path.relpath(os.path.dirname(os.path.dirname(run)), a.root)
    variant = re.sub(r"_run\d+$", "", os.path.basename(run))
    reg = load(p)
    atlas = load(os.path.join(run, "e3_atlas.json"))
    psnr = frame_psnr(run)
    status = {r["name"]: r["status"] for r in reg["frames"]}
    if atlas:                                        # test views registered only by a satellite
        for sd in sorted(glob.glob(os.path.join(run, "sat*"))):
            for n, v in frame_psnr(sd).items():
                if n not in psnr or status.get(n) == "forced":
                    psnr[n] = v
    by_scene[scene].append((order, variant, run, reg, atlas, psnr))

ORD = {"seq": 0, "jump": 1, "nobridge": 2}         # permK_S and shuffleS sort after these
for scene, runs in by_scene.items():
    print(f"\n### {scene}\n")
    print("| order | variant | segment | frames | registered | first feedback | forced | test PSNR (n) |")
    print("|---|---|---|---|---|---|---|---|")
    summary = []
    for order, variant, run, reg, atlas, psnr in sorted(runs, key=lambda x: (ORD.get(x[0], 9), x[1])):
        comb = (atlas or {}).get("combined", {})
        for k, s in sorted(reg["segments"].items(), key=lambda kv: kv[1]["first_frame_arrival_order"]):
            c = comb.get(k)
            regf = c["registered_fraction"] if c else s["registered_fraction"]
            if c:
                fb = "never" if c["first_feedback_s"] is None else f"{c['first_feedback_s']:.1f} s ({c['first_feedback_by']})"
            else:
                fb = "never" if s["first_feedback_s"] is None else f"{s['first_feedback_s']:.1f} s (main)"
            names = [r["name"] for r in reg["frames"] if r["segment"] == ord(k) - 65 and r["is_test"]]
            vals = [psnr[n] for n in names if n in psnr]
            tp = f"{sum(vals) / len(vals):.2f} ({len(vals)}/{len(names)})" if vals else f"- (0/{len(names)})"
            print(f"| {order} | {variant} | {k} | {s['frames']} | {100 * regf:.1f}% | {fb} | {s['forced']} | {tp} |")
        log = os.path.join(run, "train.log")
        m = re.findall(r"PSNR: ([0-9.]+)", open(log, errors="ignore").read()) if os.path.exists(log) else []
        row = {"order": order, "variant": variant, "PSNR": m[-1] if m else "-", "ATE": ate_of(run, scene)}
        if atlas:
            row["ATE_merged"] = atlas.get("ate_merged")
            sats = atlas.get("satellites", [])
            row["satellites"] = len(sats)
            row["merged"] = sum(bool(s.get("accepted")) for s in sats)
            v = [s["vs_gt"] for s in sats if s.get("vs_gt")]
            if v:
                row["sim3 rot deg"] = v[0]["rotation_deg"]
                row["sim3 scale %"] = v[0]["scale_error_pct"]
                row["sim3 pos % extent"] = v[0]["position_error_mean_pct_of_extent"]
            row["grouping ms/shelved"] = 1000 * atlas["stats"]["main_thread_s"] / max(atlas["stats"]["shelved_seen"], 1)
        summary.append(row)
    keys = list(dict.fromkeys(k for r in summary for k in r))
    print("\n| " + " | ".join(keys) + " |\n|" + "---|" * len(keys))
    for r in summary:
        print("| " + " | ".join(("-" if r.get(k) is None else f"{r[k]:.4g}" if isinstance(r.get(k), float) else str(r.get(k, "-")))
                                for k in keys) + " |")
