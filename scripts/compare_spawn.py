"""E1: compare Gaussian-spawning modes across runs.

Reads every run_summary.json under --root (layout: <root>/<scene>/<mode>_run<k>/run_summary.json),
then reports, per scene and mode:
  * mean +- std over repeats of PSNR, SSIM, LPIPS, edge PSNR, active Gaussians, time;
  * the difference to the original 'clip' mode, with Welch's t-test over runs;
  * a per-frame paired comparison (each test frame averaged over repeats, then compared
    with the same frame under 'clip'): mean difference, frames improved, sign-test p-value.
Writes <root>/e1_runs.csv, <root>/e1_summary.csv and <root>/e1_summary.md.
"""
import argparse, csv, glob, json, math, os, re, statistics as st
from collections import defaultdict

METRICS = [("PSNR", +1), ("SSIM", +1), ("LPIPS", -1), ("PSNR_edge", +1)]  # +1: higher is better


def welch_p(a, b):
    """Two-sided Welch t-test p-value (scipy if present, else normal approximation)."""
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    try:
        from scipy import stats
        return float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    except Exception:
        va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
        if va + vb == 0:
            return float("nan")
        z = abs(st.mean(a) - st.mean(b)) / math.sqrt(va + vb)
        return math.erfc(z / math.sqrt(2))


def sign_test_p(wins, losses):
    n = wins + losses
    if n == 0:
        return float("nan")
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def fmt(xs, nd=3):
    if not xs:
        return "-"
    m = st.mean(xs)
    return f"{m:.{nd}f} ± {st.stdev(xs):.{nd}f}" if len(xs) > 1 else f"{m:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/E1")
    ap.add_argument("--baseline", default="clip")
    args = ap.parse_args()

    runs = defaultdict(lambda: defaultdict(list))   # scene -> mode -> [summary]
    rows = []
    for path in sorted(glob.glob(os.path.join(args.root, "**", "run_summary.json"), recursive=True)):
        with open(path) as f:
            s = json.load(f)
        rel = os.path.relpath(os.path.dirname(path), args.root)
        scene = os.path.dirname(rel) or s["scene"]
        mode = s["spawn_mode"]
        tag = re.sub(r"_run\d+$", "", os.path.basename(rel))
        if tag != mode:               # e.g. softmax_T0.05 -> keep the variant name
            mode = tag
        runs[scene][mode].append(s)
        m = s["metrics"]
        rows.append({"scene": scene, "mode": mode, "run": os.path.basename(rel),
                     **{k: m.get(k, float("nan")) for k, _ in METRICS},
                     "gaussians": s["n_active_gaussians"], "spawned": s["spawn"]["total_sampled"],
                     "time": s["time"],
                     "input_sat_%": 100 * s["spawn"]["mean_frac_input_saturated"],
                     "both_sat_%": 100 * s["spawn"]["mean_frac_both_saturated"],
                     "prob_sat_%": 100 * s["spawn"].get("mean_frac_prob_saturated", float("nan")),
                     "g_p99": s["spawn"].get("mean_g_p99", float("nan")),
                     "g_max": s["spawn"].get("max_g", float("nan"))})
    if not rows:
        raise SystemExit(f"No run_summary.json found under {args.root}")

    with open(os.path.join(args.root, "e1_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    md, summ = [], []
    for scene in sorted(runs):
        modes = runs[scene]
        base = modes.get(args.baseline, [])
        md.append(f"\n### {scene}\n")
        md.append("| mode | runs | PSNR | SSIM | LPIPS | edge PSNR | Gaussians | spawned | time (s) | input ≥1 (%) | both ≥1 (%) | prob clipped (%) | LoG p99 |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        order = [args.baseline] + sorted(m for m in modes if m != args.baseline)
        for mode in [m for m in order if m in modes]:
            ss = modes[mode]
            col = lambda k: [x["metrics"][k] for x in ss if k in x["metrics"]]
            md.append(f"| {mode} | {len(ss)} | {fmt(col('PSNR'),2)} | {fmt(col('SSIM'))} | {fmt(col('LPIPS'))} | "
                      f"{fmt(col('PSNR_edge'),2)} | {fmt([x['n_active_gaussians'] for x in ss],0)} | "
                      f"{fmt([x['spawn']['total_sampled'] for x in ss],0)} | {fmt([x['time'] for x in ss],1)} | "
                      f"{fmt([100*x['spawn']['mean_frac_input_saturated'] for x in ss],3)} | "
                      f"{fmt([100*x['spawn']['mean_frac_both_saturated'] for x in ss],3)} | "
                      f"{fmt([100*x['spawn'].get('mean_frac_prob_saturated', float('nan')) for x in ss],3)} | "
                      f"{fmt([x['spawn'].get('mean_g_p99', float('nan')) for x in ss],3)} |")

        if not base:
            md.append(f"\n(no '{args.baseline}' runs for this scene: no differences computed)")
            continue
        md.append(f"\nDifference to `{args.baseline}` (positive = better for every metric). "
                  "Runs: Welch t-test over repeats. Frames: each test frame averaged over repeats, "
                  "then compared with the same frame under the baseline (sign test).\n")
        md.append("| mode | metric | Δ mean (runs) | p (runs) | Δ mean (frames) | frames better | p (frames) |")
        md.append("|---|---|---|---|---|---|---|")
        for mode in [m for m in order if m in modes and m != args.baseline]:
            ss = modes[mode]
            for k, sign in METRICS:
                a = [x["metrics"][k] for x in ss if k in x["metrics"]]
                b = [x["metrics"][k] for x in base if k in x["metrics"]]
                if not a or not b:
                    continue
                d_runs = sign * (st.mean(a) - st.mean(b))
                p_runs = welch_p(a, b)

                def per_frame(group):
                    acc = defaultdict(list)
                    for x in group:
                        for fr in x.get("frames", []):
                            v = fr.get(k)
                            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                                acc[fr["name"]].append(v)
                    return {n: st.mean(v) for n, v in acc.items()}
                fa, fb = per_frame(ss), per_frame(base)
                common = sorted(set(fa) & set(fb))
                diffs = [sign * (fa[n] - fb[n]) for n in common]
                wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
                d_fr = st.mean(diffs) if diffs else float("nan")
                p_fr = sign_test_p(wins, losses)
                md.append(f"| {mode} | {k} | {d_runs:+.4f} | {p_runs:.3f} | {d_fr:+.4f} | "
                          f"{wins}/{len(diffs)} | {p_fr:.3f} |")
                summ.append({"scene": scene, "mode": mode, "metric": k, "delta_runs": d_runs,
                             "p_runs": p_runs, "delta_frames": d_fr, "frames_better": wins,
                             "frames": len(diffs), "p_frames": p_fr})

    if summ:
        with open(os.path.join(args.root, "e1_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summ[0].keys()))
            w.writeheader(); w.writerows(summ)
    text = "# E1: spawning modes\n" + "\n".join(md) + "\n"
    with open(os.path.join(args.root, "e1_summary.md"), "w") as f:
        f.write(text)
    print(text)
    print(f"Wrote {args.root}/e1_runs.csv, e1_summary.csv, e1_summary.md")


if __name__ == "__main__":
    main()
