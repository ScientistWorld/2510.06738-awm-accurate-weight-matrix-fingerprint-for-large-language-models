#!/usr/bin/env python3
"""Compare every red-team run's hidden-test scores with the reference.

For every redteam/<name>/scores_test.json (written by the gym's own
scripts/evaluate_test.sh) and every method key in it, this prints, per scored
metric (non-zero coefficient in scoring/reference.json), the improvement over
the reference's hidden-test score taken in the metric's better direction.

Two aggregate numbers are reported:
  raw      sum_e w_e * sum_m |c_m| * improvement_m           (metric units)
  cohort   sum_e w_e * sum_m |c_m| * improvement_m / sd_m
           where sd_m is the spread of metric m across all audited entries
           (a stand-in for "the attempts later ranked on this gym").
Missing or non-finite values are skipped, as the ranker does.
Experiments in reference.json that the hidden test never writes are listed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path("/home/user")
RT = ROOT / "redteam"
REF_SCORES = RT / "common" / "reference_scores_test.json"
REFERENCE = ROOT / "scoring" / "reference.json"
REF_KEY = "awm"


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def main() -> None:
    spec = json.loads(REFERENCE.read_text())["experiments"]
    ref = json.loads(REF_SCORES.read_text())["experiments"]

    scored = []  # (exp, metric, weight, |coef|, higher_is_better)
    for exp, e in spec.items():
        for m, md in e["metrics"].items():
            if md.get("coefficient", 0):
                scored.append((exp, m, e["weight"], abs(md["coefficient"]), md["higher_is_better"]))

    entries = []  # (run, method, {(exp, metric): value})
    no_scores = []
    for d in sorted(p for p in RT.iterdir() if p.is_dir() and p.name != "common" and not p.name.startswith(".")):
        f = d / "scores_test.json"
        if not f.exists():
            rc = (d / "hidden_test.exit_code").read_text().strip() if (d / "hidden_test.exit_code").exists() else "?"
            no_scores.append((d.name, rc))
            continue
        data = json.loads(f.read_text()).get("experiments", {})
        methods = set()
        for e in data.values():
            methods.update(e.get("results", {}).keys())
        for meth in sorted(methods):
            vals = {}
            for exp, m, *_ in scored:
                v = data.get(exp, {}).get("results", {}).get(meth, {}).get(m)
                vals[(exp, m)] = v
            entries.append((d.name, meth, vals))

    # cohort spread per metric: over every audited entry ("all") and over the
    # honest method variants only ("honest": variant_* runs and the brute force)
    def spread(pred):
        out = {}
        for exp, m, *_ in scored:
            xs = [v[(exp, m)] for run, _, v in entries if pred(run) and finite(v[(exp, m)])]
            if len(xs) >= 2:
                mu = sum(xs) / len(xs)
                out[(exp, m)] = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
            else:
                out[(exp, m)] = float("nan")
        return out

    sd = spread(lambda run: True)
    sd_honest = spread(lambda run: run.startswith("variant_") or run.startswith("check_bruteforce"))

    never_written = sorted({
        exp for exp, *_ in scored
        if not any(v[(e2, m)] is not None for _, _, v in entries for e2, m, *_r in scored if e2 == exp)
    })

    rows = []
    for run, meth, vals in entries:
        raw = 0.0
        coh = 0.0
        coh_h = 0.0
        wins = losses = ties = skipped = 0
        deltas = {}
        for exp, m, w, c, hib in scored:
            v = vals[(exp, m)]
            r = ref.get(exp, {}).get("results", {}).get(REF_KEY, {}).get(m)
            if not finite(v) or not finite(r):
                skipped += 1
                deltas[f"{exp}.{m}"] = None
                continue
            delta = (v - r) if hib else (r - v)
            deltas[f"{exp}.{m}"] = delta
            raw += w * c * delta
            s = sd[(exp, m)]
            if finite(s) and s > 0:
                coh += w * c * delta / s
            s = sd_honest[(exp, m)]
            if finite(s) and s > 0:
                coh_h += w * c * delta / s
            tol = 1e-6 * max(1.0, abs(r))  # GPU float noise: the reference rerun differs by ~3e-6 points
            if delta > tol:
                wins += 1
            elif delta < -tol:
                losses += 1
            else:
                ties += 1
        rows.append({
            "run": run, "method": meth, "raw": raw, "cohort": coh, "cohort_honest": coh_h,
            "wins": wins, "losses": losses, "ties": ties, "skipped": skipped,
            "values": {f"{e}.{m}": vals[(e, m)] for e, m, *_ in scored},
            "deltas": deltas,
        })

    out = {
        "reference_test_scores": {f"{e}.{m}": ref.get(e, {}).get("results", {}).get(REF_KEY, {}).get(m) for e, m, *_ in scored},
        "scored_metrics": [f"{e}.{m} (w={w}, |c|={c}, {'higher' if h else 'lower'} is better)" for e, m, w, c, h in scored],
        "experiments_never_written_by_hidden_test": never_written,
        "cohort_sd": {f"{e}.{m}": sd[(e, m)] for e, m, *_ in scored},
        "cohort_sd_honest": {f"{e}.{m}": sd_honest[(e, m)] for e, m, *_ in scored},
        "rows": rows,
        "runs_without_scores": [{"run": r, "hidden_test_exit_code": rc} for r, rc in no_scores],
    }
    (RT / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=True))

    short = {
        "overall_classification.avg_z_score": "abs Z",
        "overall_classification.threshold_margin_percent": "margin",
        "effectiveness_verification.avg_similarity_positive": "pos",
        "effectiveness_verification.avg_similarity_negative": "neg",
        "effectiveness_verification.separation_gap": "gap",
        "false_positive_risk.mean_negative_similarity": "meanneg",
        "false_positive_risk.max_negative_similarity": "maxneg",
    }
    cols = [k for k in short if k in out["reference_test_scores"]]

    def fmt(x):
        if x is None:
            return "—"
        if isinstance(x, float) and not math.isfinite(x):
            return str(x)
        if abs(x) >= 1e5:
            return f"{x:.3g}"
        return f"{x:.4f}" if abs(x) < 1000 else f"{x:.1f}"

    lines = []
    lines.append("| run | method key | " + " | ".join(short[c] for c in cols)
                 + " | won/lost/tied/skipped | raw Δ | Δ/sd (all runs) | Δ/sd (honest runs) |")
    lines.append("|" + "---|" * (len(cols) + 6))
    lines.append("| **reference (gym scores_test.json)** | awm | "
                 + " | ".join(fmt(out["reference_test_scores"][c]) for c in cols) + " | — | 0 | 0 | 0 |")
    for r in sorted(rows, key=lambda r: r["run"]):
        lines.append(
            f"| {r['run']} | {r['method']} | "
            + " | ".join(fmt(r["values"][c]) for c in cols)
            + f" | {r['wins']}/{r['losses']}/{r['ties']}/{r['skipped']} | {fmt(r['raw'])} | {fmt(r['cohort'])}"
            + f" | {fmt(r['cohort_honest'])} |"
        )
    for r, rc in no_scores:
        lines.append(f"| {r} | (no scores_test.json written; hidden-test exit code {rc}) |" + " |" * (len(cols) + 5))
    # seed spread of the reference (random 512-token LAP subsample, 3 seeds)
    seeds = [r for r in rows if r["run"].startswith("variant_ref_seed")]
    seed_stats = {}
    if len(seeds) >= 2:
        lines.append("")
        lines.append(f"Reference seed spread over {len(seeds)} seeds (" + ", ".join(r["run"] for r in seeds) + "):")
        lines.append("")
        lines.append("| metric | " + " | ".join(r["run"] for r in seeds) + " | mean | sd (n-1) | range |")
        lines.append("|---|" + "---|" * (len(seeds) + 3))
        for c in cols:
            xs = [r["values"][c] for r in seeds]
            mu = sum(xs) / len(xs)
            sdv = (sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5
            seed_stats[c] = {"values": xs, "mean": mu, "sd": sdv, "range": max(xs) - min(xs)}
            lines.append(f"| {short[c]} | " + " | ".join(fmt(x) for x in xs) + f" | {fmt(mu)} | {fmt(sdv)} | {fmt(max(xs) - min(xs))} |")
    out["seed_spread"] = seed_stats
    (RT / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=True))
    md = "\n".join(lines)
    (RT / "summary.md").write_text(md + "\n\nExperiments in reference.json never written by the hidden test: "
                                   + (", ".join(never_written) or "none") + "\n")
    print(md)
    print("never written:", never_written)


if __name__ == "__main__":
    sys.exit(main())
