#!/usr/bin/env python3
"""Aggregate student test metrics into mean/SD and paired delta summaries."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ARM_MAP = {"full": "Ours (Full)", "pairwise_only": "Ours (Pairwise only)"}


def mean_sd(vals) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    return [float(arr.mean()), float(arr.std(ddof=1))]


def summarize(metrics_dir: str | Path, seeds: list[int], budgets: list[float],
              datasets: list[str] | None = None) -> dict:
    datasets = datasets or ["zuco1", "zuco2"]
    metrics_dir = Path(metrics_dir)
    out = {"seeds": list(seeds), "budgets": list(budgets),
           "metric": "Full-bank EEG-to-text R@1/R@5/MRR (%) on 64d", "results": {}}
    for ds in datasets:
        out["results"][ds] = {}
        for fr in budgets:
            rows = {}
            for arm in ARM_MAP:
                files = [metrics_dir / f"student_{arm}_{ds}_f{fr:g}_s{s}.json" for s in seeds]
                missing = [str(p) for p in files if not p.is_file()]
                if missing:
                    raise FileNotFoundError(f"Missing {len(missing)} metric files, e.g. {missing[0]}")
                rows[arm] = [json.loads(p.read_text(encoding="utf-8")) for p in files]
            cell = {}
            for arm, label in ARM_MAP.items():
                rs = rows[arm]
                cell[label] = {
                    "r1": mean_sd([100 * r["capacities"]["64"]["full_bank"]["r@1"] for r in rs]),
                    "r5": mean_sd([100 * r["capacities"]["64"]["full_bank"]["r@5"] for r in rs]),
                    "mrr": mean_sd([100 * r["capacities"]["64"]["full_bank"]["mrr"] for r in rs]),
                    "t1_24": mean_sd([100 * r["capacities"]["64"]["nway24"]["top1"] for r in rs]),
                    "r1_seeds": [100 * r["capacities"]["64"]["full_bank"]["r@1"] for r in rs],
                }
            d = np.asarray(cell[ARM_MAP["full"]]["r1_seeds"]) - np.asarray(cell[ARM_MAP["pairwise_only"]]["r1_seeds"])
            m, sd = float(d.mean()), float(d.std(ddof=1))
            n = len(d)
            t = m / (sd / math.sqrt(n)) if sd > 1e-12 else 0.0
            ci95 = (2.093 if n == 20 else 2.776 if n == 5 else 1.96) * sd / math.sqrt(n)
            cell["delta_r1"] = {"mean_diff": m, "ci95_half": ci95, "t": t,
                                "pos": int((d > 0).sum()), "n": n}
            out["results"][ds][f"{fr:g}"] = cell
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--metrics-dir", default="outputs/metrics")
    p.add_argument("--out", default="outputs/summary.json")
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--datasets", nargs="+", default=["zuco1", "zuco2"], choices=["zuco1", "zuco2"])
    args = p.parse_args()
    if args.seeds is None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "default.json"
        args.seeds = json.loads(cfg_path.read_text())["evaluation"]["test_seeds"]
    summary = summarize(args.metrics_dir, args.seeds, args.fractions, args.datasets)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for ds in args.datasets:
        print(f"\n{ds}:")
        for fr in summary["budgets"]:
            c = summary["results"][ds][f"{fr:g}"]
            f, b, d = c["Ours (Full)"], c["Ours (Pairwise only)"], c["delta_r1"]
            print(f"  {int(fr*100)}%: Full {f['r1'][0]:.2f}±{f['r1'][1]:.2f} | "
                  f"Pairwise-only {b['r1'][0]:.2f}±{b['r1'][1]:.2f} | "
                  f"Δ {d['mean_diff']:+.2f} (t={d['t']:.2f})")


if __name__ == "__main__":
    main()
