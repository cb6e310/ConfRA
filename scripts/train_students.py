#!/usr/bin/env python3
"""Train Ours (Full) and Ours (Pairwise only) students across pair budgets and seeds."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.train_teachers import load_root_out, run_pool  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--arms", nargs="+", default=["pairwise_only", "full"], choices=["pairwise_only", "full"])
    p.add_argument("--datasets", nargs="+", default=["zuco1", "zuco2"])
    p.add_argument("--fractions", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    p.add_argument("--seeds", nargs="+", type=int, default=None)
    p.add_argument("--gpus", nargs="+", type=int, default=[0])
    p.add_argument("--save-ckpt", action="store_true")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--ds")
    p.add_argument("--arm")
    p.add_argument("--fraction", type=float)
    p.add_argument("--seed", type=int)
    args = p.parse_args()

    from confra.engine import load_config, train_student
    if args.seeds is None:
        cfg = load_config(args.config)
        args.seeds = [int(s) for s in cfg["evaluation"]["test_seeds"]]

    if args.worker:
        cfg = load_config(args.config)
        r = train_student(cfg, args.ds, args.seed, args.fraction, args.arm,
                          device="cuda:0", save_ckpt=args.save_ckpt)
        print("STUDENT_DONE", r["arm"], r["dataset"], r["train_fraction"], r["seed"], flush=True)
        return

    cfg_arg = str(Path(args.config).resolve())
    jobs = []
    for fr in args.fractions:
        for ds in args.datasets:
            for s in args.seeds:
                for arm in args.arms:
                    j = ["--config", cfg_arg, "--worker", "--ds", ds, "--fraction", str(fr),
                         "--seed", str(s), "--arm", arm]
                    if args.save_ckpt:
                        j.append("--save-ckpt")
                    jobs.append(j)
    errors = run_pool(jobs, args.gpus, Path(load_root_out(cfg_arg)) / "logs_students",
                      script_path=Path(__file__).resolve())
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
