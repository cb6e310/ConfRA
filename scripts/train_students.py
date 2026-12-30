#!/usr/bin/env python3
"""Train Ours (Full) and Ours (Pairwise only) students across pair budgets and seeds.
For Ours (Full), the budget-matched peer teacher is trained and cached automatically first."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from confra.engine import load_config, train_student  # noqa: E402


def run_pool(jobs: list[list[str]], gpus: list[int], log_dir: Path) -> list:
    log_dir.mkdir(parents=True, exist_ok=True)
    q: Queue = Queue()
    for j in jobs:
        q.put(j)
    errors = []
    script = str(Path(__file__).resolve())

    def worker(gpu: int):
        while True:
            try:
                j = q.get_nowait()
            except Empty:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="4",
                       OPENBLAS_NUM_THREADS="4", HF_HUB_OFFLINE="1")
            name = re.sub(r"[^A-Za-z0-9_.-]+", "_", "_".join(j[2:]))[-150:] + ".log"
            with (log_dir / name).open("w", encoding="utf-8") as fh:
                p = subprocess.run([sys.executable, script] + j,
                                   cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=7200)
            if p.returncode != 0:
                errors.append(j)
                print(f"FAILED {j} (see {log_dir / name})", flush=True)
            else:
                print(f"DONE {j[-3:]}", flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, gpus))
    return errors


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

    cfg_path = str(Path(args.config).resolve())
    cfg = load_config(cfg_path)
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["evaluation"]["test_seeds"]]

    if args.worker:
        r = train_student(cfg, args.ds, args.seed, args.fraction, args.arm,
                          device="cuda:0", save_ckpt=args.save_ckpt)
        print("STUDENT_DONE", r["arm"], r["dataset"], r["train_fraction"], r["seed"], flush=True)
        return

    jobs = []
    for fr in args.fractions:
        for ds in args.datasets:
            for s in seeds:
                for arm in args.arms:
                    j = ["--config", cfg_path, "--worker", "--ds", ds, "--fraction", str(fr),
                         "--seed", str(s), "--arm", arm]
                    if args.save_ckpt:
                        j.append("--save-ckpt")
                    jobs.append(j)
    log_dir = Path(cfg["paths"]["out_root"]) / "logs_students"
    if run_pool(jobs, args.gpus, log_dir):
        sys.exit(1)


if __name__ == "__main__":
    main()
