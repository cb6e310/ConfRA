#!/usr/bin/env python3
"""Train the frozen cross-modal teacher ensemble on 100% training pairs."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_pool(jobs: list[list[str]], gpus: list[int], log_dir: Path, script_path: Path | None = None) -> list:
    script = str(script_path or Path(__file__).resolve())
    log_dir.mkdir(parents=True, exist_ok=True)
    q: Queue = Queue()
    for j in jobs:
        q.put(j)
    errors = []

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
                print(f"DONE {j}", flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, gpus))
    return errors


def load_root_out(config_path: str) -> str:
    import json
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    root = Path(config_path).resolve().parent.parent
    return str((root / cfg["paths"]["out_root"]).resolve())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--datasets", nargs="+", default=["zuco1", "zuco2"])
    p.add_argument("--indices", nargs="+", type=int, default=[0, 1, 2, 3])
    p.add_argument("--gpus", nargs="+", type=int, default=[0])
    p.add_argument("--worker", action="store_true")
    p.add_argument("--ds")
    p.add_argument("--t-idx", type=int)
    args = p.parse_args()

    if args.worker:
        from confra.engine import load_config, train_teacher
        cfg = load_config(args.config)
        r = train_teacher(cfg, args.ds, args.t_idx, device="cuda:0")
        print("TEACHER_DONE", r["dataset"], r["tidx"], flush=True)
        return

    cfg_arg = str(Path(args.config).resolve())
    jobs = [["--config", cfg_arg, "--worker", "--ds", ds, "--t-idx", str(i)]
            for ds in args.datasets for i in args.indices]
    log_dir = Path(load_root_out(args.config)) / "logs_teachers"
    errors = run_pool(jobs, args.gpus, log_dir)
    if errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
