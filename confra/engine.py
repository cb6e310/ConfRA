from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import UniqueStimulusBatchSampler, build_datasets, collate_trials, read_manifest, select_train_stimuli
from .losses import clip_symmetric_loss, relational_loss
from .metrics import eval_test_metrics
from .model import build_model

ARM_LABELS = {
    "full": "Ours (Full)",
    "pairwise_only": "Ours (Pairwise only)",
}


def load_config(path: str | Path) -> dict:
    cfg_path = Path(path).resolve()
    root = cfg_path.parent.parent
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    for key in ("manifests", "band_features", "word_masks", "pair_feature_caches"):
        paths[key] = {ds: str((root / p).resolve()) for ds, p in paths[key].items()}
    for key in ("distilbert_model_dir", "out_root"):
        paths[key] = str((root / paths[key]).resolve())
    cfg["_root"] = str(root)
    return cfg


def make_optimizer_and_sched(model, cfg: dict):
    tr = cfg["training"]
    steps = int(tr["steps"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr["lr"]), weight_decay=float(tr["weight_decay"]))
    warmup = int(tr["warmup_steps"])

    def lr_lambda(st):
        if st < warmup:
            return (st + 1) / warmup
        p = min(1.0, (st - warmup) / max(1, steps - warmup))
        return 0.5 * (1.0 + math.cos(math.pi * p))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def val_scores(model, val_ds, pair_feats, text_index, device: str) -> tuple[float, float]:
    model.eval()
    loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_trials)
    ev, tids = [], []
    with torch.no_grad():
        for b in loader:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ev.append(model.encode_eeg(b["eeg"].to(device), b["mask"].to(device)).float().cpu())
            tids.extend(b["stimulus_ids"])
    ev = torch.cat(ev)
    stim_sorted = sorted(val_ds.stimulus_ids)
    tfeats = pair_feats[[text_index[s] for s in stim_sorted]].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        tv = model.encode_text(tfeats).float().cpu()
    target_idx = torch.tensor([stim_sorted.index(s) for s in tids], dtype=torch.long)
    r1s = []
    for d in (64, min(256, ev.shape[1])):
        scores = F.normalize(ev[:, :d], dim=-1) @ F.normalize(tv[:, :d], dim=-1).T
        ranks = (scores.argsort(dim=-1, descending=True) == target_idx[:, None]).nonzero()[:, 1] + 1
        r1s.append(float((ranks == 1).float().mean().item()))
    model.train()
    return r1s[0], r1s[-1]


def _train_loop(model, cfg: dict, ds_set: dict, payload: dict, seed: int, teachers: list, arm: str, device: str):
    tr = cfg["training"]
    steps, batch_size = int(tr["steps"]), int(tr["batch_size"])
    temp_s, temp_l = float(tr["temp_s"]), float(tr["temp_l"])
    tau_kd, beta = float(cfg["method"]["tau_kd"]), float(cfg["method"]["beta"])
    alpha_s, alpha_l = cfg["method"]["capacity_weights"]
    grad_clip = float(tr["grad_clip"])
    opt, sched = make_optimizer_and_sched(model, cfg)
    sampler = UniqueStimulusBatchSampler(ds_set["train"], batch_size, seed)
    loader = DataLoader(ds_set["train"], batch_sampler=sampler, num_workers=0, collate_fn=collate_trials)

    best_s, best_r64, best_r256, best_state = float("-inf"), 0.0, 0.0, None
    step, ep = 0, 0
    while step < steps:
        sampler.set_epoch(ep)
        for b in loader:
            if step >= steps:
                break
            model.train()
            eeg = b["eeg"].to(device)
            mask = b["mask"].to(device)
            pair_t = b["text"].to(device)
            opt.zero_grad(set_to_none=True)
            if arm == "full":
                P_rows, P_cols = [], []
                with torch.no_grad():
                    for tm in teachers:
                        tm.eval()
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            e_t = tm.encode_eeg(eeg, mask)
                            t_t = tm.encode_text(pair_t)
                        e64t = F.normalize(e_t[:, :64].float(), dim=-1)
                        t64t = F.normalize(t_t[:, :64].float(), dim=-1)
                        ct = e64t @ t64t.T
                        P_rows.append(torch.softmax(ct / tau_kd, dim=-1))
                        P_cols.append(torch.softmax(ct.T / tau_kd, dim=-1))
                P_row = torch.stack(P_rows, dim=0).mean(dim=0)
                P_col = torch.stack(P_cols, dim=0).mean(dim=0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ev = model.encode_eeg(eeg, mask)
                tv = model.encode_text(pair_t)
            s64 = model.score(ev, tv, 64, temp_s)
            s256 = model.score(ev, tv, 256, temp_l)
            if arm == "full":
                loss = relational_loss(s64, s256, P_row, P_col, beta, alpha_s, alpha_l)
            elif arm == "pairwise_only":
                loss = clip_symmetric_loss(s64)
            else:
                loss = 0.5 * clip_symmetric_loss(s64) + 0.5 * clip_symmetric_loss(s256)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0 or step == steps:
                r64, r256 = val_scores(model, ds_set["validation"], payload["distil_pair"], payload["text_index"], device)
                vs = 0.5 * (r64 + r256)
                if vs > best_s:
                    best_s, best_r64, best_r256 = vs, r64, r256
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ep += 1
    model.load_state_dict(best_state)
    return best_r64, best_r256, best_state


def _build_ds(cfg: dict, ds: str, manifest: str, payload: dict, selected):
    return build_datasets(manifest, cfg["paths"]["band_features"][ds], cfg["paths"]["word_masks"][ds], payload, selected)


def _bsfb_mcfg(cfg: dict, payload: dict) -> dict:
    mcfg = dict(cfg["model"])
    mcfg["text_dim"] = int(payload["distil_pair"].shape[1])
    mcfg.update(cfg["bsfb_model"])
    return mcfg


def peer_teacher_path(cfg: dict, ds: str, fraction: float, seed: int, k: int) -> Path:
    return Path(cfg["paths"]["out_root"]) / "teachers" / f"peer_k{k}_f{fraction:g}_{ds}_s{seed}.pt"


def train_peer_teacher(cfg: dict, ds: str, fraction: float, seed: int, k: int, device: str = "cuda:0") -> dict:
    out_root = Path(cfg["paths"]["out_root"])
    tpath = peer_teacher_path(cfg, ds, fraction, seed, k)
    mpath = out_root / "metrics" / f"teacher_peer_k{k}_f{fraction:g}_{ds}_s{seed}.json"
    if mpath.is_file() and tpath.is_file():
        return json.loads(mpath.read_text(encoding="utf-8"))
    tpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.parent.mkdir(parents=True, exist_ok=True)

    opt_seed = int(seed) + int(cfg["method"]["peer_teacher_seed_offset"]) + int(cfg["method"]["teacher_seed_stride"]) * int(k)
    torch.manual_seed(opt_seed)
    np.random.seed(opt_seed)
    torch.cuda.manual_seed_all(opt_seed)
    torch.cuda.set_device(device)

    payload = torch.load(cfg["paths"]["pair_feature_caches"][ds], map_location="cpu", weights_only=False)
    rows = read_manifest(cfg["paths"]["manifests"][ds])
    selected = select_train_stimuli(rows, fraction, seed=seed)
    ds_set = _build_ds(cfg, ds, cfg["paths"]["manifests"][ds], payload, selected)
    mcfg = _bsfb_mcfg(cfg, payload)
    model = build_model(mcfg, device)
    best_r64, best_r256, best_state = _train_loop(model, cfg, ds_set, payload, opt_seed, [], "teacher", device)

    torch.save({"state": best_state, "mcfg": mcfg, "seed": opt_seed}, tpath)
    result = {"role": "peer_teacher", "dataset": ds, "fraction": fraction, "pairing_seed": seed,
              "opt_seed": opt_seed, "best_val_r1_64": best_r64, "best_val_r1_256": best_r256}
    mpath.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train_student(cfg: dict, ds: str, seed: int, train_fraction: float, arm: str,
                  device: str = "cuda:0", save_ckpt: bool = False) -> dict:
    if arm not in ("full", "pairwise_only"):
        raise ValueError(f"Unknown arm: {arm}")
    out_root = Path(cfg["paths"]["out_root"])
    mpath = out_root / "metrics" / f"student_{arm}_{ds}_f{train_fraction:g}_s{seed}.json"
    if mpath.is_file():
        return json.loads(mpath.read_text(encoding="utf-8"))
    mpath.parent.mkdir(parents=True, exist_ok=True)

    n_teachers = int(cfg["method"]["teachers_count"])
    if arm == "full":
        for k in range(n_teachers):
            train_peer_teacher(cfg, ds, train_fraction, seed, k, device)

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.set_device(device)

    payload = torch.load(cfg["paths"]["pair_feature_caches"][ds], map_location="cpu", weights_only=False)
    rows = read_manifest(cfg["paths"]["manifests"][ds])
    selected = select_train_stimuli(rows, train_fraction, seed=seed)
    ds_set = _build_ds(cfg, ds, cfg["paths"]["manifests"][ds], payload, selected)

    mcfg = _bsfb_mcfg(cfg, payload)
    if arm == "pairwise_only":
        mcfg["embedding_dim"] = 64
    model = build_model(mcfg, device)

    teachers = []
    if arm == "full":
        for k in range(n_teachers):
            ck = torch.load(peer_teacher_path(cfg, ds, train_fraction, seed, k), map_location="cpu", weights_only=False)
            tm = build_model(ck["mcfg"], device)
            tm.load_state_dict(ck["state"])
            tm.eval().requires_grad_(False)
            teachers.append(tm)

    started = time.monotonic()
    best_r64, best_r256, best_state = _train_loop(model, cfg, ds_set, payload, seed, teachers, arm, device)
    model.load_state_dict(best_state)
    tm = eval_test_metrics(model, ds_set["test"], device)

    if save_ckpt:
        ck_dir = out_root / "checkpoints"
        ck_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state": best_state, "mcfg": mcfg}, ck_dir / f"student_{arm}_{ds}_f{train_fraction:g}_s{seed}.pt")

    result = {
        "arm": arm, "label": ARM_LABELS[arm], "dataset": ds, "seed": seed,
        "train_fraction": train_fraction, "teacher_fraction": train_fraction if arm == "full" else None,
        "teacher_count": n_teachers if arm == "full" else 0,
        "mcfg": mcfg, "best_val_r1_64": best_r64, "best_val_r1_256": best_r256,
        "train_seconds": time.monotonic() - started, "capacities": tm["capacities"],
    }
    mpath.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
