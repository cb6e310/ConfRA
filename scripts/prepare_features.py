#!/usr/bin/env python3
"""Extract word-level 8-band power features (8 x 105 = 840d) and frozen DistilBERT text embeddings."""

from __future__ import annotations

import argparse
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confra.data import read_manifest, resolve_eeg_file  # noqa: E402
from confra.engine import load_config  # noqa: E402

MAX_W = 56
BANDS = ((4, 6), (6.5, 8), (8.5, 10), (10.5, 13), (13.5, 18), (18.5, 30), (30.5, 40), (40.5, 50))


def band_chunk(task_tuple):
    shard_path, eeg_index, valid_samples, n_words = task_tuple
    arr = np.load(shard_path, mmap_mode="r")
    sig = np.asarray(arr[eeg_index, :valid_samples, :104], dtype=np.float32)
    if sig.shape[0] < 8 or not np.isfinite(sig).all():
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        if sig.shape[0] < 8:
            sig = np.pad(sig, ((0, 8 - sig.shape[0]), (0, 0)))
    nw = min(max(int(n_words), 2), MAX_W, max(1, sig.shape[0] // 16))
    chunks = np.array_split(sig, nw, axis=0)
    freqs = np.fft.rfftfreq(128, d=1.0 / 128.0)
    out = np.zeros((MAX_W, 840), dtype=np.float32)
    mask = np.zeros(MAX_W, dtype=np.uint8)
    for i, seg in enumerate(chunks):
        seg = np.nan_to_num(seg, nan=0.0, posinf=0.0, neginf=0.0)
        spec = np.abs(np.fft.rfft(seg, n=128, axis=0)) ** 2
        cols = []
        for lo, hi in BANDS:
            sel = (freqs >= lo) & (freqs <= hi)
            p = np.log10(spec[sel].mean(axis=0) + 1e-12) if np.any(sel) else np.zeros(104)
            cols.append(np.pad(p, (0, 1), constant_values=0.0))
        v = np.concatenate(cols).astype(np.float32)
        sd = float(v.std())
        out[i] = (v - v.mean()) / (sd if sd >= 1e-6 and math.isfinite(sd) else 1.0)
        mask[i] = 1
    return out.astype(np.float16), mask


def build_text_cache(manifest_csv: str, model_dir: str, out_path: str, device: str) -> None:
    import transformers
    rows = read_manifest(manifest_csv)
    text_index: dict[str, int] = {}
    texts: list[str] = []
    for r in rows:
        sid = str(r["stimulus_id"])
        if sid not in text_index:
            text_index[sid] = len(texts)
            texts.append(str(r["text"]))
    local_only = Path(model_dir).exists()
    tok = transformers.AutoTokenizer.from_pretrained(model_dir, local_files_only=local_only)
    lm = transformers.AutoModel.from_pretrained(model_dir, local_files_only=local_only).to(device).eval().requires_grad_(False)
    vecs = []
    with torch.no_grad():
        for st in range(0, len(texts), 128):
            enc = tok(texts[st:st + 128], padding=True, truncation=True, max_length=58, return_tensors="pt")
            out = lm(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device)).last_hidden_state.float()
            m = enc["attention_mask"].to(device).float().unsqueeze(-1)
            pooled = (out * m).sum(1) / m.sum(1)
            vecs.append(F.normalize(pooled, dim=-1).cpu())
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"text_index": text_index, "distil_pair": torch.cat(vecs, dim=0)}, out_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.json")
    p.add_argument("--datasets", nargs="+", default=["zuco1", "zuco2"], choices=["zuco1", "zuco2"])
    p.add_argument("--model-dir", default=None)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    cfg = load_config(args.config)

    for ds in args.datasets:
        manifest_csv = cfg["paths"]["manifests"][ds]
        rows = read_manifest(manifest_csv)
        band_path = Path(cfg["paths"]["band_features"][ds])
        meta_path = Path(cfg["paths"]["word_masks"][ds])
        band_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.parent.mkdir(parents=True, exist_ok=True)

        tasks = [(str(resolve_eeg_file(manifest_csv, r["eeg_file"])), int(r["eeg_index"]),
                  int(r["valid_samples"]), len(str(r["text"]).split())) for r in rows]
        arr = np.lib.format.open_memmap(band_path, mode="w+", dtype=np.float16, shape=(len(rows), MAX_W, 840))
        masks = np.zeros((len(rows), MAX_W), dtype=np.uint8)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (b, m) in enumerate(pool.map(band_chunk, tasks, chunksize=64)):
                arr[i] = b
                masks[i] = m
                if (i + 1) % 4000 == 0:
                    print(f"{ds} band features {i + 1}/{len(rows)}", flush=True)
        arr.flush()
        np.savez(meta_path, word_mask=masks, stim_id=np.asarray([r["stimulus_id"] for r in rows]))

        text_path = cfg["paths"]["pair_feature_caches"][ds]
        model_dir = args.model_dir or cfg["paths"]["distilbert_model_dir"]
        build_text_cache(manifest_csv, model_dir, text_path, args.device)
        print(f"{ds} features done -> {band_path}, {text_path}", flush=True)


if __name__ == "__main__":
    main()
