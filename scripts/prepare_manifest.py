#!/usr/bin/env python3
"""Build stimulus-disjoint ZuCo manifests and EEG shards from raw MATLAB files."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample

FIELDS = ["trial_id", "stimulus_id", "text", "split", "eeg_file", "eeg_index",
          "valid_samples", "dataset", "subject_id", "task", "source_index"]


def assign_stimulus_ids(records: list[dict]) -> None:
    norm = lambda t: " ".join(t.casefold().split())
    keys = sorted({norm(r["text"]) for r in records})
    id_map = {k: f"stim_{i:05d}" for i, k in enumerate(keys)}
    for row in records:
        row["stimulus_id"] = id_map[norm(row["text"])]


def clean_signal(raw: np.ndarray, channels: int, source_rate: int, target_rate: int, max_samples: int):
    eeg = np.asarray(raw, dtype=np.float32)
    if eeg.ndim != 2 or not np.isfinite(eeg).all():
        return None
    if eeg.shape[0] in (channels, channels + 1):
        samples_by_channel = eeg
    elif eeg.shape[1] in (channels, channels + 1):
        samples_by_channel = eeg.T
    else:
        return None
    if samples_by_channel.shape[1] == channels + 1:
        if np.any(samples_by_channel[:, -1]):
            return None
        samples_by_channel = samples_by_channel[:, :channels]
    if samples_by_channel.shape[1] != channels:
        return None
    source_samples = samples_by_channel.shape[0]
    if source_samples < round(0.5 * source_rate) or source_samples > round(10 * source_rate):
        return None
    target_samples = int(source_samples * target_rate / source_rate)
    if target_samples < 1 or target_samples > max_samples:
        return None
    signal = resample(samples_by_channel.T, target_samples, axis=1).T.astype(np.float32)
    padded = np.zeros((max_samples, 128), dtype=np.float32)
    padded[:target_samples, :channels] = signal
    return padded, int(target_samples)


def collect_zuco1(root: Path, shard_dir: Path, source_rate: int, target_rate: int, max_samples: int) -> list[dict]:
    dirs = (("task1", "task1- SR/Matlab files"), ("task2", "task2 - NR/Matlab files"), ("task3", "task3 - TSR/Matlab files"))
    records = []
    for task, rel in dirs:
        for source in sorted((root / rel).glob("results*.mat")):
            payload = loadmat(source, squeeze_me=True, struct_as_record=False)
            sentences = np.atleast_1d(payload["sentenceData"])
            subject = re.sub(r"^results|_(SR|NR|TSR)$", "", source.stem)
            signals, local = [], []
            for index, sentence in enumerate(sentences):
                text = str(sentence.content).strip()
                prep = clean_signal(sentence.rawData, 104, source_rate, target_rate, max_samples)
                if not text or prep is None:
                    continue
                sig, valid = prep
                local.append({
                    "trial_id": f"ZuCo1_{task}:{subject}:{index + 1}",
                    "text": text, "dataset": "ZuCo1", "subject_id": subject, "task": task,
                    "source_index": index, "eeg_index": len(signals), "valid_samples": valid,
                })
                signals.append(sig)
            if signals:
                name = f"{task}_{subject}.eeg.npy"
                np.save(shard_dir / name, np.stack(signals), allow_pickle=False)
                for row in local:
                    row["eeg_file"] = f"shards/{name}"
                    records.append(row)
            print(f"{source.name}: {len(local)} trials", flush=True)
    return records


def _h5_ref(handle, dataset, index):
    value = dataset[index] if dataset.ndim == 1 else (dataset[0, index] if dataset.shape[0] == 1 else dataset[index, 0])
    refs = np.asarray(value, dtype=object).reshape(-1)
    for ref in refs:
        if isinstance(ref, h5py.Reference) and ref:
            return handle[ref]
    raise ValueError(f"Missing HDF5 reference at {dataset.name}[{index}]")


def _h5_text(handle, content, index) -> str:
    codes = np.asarray(_h5_ref(handle, content, index)).reshape(-1)
    return "".join(chr(int(c)) for c in codes if int(c) != 0).strip()


def collect_zuco2(root: Path, shard_dir: Path, source_rate: int, target_rate: int, max_samples: int) -> list[dict]:
    records = []
    files = sorted((root / rel).glob("results*.mat") for rel in ("task1 - NR/Matlab files", "task2 - TSR/Matlab files"))
    files = [p for group in files for p in group]
    if not files:
        raise FileNotFoundError(f"No ZuCo 2.0 results*.mat under {root}")
    for source in files:
        task = "task1" if "task1" in source.as_posix() else "task2"
        subject = re.sub(r"^results|_(NR|TSR)$", "", source.stem)
        with h5py.File(source, "r") as handle:
            sd = handle["sentenceData"]
            raw_data, content = sd["rawData"], sd["content"]
            signals, local = [], []
            for index in range(max(raw_data.shape)):
                text = _h5_text(handle, content, index)
                prep = clean_signal(_h5_ref(handle, raw_data, index), 104, source_rate, target_rate, max_samples)
                if not text or prep is None:
                    continue
                sig, valid = prep
                local.append({
                    "trial_id": f"ZuCo2_{task}:{subject}:{index + 1}",
                    "text": text, "dataset": "ZuCo2", "subject_id": subject, "task": task,
                    "source_index": index, "eeg_index": len(signals), "valid_samples": valid,
                })
                signals.append(sig)
            if signals:
                name = f"{source.stem}.eeg.npy"
                np.save(shard_dir / name, np.stack(signals), allow_pickle=False)
                for row in local:
                    row["eeg_file"] = f"shards/{name}"
                    records.append(row)
        print(f"{source.name}: {len(local)} trials", flush=True)
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=("zuco1", "zuco2"), required=True)
    p.add_argument("--raw-root", required=True, type=Path)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--source-rate", type=int, default=500)
    p.add_argument("--target-rate", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--validation-ratio", type=float, default=0.1)
    args = p.parse_args()

    out_dir = args.output or Path("data") / args.dataset
    manifest_path = out_dir / f"{args.dataset}_manifest.csv"
    if manifest_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest_path}")
    shard_dir = out_dir / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    max_samples = round(args.target_rate * 10)

    records = (collect_zuco1 if args.dataset == "zuco1" else collect_zuco2)(
        args.raw_root, shard_dir, args.source_rate, args.target_rate, max_samples
    )
    assign_stimulus_ids(records)
    stimuli = sorted({r["stimulus_id"] for r in records})
    np.random.default_rng(args.seed).shuffle(stimuli)
    n_train = round(len(stimuli) * args.train_ratio)
    n_val = round(len(stimuli) * (args.train_ratio + args.validation_ratio))
    split_map = {s: ("train" if i < n_train else "validation" if i < n_val else "test") for i, s in enumerate(stimuli)}
    for row in records:
        row["split"] = split_map[row["stimulus_id"]]

    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)

    audit = {
        "dataset": args.dataset, "records": len(records), "stimuli": len(stimuli),
        "split_stimuli": {sp: sum(v == sp for v in split_map.values()) for sp in ("train", "validation", "test")},
        "split_records": {sp: sum(r["split"] == sp for r in records) for sp in ("train", "validation", "test")},
        "stimulus_overlap": 0, "seed": args.seed,
    }
    (out_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
