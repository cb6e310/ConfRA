from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Sampler

REQUIRED_COLUMNS = {"trial_id", "stimulus_id", "text", "split", "eeg_file", "eeg_index", "valid_samples"}


def read_manifest(path: str | Path) -> list[dict[str, str]]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Manifest missing columns: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Manifest is empty: {path}")
    seen_splits: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        seen_splits[row["stimulus_id"]].add(row["split"])
    overlap = [s for s, sp in seen_splits.items() if len(sp) > 1]
    if overlap:
        raise ValueError(f"Stimulus leakage across splits: {overlap[:5]}")
    return rows


def resolve_eeg_file(manifest_path: str | Path, eeg_file: str) -> Path:
    p = Path(eeg_file)
    manifest_dir = Path(manifest_path).resolve().parent
    if p.is_absolute() and p.is_file():
        return p
    for candidate in (manifest_dir / eeg_file, manifest_dir / "shards" / p.name):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Cannot resolve EEG shard for {eeg_file} relative to {manifest_dir}")


def select_train_stimuli(manifest_rows: list[dict], fraction: float, seed: int) -> set[str]:
    train_stims = sorted({r["stimulus_id"] for r in manifest_rows if r["split"] == "train"})
    order = np.random.default_rng(seed).permutation(train_stims).tolist()
    count = max(3, int(round(len(train_stims) * fraction)))
    return set(order[:count])


class ManifestFeatureDataset:
    def __init__(self, rows: list[dict], text_index: dict[str, int], text_features: torch.Tensor,
                 band_arr, word_mask_arr, manifest_indices: list[int]):
        self.rows = rows
        self.text_index = text_index
        self.text_embeddings = text_features
        self.band_arr = band_arr
        self.word_mask_arr = word_mask_arr
        self.manifest_indices = manifest_indices
        self.stimulus_ids = list(dict.fromkeys(str(r["stimulus_id"]) for r in rows))
        self.stimulus_to_rows: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            self.stimulus_to_rows.setdefault(str(r["stimulus_id"]), []).append(i)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        r = self.rows[index]
        gi = self.manifest_indices[index]
        eeg = torch.from_numpy(np.asarray(self.band_arr[gi], dtype=np.float32))
        mask = torch.from_numpy(np.asarray(self.word_mask_arr[gi])).bool()
        return {
            "eeg": eeg,
            "mask": mask,
            "text": self.text_embeddings[self.text_index[str(r["stimulus_id"]) ]],
            "stimulus_id": str(r["stimulus_id"]),
        }


def collate_trials(batch: list[dict]) -> dict:
    return {
        "eeg": torch.stack([item["eeg"] for item in batch]),
        "mask": torch.stack([item["mask"] for item in batch]),
        "text": torch.stack([item["text"] for item in batch]),
        "stimulus_ids": [item["stimulus_id"] for item in batch],
    }


class UniqueStimulusBatchSampler(Sampler[list[int]]):
    def __init__(self, dataset, batch_size: int, seed: int):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        rng = random.Random(self.seed)
        self.offsets = {stimulus: rng.randrange(0, 1 << 30) for stimulus in dataset.stimulus_ids}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        stimuli = list(self.dataset.stimulus_ids)
        rng.shuffle(stimuli)
        batches: list[list[int]] = []
        current: list[int] = []
        for stimulus in stimuli:
            repeated = self.dataset.stimulus_to_rows[stimulus]
            current.append(repeated[(self.offsets[stimulus] + self.epoch) % len(repeated)])
            if len(current) == self.batch_size:
                batches.append(current)
                current = []
        if len(current) >= 3:
            batches.append(current)
        elif current and batches:
            batches[-1].extend(current)
        elif current:
            raise ValueError("Cannot form a non-degenerate batch")
        rng.shuffle(batches)
        yield from batches

    def __len__(self) -> int:
        count = len(self.dataset.stimulus_ids)
        return count // self.batch_size + int(count % self.batch_size >= 3)


def build_datasets(manifest_csv: str | Path, band_path: str | Path, mask_path: str | Path,
                   payload: dict, selected_train: set[str] | None = None) -> dict:
    manifest_rows = read_manifest(manifest_csv)
    pair_feats, text_index = payload["distil_pair"], payload["text_index"]
    band_arr = np.load(band_path, mmap_mode="r")
    wmask = np.load(mask_path)["word_mask"]
    datasets = {}
    for phase in ("train", "validation", "test"):
        m_idx = [i for i, r in enumerate(manifest_rows)
                 if r["split"] == phase and (phase != "train" or selected_train is None or r["stimulus_id"] in selected_train)]
        sub_rows = [manifest_rows[i] for i in m_idx]
        datasets[phase] = ManifestFeatureDataset(sub_rows, text_index, pair_feats, band_arr, wmask, m_idx)
    return datasets
