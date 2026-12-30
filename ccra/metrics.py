from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import collate_trials


def scores_for_capacity(eeg_vectors: torch.Tensor, text_vectors: torch.Tensor, dimension: int) -> torch.Tensor:
    eeg = F.normalize(eeg_vectors[:, :dimension].float(), dim=-1)
    text = F.normalize(text_vectors[:, :dimension].float(), dim=-1)
    return eeg @ text.T


def rank_metrics(scores: torch.Tensor, targets: list[str], candidate_ids: list[str]) -> dict:
    target_map = {str(value): i for i, value in enumerate(candidate_ids)}
    indices = torch.tensor([target_map[str(value)] for value in targets], dtype=torch.long)
    order = scores.argsort(dim=-1, descending=True)
    ranks = (order == indices[:, None]).nonzero(as_tuple=False)[:, 1] + 1
    return {
        "r@1": float((ranks == 1).float().mean().item()),
        "r@5": float((ranks <= 5).float().mean().item()),
        "mrr": float((1.0 / ranks.float()).mean().item()),
        "n_queries": int(len(targets)),
        "candidate_count": int(len(candidate_ids)),
    }


def fixed_batches(rows: list[dict]) -> list[list[int]]:
    remaining = list(range(len(rows)))
    batches = []
    while remaining:
        used, current, unused = set(), [], []
        for index in remaining:
            stimulus = rows[index]["stimulus_id"]
            if stimulus not in used and len(current) < 24:
                used.add(stimulus)
                current.append(index)
            else:
                unused.append(index)
        if len(current) < 24:
            break
        batches.append(current)
        remaining = unused
    return batches


def nway_metrics(scores: torch.Tensor, target_ids: list[str], candidate_ids: list[str],
                 rows: list[dict], batches: list[list[int]]) -> dict:
    hits = {1: 0, 5: 0, 10: 0}
    rr = 0.0
    cand_index = {str(c): j for j, c in enumerate(candidate_ids)}
    for batch in batches:
        batch_stims = [target_ids[i] for i in batch]
        assert len(set(batch_stims)) == 24
        idx = torch.tensor(batch, dtype=torch.long)
        col_idx = torch.tensor([cand_index[s] for s in batch_stims], dtype=torch.long)
        sub = scores.index_select(0, idx).index_select(1, col_idx)
        order = sub.argsort(dim=-1, descending=True)
        pos = torch.arange(24)
        ranks = (order == pos[:, None]).nonzero(as_tuple=False)[:, 1] + 1
        for k in hits:
            hits[k] += int((ranks <= k).sum().item())
        rr += float((1.0 / ranks.float()).sum().item())
    n = 24 * len(batches)
    return {
        "n_batches": len(batches), "n_queries": n, "candidate_count": 24,
        "omitted_test_records": len(rows) - n,
        "top1": hits[1] / n if n else 0.0, "top5": hits[5] / n if n else 0.0,
        "top10": hits[10] / n if n else 0.0, "mrr@24": rr / n if n else 0.0,
    }


@torch.inference_mode()
def eval_test_metrics(model, test_ds, device: str) -> dict:
    loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0, collate_fn=collate_trials)
    model.eval()
    eeg_vecs = []
    for batch in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.encode_eeg(batch["eeg"].to(device), batch["mask"].to(device)).float().cpu()
        eeg_vecs.append(e)
    eeg_vecs = torch.cat(eeg_vecs)
    stim_list = test_ds.stimulus_ids
    text_feats = test_ds.text_embeddings[[test_ds.text_index[s] for s in stim_list]].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        text_vecs = model.encode_text(text_feats).float().cpu()

    candidate_ids = sorted(stim_list)
    perm = [stim_list.index(s) for s in candidate_ids]
    text_vecs_sorted = text_vecs[perm]
    targets = [str(r["stimulus_id"]) for r in test_ds.rows]
    test_rows = [{"stimulus_id": sid} for sid in targets]
    batches = fixed_batches(test_rows)
    caps = {}
    for d in (64, 256):
        scores = scores_for_capacity(eeg_vecs, text_vecs_sorted, d)
        caps[str(d)] = {
            "full_bank": rank_metrics(scores, targets, candidate_ids),
            "nway24": nway_metrics(scores, targets, candidate_ids, test_rows, batches),
        }
    return {"capacities": caps}
