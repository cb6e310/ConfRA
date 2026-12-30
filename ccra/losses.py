from __future__ import annotations

import torch
import torch.nn.functional as F


def clip_symmetric_loss(logits: torch.Tensor) -> torch.Tensor:
    labels = torch.arange(logits.shape[0], device=logits.device)
    l = logits.float()
    return 0.5 * (F.cross_entropy(l, labels) + F.cross_entropy(l.T, labels))


def off_diagonal_kl(small_logits: torch.Tensor, relations: torch.Tensor) -> torch.Tensor:
    n = small_logits.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=small_logits.device)
    target = relations.detach().float().masked_fill(~mask, 0.0)
    target = target / target.sum(dim=-1, keepdim=True)
    log_probs = F.log_softmax(small_logits.float().masked_fill(~mask, torch.finfo(torch.float32).min), dim=-1)
    log_probs = torch.where(mask, log_probs, torch.zeros_like(log_probs))
    return F.kl_div(log_probs, target, reduction="batchmean")


def relational_loss(s64: torch.Tensor, s256: torch.Tensor,
                    p_row: torch.Tensor, p_col: torch.Tensor, beta: float = 1.0,
                    alpha_small: float = 0.5, alpha_large: float = 0.5) -> torch.Tensor:
    l_conf = 0.5 * (off_diagonal_kl(s64, p_row) + off_diagonal_kl(s64.t(), p_col))
    loss64 = clip_symmetric_loss(s64) + float(beta) * l_conf
    return float(alpha_small) * loss64 + float(alpha_large) * clip_symmetric_loss(s256)
