# ConfRA: Confusability-Aware Relational Alignment for EEG–Text Retrieval

Anonymous reproduction repository for **ConfRA** (**Ours (Full)**, confusability-aware relational alignment) and its paired-supervision-only counterpart (**Ours (Pairwise only)**) under **equal teacher–student pairing budgets**.

Only the main model, its paired-only counterpart, the training/evaluation pipeline, and the budget comparison figure are included.

## Method summary

EEG word tokens carry 8-band log-power features ($8 \times 105 = 840$ dimensions per word slot). A band–spatial filter-bank front-end projects EEG into a 4-layer Transformer encoder, and a two-layer MLP projects both EEG and frozen DistilBERT sentence embeddings into a shared output space.

- **Ours (Full)** ($\mathrm{ConfRA}$): shared 256d embedding with a 64d relational prefix and a 256d pairing prefix. On the 64d prefix, off-diagonal confusability distillation matches the renormalized non-diagonal similarity distribution of a frozen peer teacher $T_s$:
  $$\mathcal{L}_{64} = \mathcal{L}_{\text{InfoNCE}}^{64} + \beta\,\mathcal{L}_{\text{conf}}, \qquad \mathcal{L} = 0.5\mathcal{L}_{64} + 0.5\mathcal{L}_{\text{InfoNCE}}^{256}$$
  where $\mathcal{L}_{\text{conf}} = \frac{1}{2}[\mathrm{KL}(P_T^- \,\|\, S_T) + \mathrm{KL}(P_T^{\top -} \,\|\, S_T^\top)]$ masks diagonal (positive-pair) entries and renormalizes. The teacher is discarded at inference.
- **Ours (Pairwise only)**: same band–spatial front-end and encoder with a single 64d output head, trained with plain symmetric InfoNCE only (no relational distillation, no teacher).

## Equal-resource teacher budget

For every budget fraction $f$ and pairing seed $s$:

- Student and teacher use the **exact same training stimulus subset** $S_s(f)$ (size $\mathrm{round}(N_{\text{train}} \cdot f)$), drawn by permuting training stimulus IDs with `numpy.random.default_rng(s)`.
- The peer teacher $T_s$ has the **same band–spatial front-end** as the student, is trained on $S_s(f)$ with pure symmetric InfoNCE (256d nested objective, optimizer seed $s + 50000$), and is frozen before student distillation.
- Student initialization and batch sampling use seed $s$. Teachers never observe stimuli outside $S_s(f)$, so teacher and student hard-pair budgets are strictly equal.
- Peer teachers are trained and cached automatically by `scripts/train_students.py` on first use; no separate teacher-pretraining command is required.

## Repository layout

```text
confra/                   # Core package (model, losses, datasets, metrics, training engine)
configs/default.json      # Model, training, loss, and relative dataset/cache paths
scripts/                  # Manifest, feature, student training, summary, and plotting scripts
results/reference_summary.json  # Reported reference metrics (20 paired seeds)
```

## Installation

Python 3.10+ and a CUDA-capable GPU are recommended.

```bash
pip install -r requirements.txt
```

## Data preparation

Download **ZuCo 1.0** and **ZuCo 2.0** from their official distribution pages. Generated manifests use relative shard paths and stimulus-disjoint train/validation/test splits (80% / 10% / 10%, split seed 42).

```bash
python scripts/prepare_manifest.py --dataset zuco1 --raw-root /path/to/ZuCo1 --output data/zuco1
python scripts/prepare_manifest.py --dataset zuco2 --raw-root /path/to/ZuCo2 --output data/zuco2
python scripts/prepare_features.py --config configs/default.json --model-dir /path/to/distilbert-base-uncased
```

`prepare_features.py` extracts 840d word-level band features and frozen DistilBERT text embeddings (`distilbert-base-uncased`, mean-pooled, max length 58). If `--model-dir` is omitted and `models/distilbert-base-uncased` does not exist locally, it downloads from Hugging Face on first run.

## Reproducing the results

Run from the repository root. Pass `--gpus 0 1 2 3` for multi-GPU worker subprocesses (`--gpus 0` is the default). Completed runs and peer teachers are cached and skipped on subsequent invocations.

1. Train both arms across 25% / 50% / 75% / 100% budgets and the 20 paired test seeds (`42–46`, `100–114`) (peer teachers for `full` are trained automatically):

```bash
python scripts/train_students.py --config configs/default.json \
  --arms pairwise_only full --fractions 0.25 0.5 0.75 1.0 --gpus 0 1 2 3
```

For a smaller run pass e.g. `--fractions 0.25 --seeds 42 43 44 45 46` and matching flags in step 2.

2. Aggregate mean ± SD and paired differences:

```bash
python scripts/summarize.py --metrics-dir outputs/metrics --out outputs/summary.json
```

3. Plot the budget comparison figure (or render from the bundled reference summary directly):

```bash
python scripts/plot_results.py --summary outputs/summary.json
python scripts/plot_results.py --summary results/reference_summary.json --out-dir outputs/figures_ref
```

## Evaluation protocol

- Splits are stimulus-disjoint: a sentence never appears in more than one of train, validation, or test.
- Metrics are Full-bank EEG-to-text retrieval (R@1, R@5, MRR) at the 64d capacity on all test trials against all unique test stimuli; fixed 24-way Top-1/5/10 is also recorded in per-run metric files.
- Model selection uses validation R@1 (mean of 64d and 256d validation R@1 for 256d models; equivalent to 64d validation R@1 for the 64d model), evaluated every 50 steps over 1600 total training steps.

## Reference results (equal teacher–student budget, 20 paired test seeds, 64d Full-bank R@1, %)

| Budget | ZuCo 1.0 Ours (Pairwise only) | ZuCo 1.0 Ours (Full) | ZuCo 1.0 Δ R@1 (t) | ZuCo 2.0 Ours (Pairwise only) | ZuCo 2.0 Ours (Full) | ZuCo 2.0 Δ R@1 (t) |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 6.71 ± 1.38 | 8.10 ± 1.25 | +1.38 (4.88) | 10.54 ± 1.37 | 11.90 ± 2.13 | +1.36 (3.09) |
| 50% | 10.03 ± 1.22 | 11.60 ± 1.25 | +1.56 (5.59) | 15.08 ± 1.74 | 15.90 ± 1.72 | +0.81 (1.86) |
| 75% | 11.98 ± 1.38 | 13.44 ± 1.19 | +1.45 (3.27) | 18.30 ± 2.06 | 19.23 ± 2.28 | +0.93 (1.66) |
| 100% | 13.80 ± 1.28 | 15.40 ± 1.07 | +1.60 (5.11) | 19.19 ± 2.18 | 19.95 ± 1.93 | +0.76 (1.12) |

All eight R@1 deltas are positive, and MRR also improves in all eight settings (`Ours (Full)` minus `Ours (Pairwise only)`): +2.28 / +1.94 / +1.63 / +1.78 on ZuCo 1.0 and +1.68 / +1.37 / +1.48 / +1.12 on ZuCo 2.0. Per-seed values are in `results/reference_summary.json`.
