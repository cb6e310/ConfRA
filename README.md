# ConfRA: Confusability-Aware Relational Alignment for EEG–Text Retrieval

Anonymous reproduction repository for **ConfRA** (**Ours (Full)**, confusability-aware relational alignment) and its paired-supervision-only counterpart (**Ours (Pairwise only)**) under **equal teacher–student pairing budgets**.

Only the main model, its paired-only counterpart, the training/evaluation pipeline, and the budget comparison figure are included.

## Method summary

EEG word tokens carry 8-band log-power features ($8 \times 105 = 840$ dimensions per word slot). A band–spatial filter-bank front-end projects EEG into a 4-layer Transformer encoder, and a two-layer MLP projects both EEG and frozen DistilBERT sentence embeddings into a shared output space.

- **Ours (Full)** ($\mathrm{ConfRA}$): shared 256d embedding with a 64d relational prefix and a 256d pairing prefix. On the 64d prefix, off-diagonal confusability distillation matches the renormalized non-diagonal similarity distribution of a frozen teacher ensemble:
  $$\mathcal{L}_{64} = \mathcal{L}_{\text{InfoNCE}}^{64} + \beta\,\mathcal{L}_{\text{conf}}, \qquad \mathcal{L} = 0.5\mathcal{L}_{64} + 0.5\mathcal{L}_{\text{InfoNCE}}^{256}$$
  where $\mathcal{L}_{\text{conf}} = \frac{1}{2}[\mathrm{KL}(P_T^- \,\|\, S_T) + \mathrm{KL}(P_T^{\top -} \,\|\, S_T^\top)]$ masks diagonal (positive-pair) entries and renormalizes. Teachers are discarded at inference.
- **Ours (Pairwise only)**: same band–spatial front-end and encoder with a single 64d output head, trained with plain symmetric InfoNCE only (no relational distillation, no teacher).

## Equal-resource teacher budget

For every budget fraction $f$ and pairing seed $s$:

- Student and all $K=4$ teachers use the **exact same training stimulus subset** $S_s(f)$ (size $\mathrm{round}(N_{\text{train}} \cdot f)$), drawn by permuting training stimulus IDs with `numpy.random.default_rng(s)`.
- Each teacher $T_{s,k}$ ($k=0,\dots,3$) has the **same band–spatial front-end** as the student and is trained on $S_s(f)$ with pure symmetric InfoNCE (optimizer seed $s + 50000 + 10000k$), then frozen.
- During student training the four teacher probability distributions are averaged ($P_T = \frac{1}{4}\sum_k P_{T_k}$), matching the standard ensemble form of `Ours (Full)`. Teachers are discarded at inference, so inference compute is identical to `Ours (Pairwise only)`.
- Student initialization and batch sampling use seed $s$. Teachers never observe stimuli outside $S_s(f)$, so **teacher and student pairing-data budgets are strictly equal** (ensemble training cost scales with $K=4$, inference cost does not).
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

1. Train both arms across 25% / 50% / 75% / 100% budgets and the 20 paired test seeds (`42–46`, `100–114`) (the $K=4$ peer teachers for `full` are trained automatically):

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
- In the generated figure, left panels show 64d Full-bank R@1 (mean ± SD over 20 seeds) and right panels show per-seed relative R@1 gain (`(Ours (Full) − Ours (Pairwise only)) / Ours (Pairwise only) × 100%`, mean ± paired 95% CI).

## Reference results (equal teacher–student budget, K=4 peer ensemble, 20 paired test seeds, 64d Full-bank R@1, %)

| Budget | ZuCo 1.0 Ours (Pairwise only) | ZuCo 1.0 Ours (Full) | ZuCo 1.0 Δ R@1 (t) | ZuCo 2.0 Ours (Pairwise only) | ZuCo 2.0 Ours (Full) | ZuCo 2.0 Δ R@1 (t) |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 6.71 ± 1.38 | 8.55 ± 1.15 | +1.84 (5.55) | 10.54 ± 1.37 | 12.41 ± 1.67 | +1.88 (5.72) |
| 50% | 10.03 ± 1.22 | 11.55 ± 1.48 | +1.52 (4.41) | 15.08 ± 1.74 | 16.69 ± 1.92 | +1.61 (3.25) |
| 75% | 11.98 ± 1.38 | 14.01 ± 0.88 | +2.03 (5.19) | 18.30 ± 2.06 | 19.53 ± 1.99 | +1.23 (2.48) |
| 100% | 13.80 ± 1.28 | 15.75 ± 0.89 | +1.95 (6.01) | 19.19 ± 2.18 | 20.25 ± 1.45 | +1.05 (1.57) |

All eight R@1 deltas are positive (six of eight reach $p<0.05$ at $n=20$, $|t|\ge 3.25$), and MRR also improves in all eight settings (`Ours (Full)` minus `Ours (Pairwise only)`): +2.92 / +2.37 / +2.42 / +2.04 on ZuCo 1.0 and +2.62 / +2.08 / +1.82 / +1.43 on ZuCo 2.0. Per-seed values are in `results/reference_summary.json`.
