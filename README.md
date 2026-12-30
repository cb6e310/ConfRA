# ConfRA: Confusability-Aware Relational Alignment for EEG–Text Retrieval

Anonymous reproduction repository for **ConfRA** (**Ours (Full)**, the full confusability-aware relational alignment model) and its paired-supervision-only counterpart (**Ours (Pairwise only)**).

Only the main model, its paired-only ablation, the training/evaluation pipeline, and the budget comparison figure are included.

## Method summary

EEG word tokens carry 8-band log-power features ($8 \times 105 = 840$ dimensions per word slot). A band–spatial filter-bank front-end projects EEG into a Transformer encoder, and a two-layer MLP projects both EEG and frozen DistilBERT sentence embeddings into a shared 256d space.

- **ConfRA / Ours (Full)**: shared 256d embedding with a 64d relational prefix and a 256d pairing prefix. On the 64d prefix, off-diagonal confusability distillation matches the renormalized non-diagonal similarity distribution of a frozen teacher ensemble:
  $$\mathcal{L}_{64} = \mathcal{L}_{\text{InfoNCE}}^{64} + \beta\,\mathcal{L}_{\text{conf}}, \qquad \mathcal{L} = 0.5\mathcal{L}_{64} + 0.5\mathcal{L}_{\text{InfoNCE}}^{256}$$
  where $\mathcal{L}_{\text{conf}} = \frac{1}{2}[\mathrm{KL}(P_T^- \,\|\, S_T) + \mathrm{KL}(P_T^{\top -} \,\|\, S_T^\top)]$ masks out diagonal (positive-pair) entries and renormalizes. Four teachers trained on 100% training pairs provide $P_T$ during training and are discarded at inference.
- **Ours (Pairwise only)**: same band–spatial front-end and encoder with a single 64d output head, trained with plain symmetric InfoNCE only (no relational distillation, no teacher).

## Repository layout

```text
confra/                   # Core package (model, losses, datasets, metrics, training engine)
configs/default.json      # Model, training, loss, and relative dataset/cache paths
scripts/                  # Manifest, feature, teacher, student, summary, and plotting scripts
results/reference_summary.json  # Reported reference metrics (20 seeds)
```

## Installation

Python 3.10+ and a CUDA-capable GPU are recommended.

```bash
pip install -r requirements.txt
```

## Data preparation

Download **ZuCo 1.0** and **ZuCo 2.0** from their official distribution pages and place the raw MATLAB folders in any local directory. All generated manifests use relative shard paths and stimulus-disjoint train/validation/test splits (80% / 10% / 10%, split seed 42).

1. Build manifests and resampled EEG shards (128 Hz, 104 EEG channels padded to 128, max 10 s):

```bash
python scripts/prepare_manifest.py --dataset zuco1 --raw-root /path/to/ZuCo1 --output data/zuco1
python scripts/prepare_manifest.py --dataset zuco2 --raw-root /path/to/ZuCo2 --output data/zuco2
```

2. Extract 840d word-level band features and frozen DistilBERT text embeddings (`distilbert-base-uncased`, mean-pooled, max length 58). Pass `--model-dir` pointing to a local `distilbert-base-uncased` checkpoint, or omit it if `models/distilbert-base-uncased` exists; otherwise the script downloads it from Hugging Face on first run.

```bash
python scripts/prepare_features.py --config configs/default.json --model-dir /path/to/distilbert-base-uncased
```

Outputs are written under `cache/` (relative paths in `configs/default.json` can be edited to point to existing caches).

## Reproducing the experiments

Commands below are run from the repository root. Pass `--gpus 0 1 2 3` to run worker subprocesses in parallel across four GPUs (`--gpus 0` is the single-GPU default). Finished runs are cached as JSON and skipped on subsequent invocations.

1. Train the 4 cross-modal teachers on 100% training pairs (seeds `1001–1004`):

```bash
python scripts/train_teachers.py --config configs/default.json --gpus 0 1 2 3
```

2. Train students for both arms over budgets 25% / 50% / 75% / 100% and the 20 paired test seeds (`42–46`, `100–114`):

```bash
python scripts/train_students.py --config configs/default.json \
  --arms pairwise_only full --fractions 0.25 0.5 0.75 1.0 --gpus 0 1 2 3
```

To run only a quick subset, pass e.g. `--fractions 0.25 --seeds 42 43 44 45 46`.

3. Aggregate mean ± SD and paired differences:

```bash
python scripts/summarize.py --metrics-dir outputs/metrics --out outputs/summary.json
```

4. Plot the budget comparison figure (or render directly from the bundled reference summary without retraining):

```bash
python scripts/plot_results.py --summary outputs/summary.json
python scripts/plot_results.py --summary results/reference_summary.json --out-dir outputs/figures_ref
```

## Evaluation protocol and supervision disclosure

- Splits are stimulus-disjoint: a sentence never appears in more than one of train, validation, or test.
- Low-pair training subsets are drawn per seed by permuting training stimulus IDs with `numpy.random.default_rng(seed)`. Each training batch contains one trial per unique stimulus.
- Teachers are frozen and observe **100% of training pairs**, while student hard-pair training follows the stated pair budget; teachers are removed at test time. `Ours (Pairwise only)` uses no teacher.
- Metrics reported here are Full-bank EEG-to-text retrieval (R@1, R@5, MRR) at the 64d capacity on all test trials against all unique test stimuli; 24-way Top-1/5/10 is also recorded in per-run metric files.

## Reference results (20 paired test seeds, 64d Full-bank R@1 / MRR, %)

| Budget | ZuCo 1.0 Ours (Pairwise only) | ZuCo 1.0 Ours (Full) | ZuCo 1.0 Δ R@1 (t) | ZuCo 2.0 Ours (Pairwise only) | ZuCo 2.0 Ours (Full) | ZuCo 2.0 Δ R@1 (t) |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 6.71 ± 1.38 | 10.36 ± 1.28 | +3.65 (10.01) | 10.54 ± 1.37 | 13.39 ± 1.63 | +2.85 (7.24) |
| 50% | 10.03 ± 1.22 | 13.43 ± 1.49 | +3.40 (10.95) | 15.08 ± 1.74 | 17.67 ± 1.50 | +2.59 (6.53) |
| 75% | 11.98 ± 1.38 | 14.67 ± 1.01 | +2.69 (6.52) | 18.30 ± 2.06 | 19.14 ± 2.17 | +0.85 (1.21) |
| 100% | 13.80 ± 1.28 | 15.63 ± 0.89 | +1.83 (5.48) | 19.19 ± 2.18 | 20.05 ± 1.80 | +0.86 (1.11) |

MRR for `Ours (Full)` vs `Ours (Pairwise only)` rises from 23.21 vs 16.61 at 25% to 29.99 vs 27.79 at 100% on ZuCo 1.0 (and 27.93 vs 23.19 to 36.55 vs 35.43 on ZuCo 2.0). Per-seed values are in `results/reference_summary.json`.
