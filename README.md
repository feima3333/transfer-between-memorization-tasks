# Localizing Transfer Between Memorization Tasks

Reproduction code for the paper **["Localizing Transfer Between Memorization Tasks"](https://arxiv.org/abs/2610.00771)** (Yimiao Yu and Florentin Guth). In this paper, we investigate transfer learning under memorization. This enables us to generate many synthetic tasks like image classification with random labels or random pixels. We identify **equivalent transfer**, where one additional pre-training epoch acts approximately like one fine-tuning epoch, and **non-equivalent transfer**, where pre-training on a severely mismatched data distribution, for a short period, can be even more **efficient** than directly training on the downstream task. We also decompose and localize the transfer effect into two separate effects: a **"trivial"** magnitude-driven transfer (in the last layer) and a **"non-trivial"** structure-driven transfer (in the other layers), which can be partially attributed to the weight covariance.

 
The whole paper — **10 figures + 1 table** — regenerates from this repo with no path edits.

---

## Installation

```bash
pip install -r requirements.txt
```
Tested with **torch 2.9.1 + CUDA 12.6** (Python 3.11); CPU-only also works (training is just slower).
For a CUDA-matched wheel, follow the selector at <https://pytorch.org>.

## Data

CIFAR-10 is downloaded automatically by torchvision into `data/` on first run — no manual step.

> The default source (`www.cs.toronto.edu`) can be slow (~150 KB/s on some networks). If so, download
> `cifar-10-python.tar.gz` once (e.g. from a HuggingFace mirror) and drop it in `data/`; torchvision
> will verify and skip the download.

## Quick start

Everything reads paths from `common/config.py` (relative by default). Figures read the small
`metrics.json` files committed under `figure_data/`, so **you can regenerate every figure without
retraining**:

```bash
# figures -> outputs/*.png   (each notebook is self-contained; a few minutes each, they fit sigmoids)
jupyter nbconvert --to notebook --execute --inplace figures/fig1_t0_definition.ipynb
#   ... likewise fig2..fig5, figA1..figA5

# Table 1 -> printed DataFrame (FC norm growth x23.7 / x14.4)
python tables/norm_growth.py
```

To reproduce the training runs themselves, see **[Reproducing from scratch](#reproducing-from-scratch)**.

## Repository structure

```
common/      shared modules — config (paths), model, data, fit_t0, alignment, svd_ops, checkpoints, engine
train/       train.py (upstream / downstream / split) + surgery_*.py (weight surgery) + drivers/
figures/     one notebook per paper figure (figN_*.ipynb), outputs cleared
tables/      norm_growth.py (Table 1)
figure_data/ committed metrics.json + cache CSVs the figures read (a few MB)
checkpoints/ model weights (*.pth) only — gitignored, local (donor trajectories on the Release)
outputs/     figures land here (gitignored)
data/        CIFAR-10 (gitignored, auto-downloaded)
```

## The 10 figures and 1 table

| Paper item | Entry point | Reads |
|---|---|---|
| Fig 1 — t0 definition | `figures/fig1_t0_definition.ipynb` | randlabel donor metrics |
| Fig 2 — linear transfer (3 panels) | `figures/fig2_linear_transfer.ipynb` | upstream-seed sweep + split sweep + finegrained |
| Fig 3 — resampling | `figures/fig3_resampling.ipynb` | label/pixel resampling |
| Fig 4 — weight ablation | `figures/fig4_weight_ablation.ipynb` | init-reset knockouts + rescale |
| Fig 5 — SVD surgery + alignment | `figures/fig5_svd_alignment.ipynb` | conv-only / keep S&V / keep U |
| Fig 6 — ablation + alignment | `figures/figA1_weight_ablation_aligned.ipynb` | + Procrustes-aligned overlay |
| Fig 7 — ablation (random pixel) | `figures/figA2_weight_ablation_randpixel.ipynb` | random-pixel upstream |
| Fig 8 — ablation, fresh reset | `figures/figA3_weight_ablation_fresh.ipynb` | fresh-reset knockouts + rescale |
| Fig 9 — ablation, fresh reset (random pixel) | `figures/figA4_weight_ablation_randpixel_fresh.ipynb` | random-pixel upstream |
| Fig 10 — SVD surgery, fresh reset, 3 seeds | `figures/figA5_svd_alignment_multiseed.ipynb` | mean and min–max over 3 draws |
| Table 1 — Frobenius norm growth | `tables/norm_growth.py` | donor checkpoints |

### Figure 5 and arXiv v1

In Fig 5, everything that is reset goes back to the upstream network's original (epoch 0)
initialization. In arXiv v1 the SVD factors were reset this way, but the FC layer was reset to a fresh
draw. The runs here (`figure_data/surgery_svd_init_reset_labelseed42/`) reset the FC layer to its
original initialization too. The conclusions are the same.
They also use a newer PyTorch (2.14.1 instead of 2.5.1), so single points can differ by more than the
reset alone explains.

The v1 runs are kept: conv only in `surgery_svd_t0_labelseed42/<donor>/knockout_GF`, the two SVD lines
in `surgery_svd_fcbn_reset_labelseed42/`. `surgery_svd.py --fcbn-reset fresh` runs that variant.

## Reproducing from scratch

### Optional: upstream checkpoints (from the Release)

Only needed for **Table 1** (`norm_growth.py` reads the donor weights) or to **retrain
downstream / surgery** (they warm-start from a donor epoch). **Just viewing the figures needs
nothing here** — they render from `figure_data/`.

Download `upstream_checkpoints.zip` from the [Releases page](../../releases) and unzip it into
the repo root — the archive contains a `checkpoints/` folder, so the weights land at
`checkpoints/upstream_*/checkpoints/` automatically (no manual folder creation):

```bash
# after downloading the zip into the repo root
unzip upstream_checkpoints.zip                                  # Linux / macOS
# Windows PowerShell:  Expand-Archive upstream_checkpoints.zip -DestinationPath .
```

Every seed the paper uses is an explicit flag defaulting to the paper's value.

```bash
# upstream donors (Fig1, Table1, and the start of every downstream curve)
python train/train.py --stage upstream --task randlabel --seed 21 --label-seed 21
python train/train.py --stage upstream --task randpixel --seed 21 --label-seed 21 --data-seed 2026

# downstream fine-tune, warm-started from an upstream epoch
python train/train.py --stage downstream --task randlabel --label-seed 42 \
    --warmstart checkpoints/upstream_randlabel_seed21_labelseed21/checkpoints/epoch0040.pth

# Fig 2 panels via drivers (each loops seeds/epochs; grouped run naming under figure_data/)
python train/drivers/fig2a_upstream_sweep.py   # Fig 2a: upstream label seeds 21/7/33/55
python train/drivers/fig2b_split.py            # Fig 2b: split seeds 37/11/29/53
python train/drivers/fig2c_finegrained.py      # Fig 2c: randpixel donor, every epoch 0-18

# weight surgery: e.g.
python train/surgery_initreset.py --donor randlabel --condition keep_conv
python train/surgery_svd.py       --donor randlabel --condition reset_sv_svinit_aligned
```

**Seeds used** (all in the paper's config):
- upstream: `seed 21`, `label_seed 21`, random-pixel `data_seed 2026`
- downstream / surgery: `seed 21`, `label_seed 42`
- Fig 2a upstream label-seed sweep: `{21, 7, 33, 55}`
- Fig 2b split seeds: `{37, 11, 29, 53}` (D1 fixed at 35 epochs)
- fresh reset draws: `12345` (Figs 8, 9), `{12345, 54321, 99999}` (Fig 10)

## Reproducibility notes


- **Committed metrics, not weights.** The `metrics.json` files (+ cache CSVs) the figures read live
  in `figure_data/` and are committed (a few MB of JSON); the model weights (`*.pth`, ~30 GB total)
  stay in `checkpoints/`, gitignored. Upstream donor checkpoints are on the GitHub Release for anyone
  who wants to skip upstream training.
- **Cross-machine noise.** A re-trained run lands on a batch order one permutation off the published
  one (data order is the only source of variation — no augmentation, fixed lr). Trends are unaffected;
  an individual t0 moves by ~1 epoch, and Table 1's ratios by a few percent (e.g. FC ×24.3 vs the
  paper's ×23.7). This is expected — the figures are about trends, and the noise floor is quoted where it
  matters.

## Citation

```bibtex
@article{yu2026localizing,
  title   = {Localizing Transfer Between Memorization Tasks},
  author  = {Yu, Yimiao and Guth, Florentin},
  journal = {arXiv preprint arXiv:2610.00771},
  year    = {2026}
}
```

## License

MIT — see [LICENSE](LICENSE).
