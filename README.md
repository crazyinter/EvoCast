# EvoCast

A factorised mechanism-accessibility model for prospective prediction of viral
fixation. EvoCast combines an allele-level mechanism score from deep mutational
scanning (DMS) measurements of receptor binding, expression and antibody escape
with a site-level evolutionary accessibility estimated by empirical-Bayes
shrinkage. It ranks which currently rare mutations are likely to fix within a
fixed horizon, and the same differentiable machinery supports inversion of
polyclonal sera and design of antibody cocktails.

## Repository layout

```
src/evoworld/   reusable package: mechanism, accessibility, EvoCast,
                mechanism-environment filter, baselines, tree/structure parsing
experiments/    numbered scripts 01-61; run in order to reproduce every
                table and figure, plus md2docx.py for Word conversion
configs/        default configuration
tests/          self-contained tests
data/
  processed/      monthly panel and zero-shot tables (small, included)
  processed_ref/  small reference tables (single DMS, neutralization, graph)
  raw/rbd_single/ small single-mutation DMS source
  structures/     RBD structure (PDB)
results/
  tables/         CSV tables reported in the manuscript
  figures/        publication figures
latex/          Bioinformatics LaTeX sources (main + supplementary)
```

## Installation

Python 3.10 or newer.

```
python -m pip install -r requirements.txt
```

The core forecast uses PyTorch, NumPy, pandas, scikit-learn, scipy and
Biopython and runs on CPU or a single GPU. The optional protein language model
step additionally needs `transformers`; ESM-2 weights can be obtained through
a mirror by setting `HF_ENDPOINT` when the default endpoint is unreachable.

## Quick start

```python
from evoworld.evocast import accessibility, EvoCastModel
acc = accessibility(history, prior_strength=5)
model = EvoCastModel(root, n_sites, n_amino, position_start)
scores = model.score(history)            # (n_sites, n_amino) ranking
```

The score is deterministic: no future frequency, calendar value or
outcome-fitted parameter is used.

## Large data files

The included `data/processed` panel is sufficient to run EvoCast and reproduce
the main results. The large raw files are kept out of git and re-downloaded
from open sources:

- Open Nextstrain trees: run `experiments/29_download_alltime.py`, which fetches
  the all-time tree from `data.nextstrain.org` into `data/raw/`.
- Regional and influenza trees, the large single-antibody escape table
  (`data/processed_ref/escape.csv`, about 32 MB) and the variant DMS library
  (`data/raw/rbd_variants/`, about 70 MB) are obtained from the same open
  repositories; the relevant URLs are listed in the numbered scripts.

## Reproducing the manuscript

Run the numbered scripts in order. Key steps: panel construction (29, 31),
mechanism and EVEscape-style baseline (36, 40, 43), feature and ablation
analysis (44, 45), EvoCast and the independent blind evaluation (46, 48),
cross-region evaluation (49), ESM-2 zero-shot scores (54-56), and the frozen
design backtest (57-61). The independent test set freezes all inputs at
end-2022 and evaluates on mutations that fixed in 2023-2026. Random seeds are
fixed.

## Optional parameters

| Parameter | Default | Meaning |
|---|---|---|
| `position_start` | 331 | first RBD position (region 331-531) |
| `n_amino` | 20 | number of amino acids |
| `accessibility_window` | 12 | months of historical non-consensus mass |
| `prior_strength` | 5 | Beta shrinkage strength |
| `rare_threshold` | 0.15 | candidate is rare below this frequency |
| `fixation_threshold` | 0.50 | event is fixed above this frequency |
| `horizon` | 6 | forecast horizon in months |
| mechanism weights | 1/3 each | binding, expression, escape weights |

## Tests

```
python tests/test_evocast.py
```

## Licence

Released under the MIT License. See [LICENSE](LICENSE).
