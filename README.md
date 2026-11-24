# EvoCast

A factorised mechanism-accessibility model for predicting which currently rare
SARS-CoV-2 RBD mutations will fix within a fixed horizon. EvoCast adds two
signals together after standardisation:

- **mechanism fitness** \(f_{i,a}\): an allele-level score from deep mutational
  scanning (DMS) measurements of ACE2 binding, RBD expression and antibody
  escape, so it is defined even for mutations never observed;
- **evolutionary accessibility** \(a_i\): a site-level empirical-Bayes estimate
  of how readily a site moves, built from the historical non-wild-type mass
  with Beta shrinkage so poorly sampled sites are pulled toward the global mean.

No future frequency, calendar-trend extrapolation or free parameter fitted to
the outcome enters the forecast.

## Repository layout

```
src/evoworld/
  amino.py              amino-acid vocabulary
  tree_data.py          parse a Nextstrain tree into monthly frequencies
  mechanism_fitness.py  DMS-anchored mechanism score
  evocast.py            accessibility estimator and EvoCastModel
  intervention.py       per-antibody escape profiles
experiments/
  29_download_alltime.py   download global and regional open trees
  30_prepare_dms.py        download the DMS table and build escape.csv
  31_build_alltime_panel.py build the monthly panel from the global tree
  48_final_evaluation.py   global rolling-origin blind evaluation
  49_cross_region_evocast.py cross-region validation
  61_final_backtest.py     antibody-cocktail design backtest
configs/config.json       default parameters
tests/test_evocast.py     self-contained unit tests
data/
  processed/alltime_panel.pt      monthly panel (included)
  processed_ref/reference_seq.txt Wuhan RBD reference sequence
  processed_ref/single_dms.csv    single-mutant binding/expression DMS
```

## Installation

Python 3.10 or newer.

```
python -m pip install -r requirements.txt
```

The code depends on PyTorch, NumPy, pandas, scikit-learn and requests, and
runs on CPU or a single GPU.

## Quick start

```python
from evoworld.evocast import accessibility, EvoCastModel

model = EvoCastModel(root, n_sites, n_amino, position_start)
scores = model.score(history)          # (n_sites, n_amino) ranking
acc = accessibility(history, prior_strength=5.0)
```

## Reproducing the results

The shipped `data/processed/alltime_panel.pt` already holds the monthly panel,
so the evaluation does not require re-downloading the trees. The only large
file needed for the mechanism score is `escape.csv`, produced by step 2.

```
# 1. (one-time) fetch the DMS table and build data/processed_ref/escape.csv
python experiments/30_prepare_dms.py

# 2. global blind evaluation (AUC, bootstrap CI, paired significance)
python experiments/48_final_evaluation.py

# 3. independent cross-region validation (needs the regional trees, step 4)
python experiments/49_cross_region_evocast.py

# 4. antibody-cocktail design backtest
python experiments/61_final_backtest.py
```

To rebuild the panel from scratch instead of using the shipped one:

```
python experiments/29_download_alltime.py     # global + regional trees
python experiments/31_build_alltime_panel.py  # writes alltime_panel.pt
```

The blind evaluation freezes every input at the cut and scores mutations that
fixed six months later. All random seeds are fixed.

## Large external files (not stored in git)

| File | Produced by | Upstream source |
|---|---|---|
| `data/raw/ncov_open_*.json` | 29 | `https://data.nextstrain.org/` |
| `data/raw/rbd_variants/escape_data.csv` | 30 | `jbloomlab/SARS2_RBD_Ab_escape_maps` on GitHub |
| `data/processed_ref/escape.csv` | 30 | derived from `escape_data.csv` (first 120 conditions) |

If a host is unreachable, download the same file from the upstream URL and
place it at the listed path; the scripts reuse an existing file instead of
re-downloading.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `position_start` | 331 | first RBD position (region 331-531) |
| `n_amino` | 20 | number of amino acids |
| mechanism weights | 0.4, 0.3, 0.3 | binding, expression, escape weights |
| `prior_strength` | 5.0 | Beta shrinkage strength |
| history window | 12 | months of historical non-consensus mass |
| rare threshold | 0.15 | candidate is rare below this frequency |
| fixation threshold | 0.50 | event counts as fixed above this frequency |
| horizon | 6 | forecast horizon in months |

## Tests

```
python tests/test_evocast.py
```

## Licence

Released under the MIT License. See [LICENSE](LICENSE).
