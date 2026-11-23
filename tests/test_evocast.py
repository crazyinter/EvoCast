"""Self-contained tests for the EvoCast accessibility estimator.

Run from the repository root:

    python tests/test_evocast.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evoworld.evocast import accessibility, _z  # noqa: E402


def _panel(n_bins, n_sites, n_amino, variable_sites=()):
    """Build a frequency panel; selected sites carry non-consensus mass."""
    p = np.zeros((n_bins, n_sites, n_amino))
    p[:, :, 0] = 1.0
    for s in variable_sites:
        p[:, s, 0] = 0.5
        p[:, s, 1] = 0.5
    return p


def test_shape():
    hist = _panel(12, 10, 20)
    acc = accessibility(hist)
    assert acc.shape == (10,)
    assert np.all(np.isfinite(acc))


def test_conserved_vs_variable():
    hist = _panel(12, 10, 20, variable_sites=(3, 7))
    acc = accessibility(hist)
    assert acc[3] > acc[0]
    assert acc[7] > acc[0]


def test_shrinkage_pulls_toward_mean():
    hist = _panel(12, 10, 20, variable_sites=(5,))
    strong = accessibility(hist, prior_strength=100.0)
    weak = accessibility(hist, prior_strength=1.0)
    global_mean = acc_mean = accessibility(hist, prior_strength=1000.0).mean()
    # A stronger prior keeps every estimate closer to the global mean.
    assert np.abs(strong - global_mean).max() < np.abs(weak - global_mean).max()


def test_z_standardisation():
    x = np.random.randn(50) * 3 + 7
    z = _z(x)
    assert abs(z.mean()) < 1e-6
    assert abs(z.std() - 1.0) < 1e-3


if __name__ == "__main__":
    tests = [test_shape, test_conserved_vs_variable,
             test_shrinkage_pulls_toward_mean, test_z_standardisation]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print("all tests passed")
