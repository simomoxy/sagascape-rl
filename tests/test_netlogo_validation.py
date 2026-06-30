"""Strict tick-1 validation against NetLogo SAGAscape.

Skipped unless the original SAGAscape data is present under ``Sagascape/data/``
(it is not bundled; see ``data/README.md``). Population, clay, and wood must
match NetLogo to within measurement precision; food is allowed a wider band
because the two implementations draw independent per-community population
samples (documented in the paper supplement).
"""
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

_HAS_DATA = os.path.exists(os.path.join(_ROOT, "Sagascape", "data", "Altitude.asc"))
pytestmark = pytest.mark.skipif(
    not _HAS_DATA, reason="SAGAscape data not present under Sagascape/data/ (see data/README.md)"
)


def test_netlogo_tick1_aggregates():
    from validation.netlogo_validation import run_tick1_validation, NETLOGO_REFERENCE

    jax_vals = run_tick1_validation()

    def rel(metric):
        return abs(jax_vals[metric] - NETLOGO_REFERENCE[metric]) / abs(NETLOGO_REFERENCE[metric])

    assert rel("population") < 0.001   # population is matched to NetLogo's total
    assert rel("clay") < 0.01          # supply-limited; matches to <1%
    assert rel("wood") < 0.02          # matches to <1% in practice
    assert rel("food") < 0.30          # food diverges (independent population sampling)
