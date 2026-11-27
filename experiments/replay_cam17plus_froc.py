"""Recompute the published paired FROC and its interval from lesion scores using NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def weighted_sensitivity(cases, weights):
    # Accepting a lesion's best observed score also accepts every tied false peak.
    owners = np.repeat(np.arange(len(cases)), [len(r["tp"]) for r in cases])
    scores = np.array([np.nan if s is None else s for r in cases for s in r["tp"]])
    false_above = []
    for case in cases:
        fp = np.sort(case["fp"])
        false_above.append(len(fp) - np.searchsorted(fp, scores, side="left"))
    rates = np.array([.25, .5, 1., 2., 4., 8.])
    curves = []
    for start in range(0, len(weights), 256):
        w = weights[start:start + 256]
        counts = w @ np.asarray(false_above)
        lesion_weights = w[:, owners]
        denominator = lesion_weights.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            curves.append(np.column_stack([
                (lesion_weights * np.isfinite(scores) *
                 (counts <= rate * w.sum(1)[:, None])).sum(1) / denominator for rate in rates]))
    return np.vstack(curves)


def replay(folder):
    with (folder / "cohort.csv").open() as stream:
        ids = [r["challenge_group"] for r in csv.DictReader(stream)]
    groups, inverse = np.unique(ids, return_inverse=True)
    rng = np.random.default_rng(20261120)
    resamples = rng.multinomial(len(groups), [1 / len(groups)] * len(groups), size=10000)
    weights = np.vstack([np.ones(len(ids)), resamples[:, inverse]])
    cases = json.loads((folder / "matches.json").read_text())
    with (folder / "froc_curves.csv").open() as stream:
        reference = list(csv.DictReader(stream))
    results = {}
    for policy in ("refreshed", "coarse"):
        if len(cases[policy]) != len(ids):
            raise ValueError("Slide count mismatch")
        curve = weighted_sensitivity(cases[policy], weights)
        expected = [float(r["sensitivity"]) for r in reference if r["policy"] == policy]
        np.testing.assert_allclose(curve[0], expected, atol=1e-7)
        results[policy] = curve.mean(1)
    diff = results["refreshed"] - results["coarse"]
    actual = [diff[0], *np.nanquantile(diff[1:], [.025, .975])]
    with (folder / "paired.csv").open() as stream:
        primary = next(r for r in csv.DictReader(stream) if r["metric"] == "lesion_froc")
    np.testing.assert_allclose(actual, [float(primary[k]) for k in ("delta", "lower95", "upper95")], atol=2e-7)
    print(f"PMF {results['refreshed'][0]:.6f}, direct {results['coarse'][0]:.6f}, "
          f"paired difference {actual[0]:+.6f} (95% interval {actual[1]:+.6f}, {actual[2]:+.6f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    replay(parser.parse_args().results)
