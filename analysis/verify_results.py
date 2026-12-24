"""Recompute the released severity-weighted paired estimates."""
from pathlib import Path
import random

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SNRS = ("13", "8", "-2")


def load(path, snr="snr"):
    return pd.read_csv(ROOT / path, dtype={snr: str})


def verify_interval(values, draws, reported):
    values = np.asarray(values, dtype=float)
    assert len(values) == 11
    actual = [values.mean(), *np.quantile(values[draws].mean(axis=1), [0.025, 0.975])]
    np.testing.assert_allclose(actual, reported, rtol=0, atol=1e-10)


def primary():
    raw = load("paired_results/consultation_effects.csv").query("metric == 'H'")
    expected = load("paired_results/paired_effects.csv").query("view == 'primary' and metric == 'H'")
    draws = np.random.default_rng(42).integers(0, 11, size=(10000, 11))
    for snr in SNRS:
        cases = raw.query("snr == @snr").pivot(index="consult", columns="scorer", values="delta").sort_index()
        cases["sol_minus_legacy"] = cases.sol - cases.legacy
        for name in ("sol", "legacy", "sol_minus_legacy"):
            row = expected.query("snr == @snr and scorer == @name").iloc[0]
            verify_interval(cases[name], draws, row[["delta", "ci_low", "ci_high"]].astype(float))
            print(f"primary {snr:>2} dB {name:16} {row.delta:.2f} [{row.ci_low:.2f}, {row.ci_high:.2f}]")


def physician_pairs():
    raw = load("physician_audit/consultation_H_deltas.csv")
    expected = load("physician_audit/paired_noise_contrasts.csv", "noise_snr_db").query("metric == 'harm_weighted'")
    rng = random.Random(42)
    for snr in SNRS:
        cases = raw.query("snr == @snr").sort_values("consultation")
        draws = np.array([[rng.randrange(11) for _ in range(11)] for _ in range(10000)])
        series = {"Adjudicated physicians": cases.phys, "GPT-6.2 Sol": cases.sol,
                  "GPT-6.2 Sol minus physicians": cases.sol - cases.phys}
        for grader, values in series.items():
            row = expected.query("noise_snr_db == @snr and comparison == @grader").iloc[0]
            assert int(row.paired_extracts) == int(cases.pairs.sum())
            verify_interval(values, draws, row[["mean_paired_change", "ci95_low", "ci95_high"]].astype(float))
            print(f"audit   {snr:>2} dB {grader:32} {row.mean_paired_change:.2f} "
                  f"[{row.ci95_low:.2f}, {row.ci95_high:.2f}]")



def extended():
    raw = load("model_comparison/consultation_effects.csv").query("metric == 'H'")
    expected = load("model_comparison/paired_effects.csv").query("metric == 'H'")
    draws = np.random.default_rng(42).integers(0, 11, size=(10000, 11))
    for row in expected.itertuples(index=False):
        values = raw.loc[raw.snr.eq(row.snr) & raw.grader.eq(row.grader)].sort_values("consult").delta
        verify_interval(values, draws, [row.paired_mean_change, row.ci_low, row.ci_high])


def check_receipts():
    tier = load("physician_audit/severity_counts.csv").groupby("grader").n_errors.sum()
    assert tier.to_dict() == {"Adjudicated physicians": 408, "GPT-6.2 Sol": 1051}


if __name__ == "__main__":
    primary()
    extended()
    physician_pairs()
    check_receipts()
