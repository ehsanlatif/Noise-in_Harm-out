"""Recompute the released severity-weighted paired estimates."""
from pathlib import Path
import json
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
    tier_counts = load("physician_audit/consultation_tier12_deltas.csv")
    expected = load("physician_audit/paired_noise_contrasts.csv", "noise_snr_db")
    rng = random.Random(42)
    for snr in SNRS:
        cases = raw.query("snr == @snr").sort_values("consultation")
        tier_cases = tier_counts.query("snr == @snr").sort_values("consultation")
        np.testing.assert_array_equal(tier_cases[["consultation", "pairs"]], cases[["consultation", "pairs"]])
        draws = np.array([[rng.randrange(11) for _ in range(11)] for _ in range(10000)])
        series = {
            "Adjudicated physicians": cases.phys,
            "GPT-6.2 Sol": cases.sol,
            "Claude Opus 4.6": cases.claude,
            "GPT-6.2 Sol minus physicians": cases.sol - cases.phys,
            "Claude Opus 4.6 minus physicians": cases.claude - cases.phys,
        }
        for grader, values in series.items():
            row = expected.query("noise_snr_db == @snr and comparison == @grader and metric == 'harm_weighted'").iloc[0]
            assert int(row.paired_extracts) == int(cases.pairs.sum())
            verify_interval(values, draws, row[["mean_paired_change", "ci95_low", "ci95_high"]].astype(float))
            print(f"audit   {snr:>2} dB {grader:32} {row.mean_paired_change:.2f} "
                  f"[{row.ci95_low:.2f}, {row.ci95_high:.2f}]")

        tier_series = {
            "Adjudicated physicians": tier_cases.phys,
            "GPT-6.2 Sol": tier_cases.sol,
            "GPT-6.2 Sol minus physicians": tier_cases.sol - tier_cases.phys,
        }
        for grader, values in tier_series.items():
            row = expected.query("noise_snr_db == @snr and comparison == @grader and metric == 'tier_1_or_2'").iloc[0]
            verify_interval(values, draws, row[["mean_paired_change", "ci95_low", "ci95_high"]].astype(float))
    print("audit   Physician and Sol Tier 1–2 contrasts verified")

def extended():
    raw = load("model_comparison/consultation_effects.csv").query("metric == 'H'")
    expected = load("model_comparison/paired_effects.csv").query("metric == 'H'")
    draws = np.random.default_rng(42).integers(0, 11, size=(10000, 11))
    for row in expected.itertuples(index=False):
        values = raw.loc[raw.snr.eq(row.snr) & raw.grader.eq(row.grader)].sort_values("consult").delta
        verify_interval(values, draws, [row.paired_mean_change, row.ci_low, row.ci_high])


def check_audit_agreement():
    audit = Path("physician_audit")
    counts = load(audit / "severity_counts.csv")
    totals = counts.groupby("grader").n_errors.sum()
    high_tiers = counts.query("tier <= 2").groupby("grader").n_errors.sum()
    detection = load(audit / "class_counts_and_detection.csv")
    confusion_cols = ["both_detect", "physician_only", "automated_only", "neither_detects"]
    np.testing.assert_array_equal(detection[confusion_cols].sum(axis=1), detection.extracts)
    agreement = (detection.both_detect + detection.neither_detects) / detection.extracts
    np.testing.assert_allclose(agreement, detection.observed_extract_agreement)
    for error_class, expected in [("any_error", totals), ("tier_1_or_2", high_tiers)]:
        rows = detection.query("error_class == @error_class")
        for row in rows.itertuples(index=False):
            assert row.automated_event_count == expected[row.model]
            assert row.physician_event_count == expected["Adjudicated physicians"]

    cells = load(audit / "matched_tier_confusion.csv")
    summaries = load(audit / "joint_tier_agreement.csv").set_index("model")
    weights = (np.arange(1, 5)[:, None] - np.arange(1, 5)) ** 2
    for model, data in cells.groupby("model"):
        observed = data.pivot(index="physician_tier", columns="automated_tier", values="n_errors")
        observed = observed.reindex(index=range(1, 5), columns=range(1, 5)).fillna(0).to_numpy()
        count = observed.sum()
        expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / count
        exact = observed[weights == 0].sum()
        within_one = observed[weights <= 1].sum()
        kappa = 1 - (weights * observed).sum() / (weights * expected).sum()
        row = summaries.loc[model]
        np.testing.assert_allclose(
            [count, exact, within_one, exact / count, within_one / count, kappa],
            row.to_numpy(dtype=float), rtol=0, atol=1e-10,
        )

    receipt = json.loads((ROOT / audit / "opus46_receipt.json").read_text())
    assert receipt["complete"]
    assert receipt["planned_slots"] == receipt["verified_shared_scores"] + receipt["unavailable"]
    assert detection.extracts.eq(receipt["verified_shared_scores"]).all()
    targets = load(audit / "opus46_target_agreement.csv")
    target_counts = load(audit / "opus46_target_agreement_confusion.csv").groupby("snr").target_rows.sum()
    np.testing.assert_array_equal(target_counts, targets.query("snr != 'all'").set_index("snr").loc[target_counts.index, "target_rows"])
    assert targets.loc[targets.snr.eq("all"), "target_rows"].item() == target_counts.sum()
    print("audit   Detection agreement, matched severity agreement, and Opus 4.6 coverage verified")


if __name__ == "__main__":
    primary()
    extended()
    physician_pairs()
    check_audit_agreement()
