from __future__ import annotations

import unittest

from dca.signals import (
    CIC_SIGNAL_FEATURES,
    UNSW_SIGNAL_FEATURES,
    extract_signals_row,
)


def _stats(features: tuple[str, ...], minimum: float, maximum: float) -> dict[str, float]:
    stats: dict[str, float] = {}
    for feature in features:
        stats[f"{feature}_min"] = minimum
        stats[f"{feature}_max"] = maximum
    return stats


class UnswSignalFormulaTests(unittest.TestCase):
    def test_final_signal_formulas(self) -> None:
        row = {feature: 5.0 for feature in UNSW_SIGNAL_FEATURES}
        row.update(
            {
                "ct_flw_http_mthd": 1,
                "is_ftp_login": 1,
                "ct_ftp_cmd": 1,
                "state": "CON",
            }
        )

        signals = extract_signals_row(row, _stats(UNSW_SIGNAL_FEATURES, 0.0, 10.0))

        self.assertAlmostEqual(signals["pamp"], 0.8)
        self.assertAlmostEqual(signals["danger"], 0.5)
        self.assertAlmostEqual(signals["safe"], 0.6)

    def test_normalized_values_are_clipped_to_unit_interval(self) -> None:
        row = {feature: 20.0 for feature in UNSW_SIGNAL_FEATURES}
        row["state"] = "OTHER"

        signals = extract_signals_row(row, _stats(UNSW_SIGNAL_FEATURES, 0.0, 10.0))

        self.assertAlmostEqual(signals["pamp"], 0.0)
        self.assertAlmostEqual(signals["danger"], 1.0)
        self.assertAlmostEqual(signals["safe"], 0.7)

    def test_invalid_numeric_component_is_zeroed_before_mean(self) -> None:
        row = {"rate": float("inf"), "sload": 5.0}
        stats = {
            "rate_min": 0.0,
            "rate_max": 10.0,
            "sload_min": 0.0,
            "sload_max": 10.0,
        }

        signals = extract_signals_row(row, stats)

        self.assertAlmostEqual(signals["danger"], 0.25)


class CicSignalFormulaTests(unittest.TestCase):
    def test_final_log_normalized_signal_formulas(self) -> None:
        row = {feature: 1.0 for feature in CIC_SIGNAL_FEATURES}
        row.update({"Flow Duration": 1.0, "PSH Flag Count": 1})

        signals = extract_signals_row(row, _stats(CIC_SIGNAL_FEATURES, 0.0, 3.0))

        self.assertAlmostEqual(signals["pamp"], 1.0)
        self.assertAlmostEqual(signals["danger"], 0.5)
        self.assertAlmostEqual(signals["safe"], 0.5)


if __name__ == "__main__":
    unittest.main()
