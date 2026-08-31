from __future__ import annotations

import unittest

import pandas as pd
from sklearn.model_selection import train_test_split

from experiments.prepare_cic_bins import _internal_calibration_indices


class CicBinPreparationTests(unittest.TestCase):
    def test_internal_split_matches_calibration_protocol(self) -> None:
        df = pd.DataFrame(
            {
                "Label": ["BENIGN"] * 12 + ["DDoS"] * 6 + ["PortScan"] * 6,
                "Flow Duration": list(range(24)),
            }
        )
        binary_labels = (df["Label"] != "BENIGN").astype(int)
        expected_idx, _ = train_test_split(
            df.index,
            test_size=0.25,
            stratify=binary_labels,
            random_state=123,
        )

        actual_idx = _internal_calibration_indices(
            df,
            validation_size=0.25,
            split_seed=123,
            label_col="auto",
            benign_label="auto",
        )

        self.assertEqual(set(actual_idx), set(expected_idx))

    def test_zero_validation_uses_the_complete_calibration_file(self) -> None:
        df = pd.DataFrame(
            {
                "Label": ["BENIGN", "DDoS"],
                "Flow Duration": [1, 2],
            }
        )

        actual_idx = _internal_calibration_indices(
            df,
            validation_size=0.0,
            split_seed=123,
            label_col="auto",
            benign_label="auto",
        )

        self.assertEqual(list(actual_idx), list(df.index))


if __name__ == "__main__":
    unittest.main()
