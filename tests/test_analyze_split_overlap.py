from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from experiments.analyze_split_overlap import analyze_split_overlap


class SplitOverlapTests(unittest.TestCase):
    def _write_rows(self, path: Path, rows: list[list[str]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerows(rows)

    def test_counts_shared_vectors_without_treating_labels_as_features(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            calibration = Path(temp_dir) / "calibration.csv"
            evaluation = Path(temp_dir) / "evaluation.csv"
            header = ["id", "x", "y", "label"]
            self._write_rows(
                calibration,
                [
                    header,
                    ["1", "a", "1", "0"],
                    ["2", "a", "1", "0"],
                    ["3", "b", "2", "1"],
                    ["4", "c", "3", "0"],
                ],
            )
            self._write_rows(
                evaluation,
                [
                    header,
                    ["5", "a", "1", "0"],
                    ["6", "b", "2", "1"],
                    ["7", "c", "3", "1"],
                    ["8", "d", "4", "0"],
                ],
            )

            summary = analyze_split_overlap(
                calibration_path=calibration,
                evaluation_path=evaluation,
                dataset_name="example",
                drop_columns={"id", "label"},
                label_column="label",
            )

            self.assertEqual(summary.feature_columns, 2)
            self.assertEqual(summary.calibration_rows, 4)
            self.assertEqual(summary.calibration_unique_vectors, 3)
            self.assertEqual(summary.calibration_duplicate_rows, 1)
            self.assertEqual(summary.evaluation_rows, 4)
            self.assertEqual(summary.evaluation_unique_vectors, 4)
            self.assertEqual(summary.shared_unique_vectors, 3)
            self.assertEqual(summary.evaluation_rows_with_shared_vector, 3)
            self.assertAlmostEqual(summary.evaluation_overlap_pct, 75.0)
            self.assertEqual(
                summary.evaluation_rows_with_disjoint_calibration_label,
                1,
            )

    def test_requires_the_declared_label_column(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            calibration = Path(temp_dir) / "calibration.csv"
            evaluation = Path(temp_dir) / "evaluation.csv"
            rows = [["id", "x"], ["1", "a"]]
            self._write_rows(calibration, rows)
            self._write_rows(evaluation, rows)

            with self.assertRaisesRegex(ValueError, "coluna de rotulo"):
                analyze_split_overlap(
                    calibration_path=calibration,
                    evaluation_path=evaluation,
                    dataset_name="example",
                    drop_columns={"id"},
                    label_column="label",
                )


if __name__ == "__main__":
    unittest.main()
