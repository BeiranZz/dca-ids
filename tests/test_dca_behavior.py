from __future__ import annotations

import unittest
from unittest.mock import patch

import pandas as pd

from dca.core import DCA, DendriticCell, SignalWeights
from dca.pipeline import (
    DCA_STATE_ATTACK,
    DCA_STATE_INCONCLUSIVE,
    classify_mcav,
    run_dca_pipeline,
    state_to_binary_prediction,
)


class DcaCoreTests(unittest.TestCase):
    def test_random_k_selects_unique_cells_reproducibly(self) -> None:
        first = DCA(n_cells=10, seed=42, cells_per_antigen=5)
        second = DCA(n_cells=10, seed=42, cells_per_antigen=5)

        first_indices = [first.cells.index(cell) for cell in first._select_cells()]
        second_indices = [second.cells.index(cell) for cell in second._select_cells()]

        self.assertEqual(first_indices, second_indices)
        self.assertEqual(len(first_indices), 5)
        self.assertEqual(len(set(first_indices)), 5)

    def test_migration_resets_cycle_but_keeps_threshold_and_telemetry(self) -> None:
        cell = DendriticCell(
            limiar=0.5,
            weights=SignalWeights(),
            collect_diagnostics=True,
        )

        context, antigens = cell.process(
            {"pamp": 1.0, "danger": 0.0, "safe": 0.0}, "a"
        )

        self.assertEqual(context, "mature")
        self.assertEqual(antigens, ["a"])
        self.assertEqual(cell.limiar, 0.5)
        self.assertEqual(cell.csm, 0.0)
        self.assertEqual(cell.k, 0.0)
        self.assertEqual(cell.antigens, [])
        self.assertEqual(cell.assignment_count, 1)
        self.assertEqual(cell.migration_count, 1)
        self.assertEqual(cell.completed_cycle_sizes, [1])

    def test_pending_cells_are_not_forced_to_migrate(self) -> None:
        dca = DCA(
            n_cells=1,
            limiar_mean=10.0,
            limiar_std=0.0,
            seed=42,
            cells_per_antigen=1,
            collect_diagnostics=True,
        )
        dca.feed({"pamp": 0.1, "danger": 0.0, "safe": 0.0}, "a")

        diagnostics = dca.diagnostics()
        self.assertEqual(dca.presentation_count_for("a"), 0)
        self.assertEqual(diagnostics["cell_migrations_total"], 0)
        self.assertEqual(diagnostics["cells_with_pending_antigens"], 1)
        self.assertEqual(diagnostics["pending_antigen_occurrences"], 1)

    def test_mcav_is_mature_presentations_over_total_presentations(self) -> None:
        dca = DCA(
            n_cells=1,
            limiar_mean=0.1,
            limiar_std=0.0,
            seed=42,
            cells_per_antigen=1,
        )

        dca.feed({"pamp": 1.0, "danger": 0.0, "safe": 0.0}, "a")
        dca.feed({"pamp": 0.0, "danger": 0.0, "safe": 1.0}, "a")

        self.assertEqual(dca.presentation_count_for("a"), 2)
        self.assertAlmostEqual(dca.mcav_for("a"), 0.5)
        self.assertEqual(dca.compute_mcav(), {"a": 0.5})


class DcaPipelineTests(unittest.TestCase):
    @staticmethod
    def _signals(row: pd.Series, _stats: object) -> dict[str, float]:
        return {
            "pamp": float(row["pamp"]),
            "danger": float(row["danger"]),
            "safe": float(row["safe"]),
        }

    def test_inconclusive_means_no_binary_alert(self) -> None:
        state = classify_mcav(1.0, presentations=0, threshold=0.6)
        self.assertEqual(state, DCA_STATE_INCONCLUSIVE)
        self.assertEqual(state_to_binary_prediction(state), 0)

    def test_incremental_pipeline_does_not_reclassify_past_flow(self) -> None:
        frame = pd.DataFrame(
            {
                "antigen_id": ["a", "a"],
                "pamp": [0.4, 1.0],
                "danger": [0.0, 0.0],
                "safe": [0.0, 0.0],
            }
        )

        with patch("dca.pipeline.extract_signals_row", side_effect=self._signals):
            result = run_dca_pipeline(
                frame.copy(),
                antigen_col="antigen_id",
                stats={},
                n_cells=1,
                limiar_mean=1.1,
                limiar_std=0.0,
                seed=42,
                cells_per_antigen=1,
                mcav_threshold=0.6,
            )

        self.assertEqual(result.loc[0, "dca_state"], DCA_STATE_INCONCLUSIVE)
        self.assertEqual(result.loc[0, "dca_pred"], 0)
        self.assertEqual(result.loc[1, "dca_state"], DCA_STATE_ATTACK)
        self.assertEqual(result.loc[1, "dca_pred"], 1)

    def test_each_pipeline_run_starts_from_fresh_reproducible_state(self) -> None:
        frame = pd.DataFrame(
            {
                "antigen_id": ["a", "b", "a"],
                "pamp": [1.0, 0.0, 1.0],
                "danger": [0.0, 0.0, 0.0],
                "safe": [0.0, 1.0, 0.0],
            }
        )
        kwargs = {
            "antigen_col": "antigen_id",
            "stats": {},
            "n_cells": 2,
            "limiar_mean": 1.0,
            "limiar_std": 0.0,
            "seed": 42,
            "cells_per_antigen": 1,
        }
        diagnostics: dict[str, int | float] = {"stale": 1}

        with patch("dca.pipeline.extract_signals_row", side_effect=self._signals):
            first = run_dca_pipeline(frame.copy(), **kwargs)
        with patch("dca.pipeline.extract_signals_row", side_effect=self._signals):
            second = run_dca_pipeline(
                frame.copy(), diagnostics_out=diagnostics, **kwargs
            )

        pd.testing.assert_frame_equal(first, second)
        self.assertNotIn("stale", diagnostics)
        self.assertEqual(diagnostics["flows_processed"], 3)
        self.assertEqual(diagnostics["cell_assignments_total"], 3)


if __name__ == "__main__":
    unittest.main()
