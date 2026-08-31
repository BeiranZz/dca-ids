from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean, median, pstdev
from typing import Mapping


SAMPLING_RANDOM_K = "random_k"
SUPPORTED_SAMPLING_STRATEGIES = {
    SAMPLING_RANDOM_K,
}


@dataclass(frozen=True)
class SignalWeights:
    """
    Pesos usados na combinação dos sinais PAMP, Danger e Safe.
    """

    pamp: float = 1.0
    danger: float = 1.0
    safe: float = 1.0


class DendriticCell:
    """
    Célula dendrítica artificial baseada na Teoria do Perigo.
    """

    def __init__(
        self,
        limiar: float,
        weights: SignalWeights,
        collect_diagnostics: bool = False,
    ) -> None:
        self.limiar = max(0.0, float(limiar))
        self.weights = weights
        self.collect_diagnostics = collect_diagnostics
        self.csm = 0.0  # Costimulatory signal
        self.k = 0.0    # Context signal
        self.antigens: list[str] = []
        self.assignment_count = 0
        self.migration_count = 0
        self.completed_cycle_sizes: list[int] = []

    def process(self, signals: Mapping[str, float], antigen_id: str):
        """
        signals: dict {'pamp', 'danger', 'safe'}
        antigen_id: chave de antigénio associada ao fluxo
        """

        pamp = _clamp_01(float(signals.get("pamp", 0.0)))
        danger = _clamp_01(float(signals.get("danger", 0.0)))
        safe = _clamp_01(float(signals.get("safe", 0.0)))

        self.csm += (
            self.weights.pamp * pamp
            + self.weights.danger * danger
            + self.weights.safe * safe
        )
        self.k += (
            self.weights.pamp * pamp
            + self.weights.danger * danger
            - self.weights.safe * safe
        )

        self.antigens.append(str(antigen_id))
        self.assignment_count += 1

        if self.csm >= self.limiar:
            context = "mature" if self.k >= 0.0 else "semi_mature"
            antigens = self.antigens.copy()
            self.migration_count += 1
            if self.collect_diagnostics:
                self.completed_cycle_sizes.append(len(antigens))
            self.reset()
            return context, antigens

        return None, None

    def reset(self) -> None:
        self.csm = 0.0
        self.k = 0.0
        self.antigens = []


class DCA:
    """
    Implementação do Algoritmo da Célula Dendrítica (DCA).
    """

    def __init__(
        self,
        n_cells: int = 50,
        limiar_mean: float = 5.0,
        limiar_std: float = 1.0,
        weights: SignalWeights | None = None,
        seed: int | None = None,
        sampling_strategy: str = SAMPLING_RANDOM_K,
        cells_per_antigen: int = 5,
        collect_diagnostics: bool = False,
    ) -> None:
        if n_cells <= 0:
            raise ValueError("n_cells deve ser > 0")
        if cells_per_antigen <= 0:
            raise ValueError("cells_per_antigen deve ser > 0")
        if sampling_strategy not in SUPPORTED_SAMPLING_STRATEGIES:
            valid = ", ".join(sorted(SUPPORTED_SAMPLING_STRATEGIES))
            raise ValueError(f"sampling_strategy invalida. Use: {valid}.")

        self.weights = weights or SignalWeights()
        self.sampling_strategy = sampling_strategy
        self.cells_per_antigen = cells_per_antigen
        self.collect_diagnostics = collect_diagnostics
        if self.cells_per_antigen > n_cells:
            raise ValueError("cells_per_antigen nao pode ser maior que n_cells")

        self._threshold_rng = random.Random(seed)
        self._sampling_rng = random.Random(None if seed is None else seed + 1)
        self.cells = [
            DendriticCell(
                max(0.1, self._threshold_rng.gauss(limiar_mean, limiar_std)),
                self.weights,
                collect_diagnostics=collect_diagnostics,
            )
            for _ in range(n_cells)
        ]
        self.mature_counts = defaultdict(int)
        self.total_counts = defaultdict(int)
        self.feed_count = 0
        self.mature_migration_count = 0
        self.semi_mature_migration_count = 0

    def _select_cells(self) -> list[DendriticCell]:
        if self.sampling_strategy == SAMPLING_RANDOM_K:
            return self._sampling_rng.sample(self.cells, self.cells_per_antigen)
        raise ValueError(f"sampling_strategy invalida: {self.sampling_strategy}")

    def feed(self, signals: Mapping[str, float], antigen_id: str) -> list[tuple[str, str]]:
        presented: list[tuple[str, str]] = []
        self.feed_count += 1
        for cell in self._select_cells():
            context, antigens = cell.process(signals, antigen_id)
            if context:
                if context == "mature":
                    self.mature_migration_count += 1
                else:
                    self.semi_mature_migration_count += 1
                for a in antigens:
                    self.total_counts[a] += 1
                    if context == "mature":
                        self.mature_counts[a] += 1
                    presented.append((a, context))
        return presented

    def mcav_for(self, antigen_id: str) -> float:
        """
        MCAV atual de um antigénio, usando apenas apresentações já concluídas.
        """
        antigen = str(antigen_id)
        total = self.total_counts.get(antigen, 0)
        if total == 0:
            return 0.0
        return self.mature_counts.get(antigen, 0) / total

    def presentation_count_for(self, antigen_id: str) -> int:
        """
        Numero de apresentacoes concluidas para um antigenio.
        """
        return int(self.total_counts.get(str(antigen_id), 0))

    def compute_mcav(self) -> dict[str, float]:
        """
        Mature Context Antigen Value (MCAV)
        """
        mcav: dict[str, float] = {}
        for antigen, total in self.total_counts.items():
            if total == 0:
                mcav[antigen] = 0.0
                continue
            mcav[antigen] = self.mature_counts.get(antigen, 0) / total
        return mcav

    def diagnostics(self) -> dict[str, int | float]:
        """Resume a dinamica quando a recolha foi ativada no construtor."""

        if not self.collect_diagnostics:
            raise RuntimeError(
                "A telemetria nao foi ativada; use collect_diagnostics=True."
            )

        assignments = [cell.assignment_count for cell in self.cells]
        migrations = [cell.migration_count for cell in self.cells]
        cycle_sizes = [
            size
            for cell in self.cells
            for size in cell.completed_cycle_sizes
        ]
        pending_sizes = [len(cell.antigens) for cell in self.cells]

        def summary(values: list[int], prefix: str) -> dict[str, int | float]:
            if not values:
                return {
                    f"{prefix}_min": 0,
                    f"{prefix}_max": 0,
                    f"{prefix}_mean": 0.0,
                    f"{prefix}_std": 0.0,
                }
            return {
                f"{prefix}_min": min(values),
                f"{prefix}_max": max(values),
                f"{prefix}_mean": float(fmean(values)),
                f"{prefix}_std": float(pstdev(values)),
            }

        result: dict[str, int | float] = {
            "flows_processed": self.feed_count,
            "cell_assignments_total": sum(assignments),
            "cell_migrations_total": sum(migrations),
            "mature_migrations": self.mature_migration_count,
            "semi_mature_migrations": self.semi_mature_migration_count,
            "completed_presentations": sum(self.total_counts.values()),
            "cells_with_pending_antigens": sum(size > 0 for size in pending_sizes),
            "pending_antigen_occurrences": sum(pending_sizes),
        }
        result.update(summary(assignments, "assignments_per_cell"))
        result.update(summary(migrations, "migrations_per_cell"))
        result.update(summary(cycle_sizes, "completed_cycle_size"))
        result["completed_cycle_size_median"] = (
            float(median(cycle_sizes)) if cycle_sizes else 0.0
        )
        return result


def _clamp_01(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value
