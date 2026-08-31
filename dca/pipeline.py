from __future__ import annotations

from typing import Mapping, MutableMapping

import pandas as pd

from .core import DCA, SignalWeights
from .signals import extract_signals_row


DCA_STATE_INCONCLUSIVE = "inconclusive"
DCA_STATE_NORMAL = "normal"
DCA_STATE_ATTACK = "attack"


def classify_mcav(
    mcav: float,
    presentations: int,
    threshold: float,
    min_presentations: int = 1,
) -> str:
    """
    Classifica o estado operacional de um antigenio a partir do MCAV atual.

    Um antigenio sem apresentacoes suficientes fica inconclusivo. Para metricas
    binarias, esse estado deve ser tratado como "sem alerta", nao como ataque.
    """

    if min_presentations <= 0:
        raise ValueError("min_presentations deve ser > 0.")
    if presentations < min_presentations:
        return DCA_STATE_INCONCLUSIVE
    if mcav >= threshold:
        return DCA_STATE_ATTACK
    return DCA_STATE_NORMAL


def state_to_binary_prediction(state: str) -> int:
    """
    Converte o estado operacional numa decisao binaria para metricas.
    """
    return 1 if state == DCA_STATE_ATTACK else 0


def run_dca_pipeline(
    df: pd.DataFrame,
    antigen_col: str,
    stats: Mapping[str, float],
    n_cells: int = 50,
    limiar_mean: float = 5.0,
    limiar_std: float = 1.0,
    weights: SignalWeights | None = None,
    seed: int | None = None,
    mcav_mode: str = "incremental",
    mcav_threshold: float = 0.5,
    min_presentations: int = 1,
    sampling_strategy: str = "random_k",
    cells_per_antigen: int = 5,
    diagnostics_out: MutableMapping[str, int | float] | None = None,
) -> pd.DataFrame:
    """
    Executa o DCA sobre um DataFrame completo.

    mcav_mode="incremental" atribui a cada fluxo o MCAV disponivel nesse
    momento da execucao. mcav_mode="batch" calcula o MCAV final e aplica-o
    retrospetivamente a todos os fluxos do mesmo antigenio.

    Em ambos os modos, dca_state explicita se o antigenio ainda esta
    inconclusivo, normal ou em ataque. dca_pred e a versao binaria usada em
    metricas: apenas "attack" gera alerta.

    sampling_strategy controla a distribuicao dos fluxos pelas celulas. Por
    defeito, "random_k" envia cada fluxo para varias celulas aleatorias,
    mantendo reprodutibilidade atraves da seed.

    Se diagnostics_out for fornecido, e preenchido no fim com contagens
    agregadas da dinamica celular. Esta observabilidade nao altera a execucao.
    """

    if antigen_col not in df.columns:
        raise ValueError(f"Coluna '{antigen_col}' nao existe no DataFrame.")
    if mcav_mode not in {"incremental", "batch"}:
        raise ValueError("mcav_mode deve ser 'incremental' ou 'batch'.")
    if min_presentations <= 0:
        raise ValueError("min_presentations deve ser > 0.")
    if cells_per_antigen <= 0:
        raise ValueError("cells_per_antigen deve ser > 0.")
    if diagnostics_out is not None:
        diagnostics_out.clear()

    dca = DCA(
        n_cells=n_cells,
        limiar_mean=limiar_mean,
        limiar_std=limiar_std,
        weights=weights,
        seed=seed,
        sampling_strategy=sampling_strategy,
        cells_per_antigen=cells_per_antigen,
        collect_diagnostics=diagnostics_out is not None,
    )

    if mcav_mode == "incremental":
        scores: list[float] = []
        presentation_counts: list[int] = []
        states: list[str] = []
        predictions: list[int] = []

        for _, row in df.iterrows():
            signals = extract_signals_row(row, stats)
            antigen_id = str(row[antigen_col])
            dca.feed(signals, antigen_id)

            score = dca.mcav_for(antigen_id)
            presentations = dca.presentation_count_for(antigen_id)
            state = classify_mcav(
                score,
                presentations,
                mcav_threshold,
                min_presentations,
            )

            scores.append(score)
            presentation_counts.append(presentations)
            states.append(state)
            predictions.append(state_to_binary_prediction(state))

        df["mcav"] = scores
        df["mcav_presentations"] = presentation_counts
        df["dca_state"] = states
        df["dca_pred"] = predictions
        if diagnostics_out is not None:
            diagnostics_out.update(dca.diagnostics())
        return df

    for _, row in df.iterrows():
        signals = extract_signals_row(row, stats)
        antigen_id = str(row[antigen_col])
        dca.feed(signals, antigen_id)

    antigen_ids = df[antigen_col].astype(str)
    mcav = dca.compute_mcav()
    presentation_counts = {
        antigen: int(total) for antigen, total in dca.total_counts.items()
    }

    df["mcav"] = antigen_ids.map(mcav).fillna(0.0)
    df["mcav_presentations"] = (
        antigen_ids.map(presentation_counts).fillna(0).astype(int)
    )
    states = [
        classify_mcav(score, presentations, mcav_threshold, min_presentations)
        for score, presentations in zip(df["mcav"], df["mcav_presentations"])
    ]
    df["dca_state"] = states
    df["dca_pred"] = [state_to_binary_prediction(state) for state in states]

    if diagnostics_out is not None:
        diagnostics_out.update(dca.diagnostics())

    return df
