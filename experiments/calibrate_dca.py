from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from dca.core import SignalWeights
from dca.pipeline import run_dca_pipeline
from experiments.evaluate_dca import (
    _build_antigen_id,
    _parse_cols,
    _parse_int_list,
    build_labels,
    compute_stats,
    detect_label_config,
)


def _strip_columns(df: pd.DataFrame) -> None:
    df.columns = [str(c).strip() for c in df.columns]


def _parse_antigen_candidates(raw: str) -> list[list[str]]:
    candidates: list[list[str]] = []
    for part in raw.split(";"):
        cols = _parse_cols(part)
        if cols:
            candidates.append(cols)
    if not candidates:
        raise ValueError("Deve indicar pelo menos um candidato de antigénio.")
    return candidates


def _parse_weight_candidates(raw: str) -> list[SignalWeights]:
    weights: list[SignalWeights] = []
    for part in raw.split(";"):
        vals = [x.strip() for x in part.split(",") if x.strip()]
        if len(vals) != 3:
            raise ValueError(
                "Cada candidato de pesos deve ter três valores: pamp,danger,safe."
            )
        pamp, danger, safe = (float(v) for v in vals)
        weights.append(SignalWeights(pamp=pamp, danger=danger, safe=safe))
    if not weights:
        raise ValueError("Deve indicar pelo menos um candidato de pesos.")
    return weights


def _parse_float_list(raw: str | None, default: Iterable[float]) -> list[float]:
    if not raw:
        return list(default)
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _metrics(
    y_true: pd.Series,
    scores: pd.Series,
    presentations: pd.Series,
    threshold: float,
    min_presentations: int,
) -> dict[str, float]:
    has_evidence = presentations >= min_presentations
    y_pred = ((scores >= threshold) & has_evidence).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "ap": float(average_precision_score(y_true, scores)),
        "inconclusive": float((~has_evidence).sum()),
    }


def _mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    keys = rows[0].keys()
    return {k: sum(row[k] for row in rows) / len(rows) for k in keys}


def _metrics_from_seed_results(
    y_true: pd.Series,
    seed_results: list[tuple[pd.Series, pd.Series]],
    threshold: float,
    min_presentations: int,
) -> dict[str, float]:
    return _mean_dict(
        [
            _metrics(y_true, scores, presentations, threshold, min_presentations)
            for scores, presentations in seed_results
        ]
    )


def _prefixed_metrics(
    prefix: str,
    metrics: dict[str, float],
) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in metrics.items()}


def _passes_constraints(
    metrics: dict[str, float],
    min_precision: float,
    min_recall: float,
    min_f1: float,
) -> bool:
    return (
        metrics["precision"] >= min_precision
        and metrics["recall"] >= min_recall
        and metrics["f1"] >= min_f1
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Calibra configurações do DCA usando apenas o conjunto de calibração. "
            "A avaliação final deve ser feita depois, num conjunto separado."
        )
    )
    parser.add_argument(
        "--calibration",
        default="datasets/UNSW_NB15_training-set.csv",
        help="CSV usado apenas para calibração/desenvolvimento da configuração.",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.25,
        help=(
            "Fracao do CSV de calibracao reservada para validacao interna. "
            "O valor 0 desativa a validacao e destina-se apenas a exploracao."
        ),
    )
    parser.add_argument(
        "--skip-calibration-metrics",
        action="store_true",
        help=(
            "Quando existe validacao interna, usa a parte de calibracao apenas "
            "para estatisticas/normalizacao e avalia configuracoes so na validacao."
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=123,
        help="Seed usada para dividir calibracao e validacao.",
    )
    parser.add_argument("--label-col", default="auto")
    parser.add_argument("--benign-label", default="auto")
    parser.add_argument(
        "--antigen-candidates",
        default=(
            "proto,state;"
            "state,ct_state_ttl;"
            "proto,state,ct_state_ttl;"
            "service,state;"
            "proto,service;"
            "proto,service,state;"
            "proto,service,state,ct_state_ttl"
        ),
        help=(
            "Candidatos de antigénio separados por ';'. "
            "Dentro de cada candidato, separar colunas por ','."
        ),
    )
    parser.add_argument(
        "--weight-candidates",
        default="1.0,3.0,0.8",
        help="Candidatos de pesos separados por ';' no formato pamp,danger,safe.",
    )
    parser.add_argument("--n-cells", default="25")
    parser.add_argument("--limiar-mean", default="3.0")
    parser.add_argument("--limiar-std", default="1.0")
    parser.add_argument(
        "--thresholds",
        default="0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90",
        help="Lista de limiares MCAV a testar na calibração.",
    )
    parser.add_argument(
        "--min-presentations",
        default="1",
        help=(
            "Numero minimo de apresentacoes concluidas antes de decidir "
            "normal/ataque."
        ),
    )
    parser.add_argument(
        "--sampling-strategy",
        choices=["random_k"],
        default="random_k",
        help="Estrategia usada para distribuir fluxos pelas celulas.",
    )
    parser.add_argument(
        "--cells-per-antigen",
        default="5",
        help="Numero de celulas que recebem cada fluxo/antigenio.",
    )
    parser.add_argument("--seeds", default="42,7,202")
    parser.add_argument(
        "--min-precision",
        type=float,
        default=0.0,
        help="Restricao minima de precisao durante a calibracao.",
    )
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.0,
        help="Restricao minima de recall durante a calibracao.",
    )
    parser.add_argument(
        "--min-f1",
        type=float,
        default=0.0,
        help="Restricao minima de F1 durante a calibracao.",
    )
    parser.add_argument(
        "--objective",
        choices=["f1", "recall", "precision", "accuracy", "ap"],
        default="f1",
        help="Métrica usada para ordenar configurações na calibração.",
    )
    parser.add_argument(
        "--mcav-mode",
        choices=["incremental", "batch"],
        default="incremental",
        help="Modo de cálculo do MCAV durante a calibração.",
    )
    parser.add_argument(
        "--out",
        default="outputs/dca_calibration_results.csv",
        help="CSV com resultados de calibração.",
    )
    args = parser.parse_args()
    for name in ("min_precision", "min_recall", "min_f1"):
        value = getattr(args, name)
        if value < 0.0 or value > 1.0:
            raise ValueError(f"{name} deve estar entre 0 e 1.")
    if args.validation_size < 0.0 or args.validation_size >= 1.0:
        raise ValueError("validation_size deve estar no intervalo [0, 1).")
    if args.skip_calibration_metrics and args.validation_size == 0.0:
        raise ValueError(
            "--skip-calibration-metrics requer --validation-size maior que 0."
        )
    if args.validation_size == 0.0:
        print(
            "AVISO: sem validacao interna, as configuracoes sao selecionadas "
            "nos mesmos dados em que sao executadas. Use apenas para exploracao."
        )

    calibration_path = Path(args.calibration)
    if not calibration_path.exists():
        raise FileNotFoundError(calibration_path)

    df = pd.read_csv(calibration_path)
    _strip_columns(df)

    label_col, benign_label = detect_label_config(df, args.label_col, args.benign_label)
    df["label"] = build_labels(df, label_col, benign_label)

    if args.validation_size > 0.0:
        calibration_idx, validation_idx = train_test_split(
            df.index,
            test_size=args.validation_size,
            stratify=df["label"],
            random_state=args.split_seed,
        )
        calibration_df = df.loc[calibration_idx].sort_index().copy()
        validation_df = df.loc[validation_idx].sort_index().copy()
    else:
        calibration_df = df.copy()
        validation_df = None

    stats = compute_stats(calibration_df)
    antigen_candidates = _parse_antigen_candidates(args.antigen_candidates)
    weight_candidates = _parse_weight_candidates(args.weight_candidates)
    n_cells_list = _parse_int_list(args.n_cells, [25])
    limiar_mean_list = _parse_float_list(args.limiar_mean, [3.0])
    limiar_std_list = _parse_float_list(args.limiar_std, [1.0])
    thresholds = _parse_float_list(args.thresholds, [0.6])
    min_presentations_list = _parse_int_list(args.min_presentations, [1])
    cells_per_antigen_list = _parse_int_list(args.cells_per_antigen, [5])
    seeds = _parse_int_list(args.seeds, [42, 7, 202])

    rows: list[dict[str, float | int | str]] = []
    validation_count = 0 if validation_df is None else len(validation_df)
    base_config_count = (
        len(antigen_candidates)
        * len(weight_candidates)
        * len(n_cells_list)
        * len(cells_per_antigen_list)
        * len(min_presentations_list)
        * len(limiar_mean_list)
        * len(limiar_std_list)
    )
    print(
        "Split interno: "
        f"calibracao={len(calibration_df)} validacao={validation_count}"
    )
    print(
        "Pesquisa: "
        f"{base_config_count} configuracoes base, "
        f"{len(thresholds)} limiares MCAV, {len(seeds)} seed(s)"
    )

    for antigen_cols in antigen_candidates:
        antigen_name = "|".join(antigen_cols)
        calibration_antigen = calibration_df.copy()
        _build_antigen_id(calibration_antigen, antigen_cols, "antigen_id")
        validation_antigen = None
        if validation_df is not None:
            validation_antigen = validation_df.copy()
            _build_antigen_id(validation_antigen, antigen_cols, "antigen_id")

        for weights in weight_candidates:
            for n_cells in n_cells_list:
                for cells_per_antigen in cells_per_antigen_list:
                    if cells_per_antigen > n_cells:
                        continue
                    for min_presentations in min_presentations_list:
                        for limiar_mean in limiar_mean_list:
                            for limiar_std in limiar_std_list:
                                calibration_seed_results: list[
                                    tuple[pd.Series, pd.Series]
                                ] = []
                                validation_seed_results: list[
                                    tuple[pd.Series, pd.Series]
                                ] = []
                                for seed in seeds:
                                    if not args.skip_calibration_metrics:
                                        calibration_result = run_dca_pipeline(
                                            calibration_antigen.copy(),
                                            antigen_col="antigen_id",
                                            stats=stats,
                                            n_cells=n_cells,
                                            limiar_mean=limiar_mean,
                                            limiar_std=limiar_std,
                                            weights=weights,
                                            seed=seed,
                                            mcav_mode=args.mcav_mode,
                                            min_presentations=min_presentations,
                                            sampling_strategy=args.sampling_strategy,
                                            cells_per_antigen=cells_per_antigen,
                                        )
                                        calibration_seed_results.append(
                                            (
                                                calibration_result["mcav"],
                                                calibration_result[
                                                    "mcav_presentations"
                                                ],
                                            )
                                        )

                                    if validation_antigen is not None:
                                        validation_result = run_dca_pipeline(
                                            validation_antigen.copy(),
                                            antigen_col="antigen_id",
                                            stats=stats,
                                            n_cells=n_cells,
                                            limiar_mean=limiar_mean,
                                            limiar_std=limiar_std,
                                            weights=weights,
                                            seed=seed,
                                            mcav_mode=args.mcav_mode,
                                            min_presentations=min_presentations,
                                            sampling_strategy=args.sampling_strategy,
                                            cells_per_antigen=cells_per_antigen,
                                        )
                                        validation_seed_results.append(
                                            (
                                                validation_result["mcav"],
                                                validation_result[
                                                    "mcav_presentations"
                                                ],
                                            )
                                        )

                                best_threshold = thresholds[0]
                                best_calibration_metrics: dict[str, float] | None = None
                                best_validation_metrics: dict[str, float] | None = None
                                best_objective = -1.0

                                for threshold in thresholds:
                                    calibration_metrics = None
                                    if calibration_seed_results:
                                        calibration_metrics = (
                                            _metrics_from_seed_results(
                                                calibration_antigen["label"],
                                                calibration_seed_results,
                                                threshold,
                                                min_presentations,
                                            )
                                        )
                                    validation_metrics = None
                                    selection_metrics = calibration_metrics
                                    if validation_antigen is not None:
                                        validation_metrics = (
                                            _metrics_from_seed_results(
                                                validation_antigen["label"],
                                                validation_seed_results,
                                                threshold,
                                                min_presentations,
                                            )
                                        )
                                        selection_metrics = validation_metrics

                                    if selection_metrics is None:
                                        continue
                                    if not _passes_constraints(
                                        selection_metrics,
                                        args.min_precision,
                                        args.min_recall,
                                        args.min_f1,
                                    ):
                                        continue

                                    objective_value = selection_metrics[args.objective]
                                    if objective_value > best_objective:
                                        best_objective = objective_value
                                        best_threshold = threshold
                                        best_calibration_metrics = calibration_metrics
                                        best_validation_metrics = validation_metrics

                                if best_calibration_metrics is None and best_validation_metrics is None:
                                    continue

                                validation_metrics = best_validation_metrics
                                selection_metrics = (
                                    validation_metrics
                                    if validation_metrics is not None
                                    else best_calibration_metrics
                                )
                                if selection_metrics is None:
                                    continue

                                row: dict[str, float | int | str] = {
                                    "antigen_cols": antigen_name,
                                    "w_pamp": weights.pamp,
                                    "w_danger": weights.danger,
                                    "w_safe": weights.safe,
                                    "n_cells": n_cells,
                                    "limiar_mean": limiar_mean,
                                    "limiar_std": limiar_std,
                                    "mcav_threshold": best_threshold,
                                    "mcav_mode": args.mcav_mode,
                                    "sampling_strategy": args.sampling_strategy,
                                    "cells_per_antigen": cells_per_antigen,
                                    "min_presentations": min_presentations,
                                    "objective": args.objective,
                                    "min_precision": args.min_precision,
                                    "min_recall": args.min_recall,
                                    "min_f1": args.min_f1,
                                    "validation_size": args.validation_size,
                                    "split_seed": args.split_seed,
                                    "selection_split": (
                                        "validation"
                                        if validation_metrics is not None
                                        else "calibration"
                                    ),
                                    **selection_metrics,
                                }
                                if best_calibration_metrics is not None:
                                    row.update(
                                        _prefixed_metrics(
                                            "cal", best_calibration_metrics
                                        )
                                    )
                                if validation_metrics is not None:
                                    row.update(
                                        _prefixed_metrics(
                                            "val", validation_metrics
                                        )
                                    )
                                rows.append(row)

    if not rows:
        raise ValueError("Nenhuma configuracao passou as restricoes de calibracao.")

    out_df = pd.DataFrame(rows).sort_values(
        by=[args.objective, "ap", "precision", "recall"],
        ascending=[False, False, False, False],
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    print(f"Resultados guardados em: {out_path}")
    print("Melhor configuração:")
    print(out_df.head(1).to_string(index=False))


if __name__ == "__main__":
    main()
