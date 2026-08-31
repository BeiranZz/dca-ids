from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

DEFAULT_MPLCONFIGDIR = Path("outputs/.mplconfig")
DEFAULT_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_MPLCONFIGDIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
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
    _strip_columns,
    build_labels,
    compute_stats,
    detect_label_config,
)


def _parse_float_list(raw: str | None, default: Iterable[float]) -> list[float]:
    if not raw:
        return list(default)
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_int_list(raw: str | None, default: Iterable[int]) -> list[int]:
    if not raw:
        return list(default)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    m = _mean(values)
    return (sum((v - m) ** 2 for v in values) / (len(values) - 1)) ** 0.5


def _load_data(
    train_path: Path,
    test_path: Path,
    label_col_arg: str,
    benign_label_arg: str,
    antigen_col: str,
    antigen_cols_raw: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str, object]:
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    _strip_columns(train_df)
    _strip_columns(test_df)

    antigen_cols = _parse_cols(antigen_cols_raw)
    if antigen_cols:
        _build_antigen_id(train_df, antigen_cols, antigen_col)
        _build_antigen_id(test_df, antigen_cols, antigen_col)
    else:
        if antigen_col not in train_df.columns:
            raise ValueError(
                "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
            )
        if antigen_col not in test_df.columns:
            raise ValueError(
                "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
            )

    label_col, benign_label = detect_label_config(train_df, label_col_arg, benign_label_arg)
    train_df["label"] = build_labels(train_df, label_col, benign_label)
    if label_col not in test_df.columns:
        raise ValueError(f"O CSV de avaliacao nao tem a coluna '{label_col}'.")
    test_df["label"] = build_labels(test_df, label_col, benign_label)
    return train_df, test_df, label_col, benign_label


def _evaluate_thresholds(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    antigen_col: str,
    weights: SignalWeights,
    n_cells: int,
    limiar_mean: float,
    limiar_std: float,
    seeds: list[int],
    thresholds: list[float],
    mcav_mode: str,
    min_presentations: int,
    sampling_strategy: str,
    cells_per_antigen: int,
) -> pd.DataFrame:
    stats = compute_stats(train_df)
    rows: list[dict[str, float]] = []

    for seed in seeds:
        df_res = run_dca_pipeline(
            test_df.copy(),
            antigen_col=antigen_col,
            stats=stats,
            n_cells=n_cells,
            limiar_mean=limiar_mean,
            limiar_std=limiar_std,
            weights=weights,
            seed=seed,
            mcav_mode=mcav_mode,
            min_presentations=min_presentations,
            sampling_strategy=sampling_strategy,
            cells_per_antigen=cells_per_antigen,
        )
        y_true = df_res["label"]
        scores = df_res["mcav"]
        has_evidence = df_res["mcav_presentations"] >= min_presentations
        ap = float(average_precision_score(y_true, scores))

        for thr in thresholds:
            y_pred = ((scores >= thr) & has_evidence).astype(int)
            rows.append(
                {
                    "seed": float(seed),
                    "threshold": float(thr),
                    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                    "accuracy": float(accuracy_score(y_true, y_pred)),
                    "ap": ap,
                    "inconclusive": float((~has_evidence).sum()),
                }
            )

    return pd.DataFrame(rows)


def _summarize(df: pd.DataFrame) -> pd.DataFrame:
    out_rows: list[dict[str, float]] = []
    for thr in sorted(df["threshold"].unique()):
        sub = df[df["threshold"] == thr]
        row: dict[str, float] = {"threshold": float(thr)}
        for metric in ["precision", "recall", "f1", "accuracy", "ap", "inconclusive"]:
            vals = sub[metric].tolist()
            row[f"{metric}_mean"] = _mean(vals)
            row[f"{metric}_std"] = _std(vals)
        out_rows.append(row)
    return pd.DataFrame(out_rows).sort_values("threshold")


def _plot(summary_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.8, 4.8), dpi=180)

    series_cfg = [
        ("precision_mean", "Precisão", "#2a9d8f", "-"),
        ("recall_mean", "Recall", "#e76f51", "-"),
        ("f1_mean", "F1", "#264653", "-"),
        ("accuracy_mean", "Exatidão", "#8d99ae", "--"),
    ]

    x = summary_df["threshold"].tolist()
    for col, label, color, ls in series_cfg:
        ax.plot(x, summary_df[col], label=label, color=color, linewidth=2.0, linestyle=ls)

    ax.set_xlabel("Limiar (MCAV)")
    ax.set_ylabel("Valor da métrica")
    ax.set_title("Sensibilidade ao limiar (DCA)")
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.22, linewidth=0.6)
    ax.legend(ncol=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera grafico de sensibilidade ao threshold no UNSW.")
    parser.add_argument("--train", default="datasets/UNSW_NB15_training-set.csv")
    parser.add_argument("--test", default="datasets/UNSW_NB15_testing-set.csv")
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.25,
        help=(
            "Fracao do CSV de calibracao reservada para validacao interna. "
            "Se for > 0, o argumento --test nao e usado."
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
    parser.add_argument("--antigen-col", default="antigen_id")
    parser.add_argument("--antigen-cols", default="proto,state,ct_state_ttl")
    parser.add_argument("--seeds", default="42,7,202")
    parser.add_argument("--thresholds", default="0.10,0.20,0.30,0.40,0.50,0.60,0.70")
    parser.add_argument("--n-cells", type=int, default=25)
    parser.add_argument("--limiar-mean", type=float, default=3.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
    parser.add_argument(
        "--min-presentations",
        type=int,
        default=1,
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
        type=int,
        default=5,
        help="Numero de celulas que recebem cada fluxo/antigenio.",
    )
    parser.add_argument(
        "--mcav-mode",
        choices=["incremental", "batch"],
        default="incremental",
        help="Modo de cálculo do MCAV.",
    )
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
    parser.add_argument("--out-plot", default="outputs/threshold_sweep_unsw.png")
    parser.add_argument("--out-csv", default="outputs/threshold_sweep_unsw.csv")
    args = parser.parse_args()

    train_path = Path(args.train)
    test_path = Path(args.test)
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    if args.validation_size < 0.0 or args.validation_size >= 1.0:
        raise ValueError("validation_size deve estar no intervalo [0, 1).")
    if args.validation_size == 0.0 and not test_path.exists():
        raise FileNotFoundError(test_path)

    thresholds = _parse_float_list(args.thresholds, [0.3, 0.5])
    thresholds = sorted(set(round(t, 6) for t in thresholds))
    seeds = _parse_int_list(args.seeds, [42, 7, 202])
    weights = SignalWeights(args.w_pamp, args.w_danger, args.w_safe)

    if args.validation_size > 0.0:
        all_df = pd.read_csv(train_path)
        _strip_columns(all_df)
        antigen_cols = _parse_cols(args.antigen_cols)
        if antigen_cols:
            _build_antigen_id(all_df, antigen_cols, args.antigen_col)
        elif args.antigen_col not in all_df.columns:
            raise ValueError(
                "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
            )

        label_col, benign_label = detect_label_config(
            all_df, args.label_col, args.benign_label
        )
        all_df["label"] = build_labels(all_df, label_col, benign_label)
        calibration_idx, validation_idx = train_test_split(
            all_df.index,
            test_size=args.validation_size,
            stratify=all_df["label"],
            random_state=args.split_seed,
        )
        train_df = all_df.loc[calibration_idx].sort_index().copy()
        test_df = all_df.loc[validation_idx].sort_index().copy()
        print(
            "Split interno: "
            f"calibracao={len(train_df)} validacao={len(test_df)}"
        )
    else:
        train_df, test_df, label_col, benign_label = _load_data(
            train_path,
            test_path,
            args.label_col,
            args.benign_label,
            args.antigen_col,
            args.antigen_cols,
        )
    print(f"Label column: {label_col} | Benign label: {benign_label}")

    raw_df = _evaluate_thresholds(
        train_df=train_df,
        test_df=test_df,
        antigen_col=args.antigen_col,
        weights=weights,
        n_cells=args.n_cells,
        limiar_mean=args.limiar_mean,
        limiar_std=args.limiar_std,
        seeds=seeds,
        thresholds=thresholds,
        mcav_mode=args.mcav_mode,
        min_presentations=args.min_presentations,
        sampling_strategy=args.sampling_strategy,
        cells_per_antigen=args.cells_per_antigen,
    )
    summary_df = _summarize(raw_df)

    out_plot = Path(args.out_plot)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_csv, index=False)
    _plot(summary_df, out_plot)

    print(f"Grafico guardado em: {out_plot}")
    print(f"Tabela (CSV) guardada em: {out_csv}")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
