from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from dca.core import SignalWeights
from dca.pipeline import run_dca_pipeline
from dca.signals import (
    DEFAULT_SIGNAL_FEATURES,
)


def compute_stats(df: pd.DataFrame) -> dict[str, float]:
    stats: dict[str, float] = {}
    for col in DEFAULT_SIGNAL_FEATURES:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        series = series.replace([float("inf"), float("-inf")], pd.NA).dropna()
        if series.empty:
            continue
        stats[f"{col}_min"] = float(series.min())
        stats[f"{col}_max"] = float(series.max())
    return stats


def _strip_columns(df: pd.DataFrame) -> None:
    df.columns = [str(c).strip() for c in df.columns]


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lookup = {c.lower(): c for c in df.columns}
    for cand in candidates:
        key = cand.lower()
        if key in lookup:
            return lookup[key]
    return None


def detect_label_config(
    df: pd.DataFrame,
    label_col_arg: str,
    benign_label_arg: str,
) -> Tuple[str, object]:
    if label_col_arg != "auto":
        label_col = label_col_arg
    else:
        label_col = _find_column(df, ["label", "attack_cat"])
        if label_col is None:
            raise ValueError("Não encontrei coluna de rótulo.")

    if benign_label_arg != "auto":
        benign_label = benign_label_arg
    elif label_col == "label":
        benign_label = 0
    else:
        benign_label = infer_benign_label(df[label_col])

    return label_col, benign_label


def infer_benign_label(series: pd.Series) -> object:
    numeric = pd.to_numeric(series, errors="coerce")
    unique = set(numeric.dropna().unique())
    if unique and unique.issubset({0, 1}):
        return 0

    values = series.dropna().astype(str)
    for candidate in ["Normal", "BENIGN", "Benign", "normal"]:
        if candidate in set(values.unique()):
            return candidate

    if not values.empty:
        return values.value_counts().index[0]

    return "Normal"


def build_labels(
    df: pd.DataFrame,
    label_col: str,
    benign_label: object,
) -> pd.Series:
    series = df[label_col]
    numeric = pd.to_numeric(series, errors="coerce")
    unique = set(numeric.dropna().unique())
    if unique and unique.issubset({0, 1}):
        return numeric.fillna(0).astype(int)

    return (series.fillna(benign_label) != benign_label).astype(int)


def _parse_cols(raw: str) -> list[str]:
    if not raw:
        return []
    return [c.strip() for c in raw.split(",") if c.strip()]


def _build_antigen_id(
    df: pd.DataFrame,
    antigen_cols: list[str],
    antigen_col_name: str,
) -> None:
    missing = [c for c in antigen_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas para antigen_id em falta: {missing}")
    df[antigen_col_name] = (
        df[antigen_cols].astype(str).agg("|".join, axis=1)
    )


def tune_threshold(
    y_true: pd.Series,
    scores: pd.Series,
    presentations: pd.Series,
    min_presentations: int,
    steps: int = 101,
) -> Tuple[float, float]:
    best_t = 0.5
    best_f1 = -1.0
    for i in range(steps):
        threshold = i / (steps - 1)
        has_evidence = presentations >= min_presentations
        f1 = f1_score(
            y_true,
            ((scores >= threshold) & has_evidence).astype(int),
            zero_division=0,
        )
        if f1 > best_f1:
            best_f1 = f1
            best_t = threshold
    return best_t, best_f1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experimento simples com DCA para IDS."
    )
    parser.add_argument(
        "--dataset",
        default="datasets/UNSW_NB15_training-set.csv",
        help="Caminho para o CSV do dataset.",
    )
    parser.add_argument(
        "--label-col",
        default="auto",
        help="Coluna com a categoria do ataque (auto/label/attack_cat).",
    )
    parser.add_argument(
        "--benign-label",
        default="auto",
        help="Valor que identifica tráfego benigno (auto/Normal/0).",
    )
    parser.add_argument(
        "--antigen-col",
        default="antigen_id",
        help=(
            "Coluna de antigenio existente ou nome da coluna criada por "
            "--antigen-cols."
        ),
    )
    parser.add_argument(
        "--antigen-cols",
        default="proto,state,ct_state_ttl",
        help="Lista de colunas (separadas por virgula) para criar antigen_id.",
    )
    parser.add_argument("--n-cells", type=int, default=25)
    parser.add_argument("--limiar-mean", type=float, default=3.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mcav-threshold", type=float, default=0.60)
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
        help="Modo de cálculo do MCAV: incremental (sequencial) ou batch (final).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Percentagem para teste (use 0 para não separar).",
    )
    parser.add_argument(
        "--tune-threshold",
        action="store_true",
        help="Ajusta o threshold com base no treino.",
    )
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset não encontrado: {dataset_path}")

    df = pd.read_csv(dataset_path)
    _strip_columns(df)

    antigen_cols = _parse_cols(args.antigen_cols)
    if antigen_cols:
        _build_antigen_id(df, antigen_cols, args.antigen_col)
    elif args.antigen_col not in df.columns:
        raise ValueError(
            "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
        )

    label_col, benign_label = detect_label_config(
        df, args.label_col, args.benign_label
    )
    df["label"] = build_labels(df, label_col, benign_label)
    print(f"Label column: {label_col} | Benign label: {benign_label}")

    if 0.0 < args.test_size < 1.0:
        df_train, df_test = train_test_split(
            df,
            test_size=args.test_size,
            stratify=df["label"],
            random_state=args.seed,
        )
    else:
        df_train = df
        df_test = df

    stats = compute_stats(df_train)

    weights = SignalWeights(
        pamp=args.w_pamp,
        danger=args.w_danger,
        safe=args.w_safe,
    )

    threshold = args.mcav_threshold
    if args.tune_threshold:
        df_train_res = run_dca_pipeline(
            df_train.copy(),
            antigen_col=args.antigen_col,
            stats=stats,
            n_cells=args.n_cells,
            limiar_mean=args.limiar_mean,
            limiar_std=args.limiar_std,
            weights=weights,
            seed=args.seed,
            mcav_mode=args.mcav_mode,
            min_presentations=args.min_presentations,
            sampling_strategy=args.sampling_strategy,
            cells_per_antigen=args.cells_per_antigen,
        )
        threshold, best_f1 = tune_threshold(
            df_train_res["label"],
            df_train_res["mcav"],
            df_train_res["mcav_presentations"],
            args.min_presentations,
        )
        print(f"Threshold ajustado: {threshold:.2f} (F1 treino: {best_f1:.3f})")

    df_test_res = run_dca_pipeline(
        df_test.copy(),
        antigen_col=args.antigen_col,
        stats=stats,
        n_cells=args.n_cells,
        limiar_mean=args.limiar_mean,
        limiar_std=args.limiar_std,
        weights=weights,
        seed=args.seed,
        mcav_mode=args.mcav_mode,
        mcav_threshold=threshold,
        min_presentations=args.min_presentations,
        sampling_strategy=args.sampling_strategy,
        cells_per_antigen=args.cells_per_antigen,
    )

    y_true = df_test_res["label"]
    y_pred = df_test_res["dca_pred"]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )

    print(f"Precision: {precision:.3f}")
    print(f"Recall: {recall:.3f}")
    print(f"F1-score: {f1:.3f}")
    print(
        "Inconclusive: "
        f"{int((df_test_res['dca_state'] == 'inconclusive').sum())}"
    )


if __name__ == "__main__":
    main()
