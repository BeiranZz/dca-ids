from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from dca.core import SignalWeights
from dca.pipeline import run_dca_pipeline
from dca.signals import (
    DEFAULT_SIGNAL_FEATURES,
)

DEFAULT_MPLCONFIGDIR = Path("outputs/.mplconfig")
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_MPLCONFIGDIR))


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
            raise ValueError("No label column found.")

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
        raise ValueError(f"Missing antigen_id columns: {missing}")
    df[antigen_col_name] = (
        df[antigen_cols].astype(str).agg("|".join, axis=1)
    )


def plot_mcav(
    mcav: pd.Series,
    labels: pd.Series,
    output_path: Path,
    threshold: float | None,
    bins: int,
) -> None:
    import matplotlib.pyplot as plt

    normal = mcav[labels == 0]
    attack = mcav[labels == 1]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(
        normal,
        bins=bins,
        histtype="step",
        linewidth=1.5,
        label="Normal",
        color="#2a9d8f",
    )
    ax.hist(
        attack,
        bins=bins,
        alpha=0.65,
        label="Ataque",
        color="#e76f51",
    )
    if threshold is not None:
        ax.axvline(
            threshold,
            color="#264653",
            linestyle="--",
            linewidth=1.5,
            label=f"Limiar {threshold:.2f}",
        )
    ax.set_xlabel("MCAV")
    ax.set_ylabel("Frequência")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot MCAV distribution by class."
    )
    parser.add_argument(
        "--dataset",
        default="datasets/UNSW_NB15_training-set.csv",
        help="Single CSV for quick split (ignored if --test is set).",
    )
    parser.add_argument(
        "--train",
        default="datasets/UNSW_NB15_training-set.csv",
        help="Calibration CSV when using a separate final evaluation.",
    )
    parser.add_argument(
        "--test",
        default="datasets/UNSW_NB15_testing-set.csv",
        help=(
            "Final evaluation CSV. Pass an empty string explicitly to use the "
            "exploratory split from --dataset."
        ),
    )
    parser.add_argument(
        "--output",
        default="outputs/mcav_by_class.png",
        help="Output path for the plot.",
    )
    parser.add_argument(
        "--label-col",
        default="auto",
        help="Label column (auto/label/attack_cat).",
    )
    parser.add_argument(
        "--benign-label",
        default="auto",
        help="Benign label (auto/Normal/0).",
    )
    parser.add_argument(
        "--antigen-col",
        default="antigen_id",
        help="Antigen column (created if missing).",
    )
    parser.add_argument(
        "--antigen-cols",
        default="proto,state,ct_state_ttl",
        help="Comma-separated columns to build antigen_id.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Test split when using --dataset.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.60)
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
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
    parser.add_argument(
        "--mcav-mode",
        choices=["incremental", "batch"],
        default="incremental",
        help="Modo de cálculo do MCAV.",
    )
    args = parser.parse_args()

    if args.test:
        train_path = Path(args.train)
        test_path = Path(args.test)
        if not train_path.exists():
            raise FileNotFoundError(f"Train dataset not found: {train_path}")
        if not test_path.exists():
            raise FileNotFoundError(f"Test dataset not found: {test_path}")

        df_train = pd.read_csv(train_path)
        df_test = pd.read_csv(test_path)
        _strip_columns(df_train)
        _strip_columns(df_test)

        antigen_cols = _parse_cols(args.antigen_cols)
        if antigen_cols:
            _build_antigen_id(df_train, antigen_cols, args.antigen_col)
            _build_antigen_id(df_test, antigen_cols, args.antigen_col)
        else:
            if args.antigen_col not in df_train.columns:
                raise ValueError(
                    "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
                )
            if args.antigen_col not in df_test.columns:
                raise ValueError(
                    "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
                )

        label_col, benign_label = detect_label_config(
            df_train, args.label_col, args.benign_label
        )
        df_train["label"] = build_labels(df_train, label_col, benign_label)
        if label_col not in df_test.columns:
            raise ValueError(f"Test dataset missing label column: {label_col}")
        df_test["label"] = build_labels(df_test, label_col, benign_label)
        print(f"Label column: {label_col} | Benign label: {benign_label}")
    else:
        dataset_path = Path(args.dataset)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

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
        mcav_threshold=args.threshold,
        min_presentations=args.min_presentations,
        sampling_strategy=args.sampling_strategy,
        cells_per_antigen=args.cells_per_antigen,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    plot_mcav(
        df_test_res["mcav"],
        df_test_res["label"],
        output_path,
        args.threshold,
        args.bins,
    )
    print(
        "Inconclusive: "
        f"{int((df_test_res['dca_state'] == 'inconclusive').sum())}"
    )
    print(f"Plot saved to: {output_path}")


if __name__ == "__main__":
    main()
