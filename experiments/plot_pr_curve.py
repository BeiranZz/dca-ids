from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

DEFAULT_MPLCONFIGDIR = Path("outputs/.mplconfig")
DEFAULT_MPLCONFIGDIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(DEFAULT_MPLCONFIGDIR))
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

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


def _parse_int_list(raw: str | None, default: list[int]) -> list[int]:
    if not raw:
        return list(default)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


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

def plot_pr_curve(
    y_true: pd.Series,
    scores: pd.Series,
    output_path: Path,
) -> float:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    baseline = y_true.mean()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(recall, precision, color="#2a9d8f", linewidth=2, label="DCA")
    ax.axhline(
        baseline,
        color="#e76f51",
        linestyle="--",
        linewidth=1.5,
        label=f"Prevalência {baseline:.3f}",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precisão")
    ax.set_title(f"Curva Precisão-Recall (AP={ap:.3f})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return float(ap)


def plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: pd.Series,
    output_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    plot_confusion_matrix_counts(cm, output_path)


def plot_confusion_matrix_counts(
    cm: np.ndarray,
    output_path: Path,
    title: str = "Matriz de Confusão",
) -> None:

    # Percentagens por linha (normaliza por classe verdadeira).
    row_sums = cm.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    cm_pct = cm / row_sums

    fig, ax = plt.subplots(figsize=(5.6, 4.9), dpi=200)
    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")

    classes = ["Normal", "Ataque"]
    ax.set_xticks([0, 1], labels=classes)
    ax.set_yticks([0, 1], labels=classes)
    ax.set_xlabel("Previsto")
    ax.set_ylabel("Verdadeiro")
    ax.set_title(title)
    ax.set_aspect("equal")

    # Linhas brancas para separar as celulas.
    ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
    ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    max_val = int(cm.max()) if cm.size else 0
    for i in range(2):
        for j in range(2):
            val = int(cm[i, j])
            pct = float(cm_pct[i, j])
            kind = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}[(i, j)]
            text = f"{val}\n({pct:.1%})\n{kind}"
            color = "white" if max_val and val >= max_val * 0.60 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=11, color=color)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.set_ylabel("Nº de amostras", rotation=-90, va="bottom")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate PR curve and confusion matrix for DCA."
    )
    parser.add_argument(
        "--train",
        default="datasets/UNSW_NB15_training-set.csv",
        help=(
            "CSV de calibracao; por omissao, o training set oficial do "
            "UNSW-NB15."
        ),
    )
    parser.add_argument(
        "--test",
        default="datasets/UNSW_NB15_testing-set.csv",
        help="CSV de avaliacao final (UNSW-NB15 testing set oficial).",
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
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
    parser.add_argument("--n-cells", type=int, default=25)
    parser.add_argument("--limiar-mean", type=float, default=3.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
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
        help="Modo de cálculo do MCAV.",
    )
    parser.add_argument(
        "--cm-seeds",
        default="42",
        help="Seeds separadas por vírgulas para agregar a matriz de confusão.",
    )
    parser.add_argument(
        "--out-pr",
        default="outputs/pr_curve.png",
        help="Output path for PR curve.",
    )
    parser.add_argument(
        "--out-cm",
        default="outputs/confusion_matrix.png",
        help="Output path for confusion matrix.",
    )
    args = parser.parse_args()

    train_path = Path(args.train)
    test_path = Path(args.test)
    if not train_path.exists():
        raise FileNotFoundError(f"Train dataset not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test dataset not found: {test_path}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    _strip_columns(train_df)
    _strip_columns(test_df)

    antigen_cols = _parse_cols(args.antigen_cols)
    if antigen_cols:
        _build_antigen_id(train_df, antigen_cols, args.antigen_col)
        _build_antigen_id(test_df, antigen_cols, args.antigen_col)
    else:
        if args.antigen_col not in train_df.columns:
            raise ValueError(
                "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
            )
        if args.antigen_col not in test_df.columns:
            raise ValueError(
                "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
            )

    label_col, benign_label = detect_label_config(
        train_df, args.label_col, args.benign_label
    )
    train_df["label"] = build_labels(train_df, label_col, benign_label)
    if label_col not in test_df.columns:
        raise ValueError(f"Test dataset missing label column: {label_col}")
    test_df["label"] = build_labels(test_df, label_col, benign_label)

    stats = compute_stats(train_df)
    weights = SignalWeights(
        pamp=args.w_pamp,
        danger=args.w_danger,
        safe=args.w_safe,
    )

    df_test_res = run_dca_pipeline(
        test_df.copy(),
        antigen_col=args.antigen_col,
        stats=stats,
        n_cells=args.n_cells,
        limiar_mean=args.limiar_mean,
        limiar_std=args.limiar_std,
        weights=weights,
        seed=42,
        mcav_mode=args.mcav_mode,
        mcav_threshold=args.mcav_threshold,
        min_presentations=args.min_presentations,
        sampling_strategy=args.sampling_strategy,
        cells_per_antigen=args.cells_per_antigen,
    )

    out_pr = Path(args.out_pr)
    out_cm = Path(args.out_cm)
    out_pr.parent.mkdir(parents=True, exist_ok=True)
    out_cm.parent.mkdir(parents=True, exist_ok=True)

    ap = plot_pr_curve(df_test_res["label"], df_test_res["mcav"], out_pr)

    cm_seeds = _parse_int_list(args.cm_seeds, [42])
    cm_total = np.zeros((2, 2), dtype=int)
    inconclusive_total = 0
    for seed in cm_seeds:
        df_cm_res = run_dca_pipeline(
            test_df.copy(),
            antigen_col=args.antigen_col,
            stats=stats,
            n_cells=args.n_cells,
            limiar_mean=args.limiar_mean,
            limiar_std=args.limiar_std,
            weights=weights,
            seed=seed,
            mcav_mode=args.mcav_mode,
            mcav_threshold=args.mcav_threshold,
            min_presentations=args.min_presentations,
            sampling_strategy=args.sampling_strategy,
            cells_per_antigen=args.cells_per_antigen,
        )
        y_pred = df_cm_res["dca_pred"]
        inconclusive_total += int(
            (df_cm_res["dca_state"] == "inconclusive").sum()
        )
        cm_total += confusion_matrix(df_cm_res["label"], y_pred, labels=[0, 1])

    cm_title = "Matriz de Confusão"
    if len(cm_seeds) > 1:
        cm_title = f"Matriz de Confusão Agregada ({len(cm_seeds)} seeds)"
    plot_confusion_matrix_counts(cm_total, out_cm, title=cm_title)

    print(f"PR curve saved: {out_pr} (AP={ap:.3f})")
    print(
        f"Confusion matrix saved: {out_cm} "
        f"(seeds={cm_seeds}, inconclusive={inconclusive_total})"
    )


if __name__ == "__main__":
    main()
