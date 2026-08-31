from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from experiments.evaluate_dca import build_labels, detect_label_config


def _strip_columns(df: pd.DataFrame) -> None:
    df.columns = [str(c).strip() for c in df.columns]


def _compute_edges(series: pd.Series, bins: int) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).dropna()
    values = values.clip(lower=0)
    if values.empty:
        raise ValueError("Sem valores válidos para binning.")

    log_vals = np.log1p(values)
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(log_vals, quantiles))
    if len(edges) < 3:
        edges = np.linspace(log_vals.min(), log_vals.max(), 3)
    return edges


def _apply_bins(
    df: pd.DataFrame,
    column: str,
    edges: np.ndarray,
    out_col: str,
) -> None:
    values = pd.to_numeric(df[column], errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan).fillna(0).clip(lower=0)
    log_vals = np.log1p(values)
    bins = pd.cut(log_vals, bins=edges, include_lowest=True, labels=False)
    df[out_col] = bins.fillna(-1).astype(int).astype(str)


def _internal_calibration_indices(
    df: pd.DataFrame,
    validation_size: float,
    split_seed: int,
    label_col: str,
    benign_label: str,
) -> pd.Index:
    if validation_size == 0.0:
        return df.index
    if validation_size < 0.0 or validation_size >= 1.0:
        raise ValueError("validation_size deve estar no intervalo [0, 1).")

    resolved_label_col, resolved_benign_label = detect_label_config(
        df, label_col, benign_label
    )
    labels = build_labels(df, resolved_label_col, resolved_benign_label)
    calibration_idx, _ = train_test_split(
        df.index,
        test_size=validation_size,
        stratify=labels,
        random_state=split_seed,
    )
    return pd.Index(calibration_idx)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cria uma coluna discretizada no CIC-IDS2017 (ex.: Flow Duration)."
    )
    parser.add_argument(
        "--train",
        default="datasets/CIC2017_train.csv",
        help="CSV de calibracao do CIC-IDS2017.",
    )
    parser.add_argument(
        "--test",
        default="datasets/CIC2017_test.csv",
        help="CSV de avaliacao do CIC-IDS2017.",
    )
    parser.add_argument(
        "--col",
        default="Flow Duration",
        help="Coluna a discretizar (ex.: Flow Duration).",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=5,
        help="Numero de bins (quantis).",
    )
    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.25,
        help=(
            "Proporcao reservada para validacao interna. Quando maior que zero, "
            "os quantis sao ajustados apenas na calibracao interna."
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=123,
        help="Seed da divisao interna, igual a calibrate_dca.",
    )
    parser.add_argument("--label-col", default="auto")
    parser.add_argument("--benign-label", default="auto")
    parser.add_argument(
        "--out-col",
        default="flowdur_bin",
        help="Nome da nova coluna.",
    )
    parser.add_argument(
        "--out-train",
        default="datasets/CIC2017_train_durbin.csv",
        help="CSV de calibracao com a coluna discretizada.",
    )
    parser.add_argument(
        "--out-test",
        default="datasets/CIC2017_test_durbin.csv",
        help="CSV de avaliacao com a coluna discretizada.",
    )
    parser.add_argument(
        "--edges-out",
        default="",
        help="CSV opcional onde sao registados os limites ajustados.",
    )
    args = parser.parse_args()

    train_path = Path(args.train)
    test_path = Path(args.test)
    if not train_path.exists():
        raise FileNotFoundError(train_path)
    if not test_path.exists():
        raise FileNotFoundError(test_path)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    _strip_columns(train_df)
    _strip_columns(test_df)

    if args.col not in train_df.columns:
        raise ValueError(f"Coluna '{args.col}' não existe na calibração.")
    if args.col not in test_df.columns:
        raise ValueError(f"Coluna '{args.col}' não existe na avaliação.")

    fit_idx = _internal_calibration_indices(
        train_df,
        validation_size=args.validation_size,
        split_seed=args.split_seed,
        label_col=args.label_col,
        benign_label=args.benign_label,
    )
    edges = _compute_edges(train_df.loc[fit_idx, args.col], args.bins)
    _apply_bins(train_df, args.col, edges, args.out_col)
    _apply_bins(test_df, args.col, edges, args.out_col)

    out_train = Path(args.out_train)
    out_test = Path(args.out_test)
    out_train.parent.mkdir(parents=True, exist_ok=True)
    out_test.parent.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(out_train, index=False)
    test_df.to_csv(out_test, index=False)

    if args.edges_out:
        edges_out = Path(args.edges_out)
        edges_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "edge_index": np.arange(len(edges)),
                "log1p_edge": edges,
                "original_scale_edge": np.expm1(edges),
                "fit_rows": len(fit_idx),
                "validation_size": args.validation_size,
                "split_seed": args.split_seed,
            }
        ).to_csv(edges_out, index=False)
        print(f"Saved edges: {edges_out}")

    print(f"Saved calibration: {out_train}")
    print(f"Saved evaluation:  {out_test}")
    print(
        "Rows used to fit bins: "
        f"{len(fit_idx)} of {len(train_df)} "
        f"(validation_size={args.validation_size})"
    )
    print("Bins (calibration file):")
    print(train_df[args.out_col].value_counts().sort_index())


if __name__ == "__main__":
    main()
