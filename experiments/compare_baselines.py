from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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


def _compute_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    y_score: pd.Series,
) -> dict[str, float]:
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "ap": float(average_precision_score(y_true, y_score)),
    }


def _build_feature_sets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    drop_cols = {label_col, "label", "attack_cat"}
    feature_cols = [c for c in train_df.columns if c not in drop_cols]
    return train_df[feature_cols].copy(), test_df[feature_cols].copy()


def _build_logistic_pipeline(
    x_train: pd.DataFrame,
    seed: int,
) -> Pipeline:
    num_cols = [c for c in x_train.columns if x_train[c].dtype != "object"]
    cat_cols = [c for c in x_train.columns if x_train[c].dtype == "object"]

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    model = LogisticRegression(
        solver="saga",
        max_iter=800,
        random_state=seed,
    )
    return Pipeline(steps=[("pre", pre), ("model", model)])


def _build_rf_pipeline(
    x_train: pd.DataFrame,
    seed: int,
) -> Pipeline:
    num_cols = [c for c in x_train.columns if x_train[c].dtype != "object"]
    cat_cols = [c for c in x_train.columns if x_train[c].dtype == "object"]

    pre = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    return Pipeline(steps=[("pre", pre), ("model", model)])


def _to_mean_std(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    parts = []
    for metric in metrics:
        part = (
            df.groupby("model")[metric]
            .agg(["mean", "std"])
            .rename(columns={"mean": f"{metric}_mean", "std": f"{metric}_std"})
        )
        parts.append(part)
    return pd.concat(parts, axis=1).reset_index()


def _format_md(summary_df: pd.DataFrame, metrics: list[str]) -> str:
    lines = []
    lines.append("# Baselines vs DCA (UNSW-NB15)")
    lines.append("")
    lines.append("| Modelo | Precision | Recall | F1 | Accuracy | AP |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, row in summary_df.iterrows():
        vals = []
        for metric in metrics:
            mean_v = row[f"{metric}_mean"]
            std_v = row[f"{metric}_std"]
            vals.append(f"{mean_v:.3f} +- {std_v:.3f}")
        lines.append(
            f"| {row['model']} | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} | {vals[4]} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara baselines (LogisticRegression e RandomForest) com DCA."
    )
    parser.add_argument(
        "--train",
        default="datasets/UNSW_NB15_training-set.csv",
    )
    parser.add_argument(
        "--test",
        default="datasets/UNSW_NB15_testing-set.csv",
    )
    parser.add_argument("--label-col", default="auto")
    parser.add_argument("--benign-label", default="auto")
    parser.add_argument("--seeds", default="42,7,202")
    parser.add_argument("--antigen-col", default="antigen_id")
    parser.add_argument("--antigen-cols", default="proto,service,state")
    parser.add_argument("--mcav-threshold", type=float, default=0.3)
    parser.add_argument("--n-cells", type=int, default=50)
    parser.add_argument("--limiar-mean", type=float, default=5.0)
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
        help="Modo de cálculo do MCAV no DCA.",
    )
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
    parser.add_argument(
        "--out-per-seed",
        default="outputs/baselines_vs_dca_unsw_per_seed.csv",
    )
    parser.add_argument(
        "--out-summary",
        default="outputs/baselines_vs_dca_unsw_summary.csv",
    )
    parser.add_argument(
        "--out-md",
        default="outputs/baselines_vs_dca_unsw.md",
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

    label_col, benign_label = detect_label_config(
        train_df,
        args.label_col,
        args.benign_label,
    )
    train_df["label"] = build_labels(train_df, label_col, benign_label)
    if label_col not in test_df.columns:
        raise ValueError(f"Missing label column in test set: {label_col}")
    test_df["label"] = build_labels(test_df, label_col, benign_label)

    antigen_cols = _parse_cols(args.antigen_cols)
    if antigen_cols:
        _build_antigen_id(train_df, antigen_cols, args.antigen_col)
        _build_antigen_id(test_df, antigen_cols, args.antigen_col)
    elif args.antigen_col not in train_df.columns or args.antigen_col not in test_df.columns:
        raise ValueError(
            "antigen-col not found. Provide --antigen-cols or an existing antigen column."
        )

    x_train, x_test = _build_feature_sets(train_df, test_df, label_col)
    y_train = train_df["label"]
    y_test = test_df["label"]

    seeds = _parse_int_list(args.seeds, [42, 7, 202])
    weights = SignalWeights(
        pamp=args.w_pamp,
        danger=args.w_danger,
        safe=args.w_safe,
    )
    stats = compute_stats(train_df)

    rows: list[dict[str, float | int | str]] = []

    for seed in seeds:
        # Logistic Regression
        logit = _build_logistic_pipeline(x_train, seed)
        logit.fit(x_train, y_train)
        logit_proba = pd.Series(logit.predict_proba(x_test)[:, 1], index=y_test.index)
        logit_pred = (logit_proba >= 0.5).astype(int)
        logit_metrics = _compute_metrics(y_test, logit_pred, logit_proba)
        rows.append(
            {
                "model": "LogisticRegression",
                "seed": seed,
                "inconclusive": 0,
                **logit_metrics,
            }
        )

        # Random Forest
        rf = _build_rf_pipeline(x_train, seed)
        rf.fit(x_train, y_train)
        rf_proba = pd.Series(rf.predict_proba(x_test)[:, 1], index=y_test.index)
        rf_pred = (rf_proba >= 0.5).astype(int)
        rf_metrics = _compute_metrics(y_test, rf_pred, rf_proba)
        rows.append(
            {
                "model": "RandomForest",
                "seed": seed,
                "inconclusive": 0,
                **rf_metrics,
            }
        )

        # DCA
        test_res = run_dca_pipeline(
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
        dca_score = test_res["mcav"]
        dca_pred = test_res["dca_pred"]
        dca_metrics = _compute_metrics(test_res["label"], dca_pred, dca_score)
        dca_inconclusive = int((test_res["dca_state"] == "inconclusive").sum())
        rows.append(
            {
                "model": "DCA",
                "seed": seed,
                "inconclusive": dca_inconclusive,
                **dca_metrics,
            }
        )

        print(
            f"seed={seed} | "
            f"logit F1={logit_metrics['f1']:.3f} | "
            f"rf F1={rf_metrics['f1']:.3f} | "
            f"dca F1={dca_metrics['f1']:.3f} | "
            f"dca inc={dca_inconclusive}"
        )

    metrics = ["precision", "recall", "f1", "accuracy", "ap"]
    per_seed_df = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
    summary_df = _to_mean_std(per_seed_df, metrics).sort_values("model").reset_index(drop=True)

    out_per_seed = Path(args.out_per_seed)
    out_summary = Path(args.out_summary)
    out_md = Path(args.out_md)
    out_per_seed.parent.mkdir(parents=True, exist_ok=True)
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)

    per_seed_df.to_csv(out_per_seed, index=False)
    summary_df.to_csv(out_summary, index=False)
    out_md.write_text(_format_md(summary_df, metrics), encoding="utf-8")

    print("\nSummary (mean +- std):")
    for _, row in summary_df.iterrows():
        print(
            f"{row['model']}: "
            f"P={row['precision_mean']:.3f}+-{row['precision_std']:.3f} "
            f"R={row['recall_mean']:.3f}+-{row['recall_std']:.3f} "
            f"F1={row['f1_mean']:.3f}+-{row['f1_std']:.3f} "
            f"Acc={row['accuracy_mean']:.3f}+-{row['accuracy_std']:.3f} "
            f"AP={row['ap_mean']:.3f}+-{row['ap_std']:.3f}"
        )
    print(f"\nSaved: {out_per_seed}")
    print(f"Saved: {out_summary}")
    print(f"Saved: {out_md}")


if __name__ == "__main__":
    main()
