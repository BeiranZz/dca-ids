"""
Sensibilidade da avaliacao do CIC-IDS2017 a diferentes divisoes estratificadas.

Mantem a configuracao final congelada e re-divide o agregado de tres capturas
provenientes de dois dias com varias seeds (70/30 estratificado pela classe
original, como no pipeline de preparacao). Cada repeticao altera a pertenenca
dos registos, a ordem resultante e as estatisticas de normalizacao ajustadas na
calibracao. Mede, por isso, a sensibilidade ao procedimento de divisao como um
todo. E um diagnostico e nao altera a configuracao.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", default="datasets/CIC2017_3days.csv")
    parser.add_argument("--antigen-cols", default="Destination Port")
    parser.add_argument("--antigen-col", default="antigen_id")
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=1.0)
    parser.add_argument("--w-safe", type=float, default=2.0)
    parser.add_argument("--n-cells", type=int, default=50)
    parser.add_argument("--limiar-mean", type=float, default=5.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
    parser.add_argument("--mcav-threshold", type=float, default=0.60)
    parser.add_argument("--min-presentations", type=int, default=10)
    parser.add_argument("--cells-per-antigen", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--split-seeds", default="42,7,202")
    parser.add_argument("--dca-seed", type=int, default=42)
    parser.add_argument("--out", default="outputs/split_sensitivity_cic.csv")
    args = parser.parse_args()

    antigen_cols = _parse_cols(args.antigen_cols)
    weights = SignalWeights(pamp=args.w_pamp, danger=args.w_danger, safe=args.w_safe)
    split_seeds = [int(s) for s in args.split_seeds.split(",") if s.strip()]

    full = pd.read_csv(args.aggregate)
    _strip_columns(full)
    _build_antigen_id(full, antigen_cols, args.antigen_col)
    label_col, benign_label = detect_label_config(full, "auto", "auto")
    stratification_labels = full[label_col].astype(str)
    full["label"] = build_labels(full, label_col, benign_label)
    print(f"agregado: {len(full)} linhas | base rate: {full['label'].mean():.3f}", flush=True)

    rows = []
    for sseed in split_seeds:
        train_df, test_df = train_test_split(
            full, test_size=args.test_size,
            random_state=sseed, stratify=stratification_labels,
        )
        stats = compute_stats(train_df)
        res = run_dca_pipeline(
            test_df.copy(), antigen_col=args.antigen_col, stats=stats,
            n_cells=args.n_cells, limiar_mean=args.limiar_mean,
            limiar_std=args.limiar_std, weights=weights, seed=args.dca_seed,
            mcav_mode="incremental", mcav_threshold=args.mcav_threshold,
            min_presentations=args.min_presentations,
            sampling_strategy="random_k", cells_per_antigen=args.cells_per_antigen,
        )
        y = res["label"].to_numpy()
        pred = res["dca_pred"].to_numpy()
        p, r, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        acc = accuracy_score(y, pred)
        ap = average_precision_score(y, res["mcav"].to_numpy())
        cm = confusion_matrix(y, pred, labels=[0, 1])
        cov = float((res["dca_state"] != "inconclusive").mean())
        rows.append({
            "split_seed": sseed, "test_rows": len(test_df),
            "stratification": label_col,
            "base_rate": round(float(y.mean()), 4),
            "precision": round(float(p), 4), "recall": round(float(r), 4),
            "f1": round(float(f1), 4), "accuracy": round(float(acc), 4),
            "ap": round(float(ap), 4), "coverage": round(cov, 4),
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        })
        print(f"[split {sseed}] P={p:.3f} R={r:.3f} F1={f1:.3f} AP={ap:.3f} cov={cov:.3f}", flush=True)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print("\n=== SENSIBILIDADE A DIVISOES (CIC, config final, dca-seed fixo) ===")
    for col in ["precision", "recall", "f1", "ap", "coverage"]:
        v = df[col]
        print(f"{col:>10}: media={v.mean():.4f} desvio={v.std(ddof=1):.4f} "
              f"min={v.min():.4f} max={v.max():.4f}")
    print(f"\nCSV guardado em: {args.out}")


if __name__ == "__main__":
    main()
