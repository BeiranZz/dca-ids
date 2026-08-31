"""
Ablacao dos sinais PAMP no UNSW-NB15 (Fase 3a do plano de correcao).

Avalia, SO na validacao interna (mesma divisao da calibracao: 25%,
split-seed 123, sort_index), o efeito de manter/remover os componentes
discretos do PAMP, mantendo Danger e Safe iguais:

  - full       : PAMP atual (ct_flw_http_mthd + is_ftp_login + ct_ftp_cmd)
  - http_only  : apenas ct_flw_http_mthd
  - ftp_only   : apenas is_ftp_login + ct_ftp_cmd
  - no_pamp    : sem PAMP (pamp=0)

Para evitar favorecer a formulacao original, o limiar MCAV e novamente
calibrado para cada variante. Nao toca no conjunto de teste oficial.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from dca.core import SignalWeights
from dca.pipeline import classify_mcav, state_to_binary_prediction
from dca.signals import _clamp_01, _to_int, extract_signals_row
from experiments.control_contribution import _binary_metrics, _run_dca
from experiments.evaluate_dca import (
    _build_antigen_id,
    _parse_cols,
    _strip_columns,
    build_labels,
    compute_stats,
    detect_label_config,
)

VARIANTS = ("full", "http_only", "ftp_only", "no_pamp")


def _parse_thresholds(raw: str) -> list[float]:
    thresholds = [float(value.strip()) for value in raw.split(",") if value.strip()]
    if not thresholds:
        raise ValueError("Deve ser indicado pelo menos um limiar MCAV.")
    if any(value < 0.0 or value > 1.0 for value in thresholds):
        raise ValueError("Os limiares MCAV devem pertencer ao intervalo [0, 1].")
    return thresholds


def _pamp_for(row: dict, variant: str) -> float:
    http = _to_int(row.get("ct_flw_http_mthd", 0)) > 0
    ftplogin = _to_int(row.get("is_ftp_login", 0)) > 0
    ftpcmd = _to_int(row.get("ct_ftp_cmd", 0)) > 0
    p = 0.0
    if variant in ("full", "http_only") and http:
        p += 0.4
    if variant in ("full", "ftp_only"):
        if ftplogin:
            p += 0.2
        if ftpcmd:
            p += 0.2
    return _clamp_01(p)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", default="datasets/UNSW_NB15_training-set.csv")
    parser.add_argument("--validation-size", type=float, default=0.25)
    parser.add_argument("--split-seed", type=int, default=123)
    parser.add_argument("--antigen-cols", default="proto,state,ct_state_ttl")
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
    parser.add_argument("--n-cells", type=int, default=25)
    parser.add_argument("--limiar-mean", type=float, default=3.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
    parser.add_argument(
        "--thresholds",
        default=(
            "0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,"
            "0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90"
        ),
    )
    parser.add_argument("--min-presentations", type=int, default=1)
    parser.add_argument("--cells-per-antigen", type=int, default=5)
    parser.add_argument("--seeds", default="42,7,202")
    parser.add_argument("--out", default="outputs/pamp_ablation_unsw_internal_validation.csv")
    parser.add_argument(
        "--summary-out",
        default="outputs/pamp_ablation_unsw_internal_validation_summary.csv",
    )
    args = parser.parse_args()

    antigen_cols = _parse_cols(args.antigen_cols)
    weights = SignalWeights(pamp=args.w_pamp, danger=args.w_danger, safe=args.w_safe)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    thresholds = _parse_thresholds(args.thresholds)

    df = pd.read_csv(args.calibration)
    _strip_columns(df)
    label_col, benign_label = detect_label_config(df, "auto", "auto")
    df["label"] = build_labels(df, label_col, benign_label)

    cal_idx, val_idx = train_test_split(
        df.index, test_size=args.validation_size,
        stratify=df["label"], random_state=args.split_seed,
    )
    cal_df = df.loc[cal_idx].sort_index().copy()
    val_df = df.loc[val_idx].sort_index().copy()
    _build_antigen_id(val_df, antigen_cols, "antigen_id")
    stats = compute_stats(cal_df)

    antigens = val_df["antigen_id"].astype(str).tolist()
    labels = [int(x) for x in val_df["label"].tolist()]
    records = val_df.to_dict("records")
    print(f"Split interno: calibracao={len(cal_df)} validacao={len(val_df)} "
          f"base_rate={sum(labels)/len(labels):.3f}", flush=True)

    real_sig = [extract_signals_row(r, stats) for r in records]
    common = dict(
        weights=weights, n_cells=args.n_cells, limiar_mean=args.limiar_mean,
        limiar_std=args.limiar_std, threshold=thresholds[0],
        min_presentations=args.min_presentations,
        cells_per_antigen=args.cells_per_antigen,
    )

    rows: list[dict] = []
    for variant in VARIANTS:
        sig_v = [dict(s, pamp=_pamp_for(r, variant)) for s, r in zip(real_sig, records)]
        n_active = sum(1 for s in sig_v if s["pamp"] > 0)
        for seed in seeds:
            sc, _, _, presentation_counts = _run_dca(
                sig_v, antigens, seed=seed, **common
            )
            for threshold in thresholds:
                states = [
                    classify_mcav(
                        score,
                        presentations,
                        threshold,
                        args.min_presentations,
                    )
                    for score, presentations in zip(sc, presentation_counts)
                ]
                predictions = [state_to_binary_prediction(state) for state in states]
                m = _binary_metrics(labels, predictions, sc, states)
                m.update({
                    "variant": variant,
                    "seed": float(seed),
                    "mcav_threshold": threshold,
                    "pamp_active": n_active,
                })
                rows.append(m)
        print(f"[{variant}] done (pamp ativo em {n_active} fluxos)", flush=True)

    df_raw = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(args.out, index=False)

    grouped = (
        df_raw.groupby(["variant", "mcav_threshold"], as_index=False)
        .agg(
            precision=("precision", "mean"),
            recall=("recall", "mean"),
            f1=("f1", "mean"),
            f1_std=("f1", "std"),
            accuracy=("accuracy", "mean"),
            ap=("ap", "mean"),
            inconclusive=("inconclusive", "mean"),
            pamp_active=("pamp_active", "first"),
        )
    )
    best_rows = []
    for variant in VARIANTS:
        candidates = grouped[grouped["variant"] == variant].sort_values(
            ["f1", "precision", "mcav_threshold"],
            ascending=[False, False, True],
        )
        best_rows.append(candidates.iloc[0])
    summary = pd.DataFrame(best_rows).reset_index(drop=True)
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.summary_out, index=False)

    print("\n=== ABLACAO PAMP (melhor limiar por variante) ===")
    print(summary.to_string(index=False))
    print(f"\nResultados completos: {args.out}")
    print(f"Resumo: {args.summary_out}")


if __name__ == "__main__":
    main()
