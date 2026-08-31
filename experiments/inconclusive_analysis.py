"""
Analise das decisoes inconclusive (Fase 2b do plano de correcao).

Sobre a configuracao final e o conjunto de teste, reporta:
  - cobertura (percentagem de decisoes conclusivas);
  - metricas calculadas apenas sobre os fluxos conclusivos;
  - reparticao dos inconclusive por classe (benigno vs. ataque);
  - numero de ocorrencias inconclusivas de um antigenio anteriores a sua
    primeira decisao conclusiva.

Diagnostico sobre a configuracao congelada; nao realimenta a selecao.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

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
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--antigen-cols", default="proto,state,ct_state_ttl")
    parser.add_argument("--antigen-col", default="antigen_id")
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
    parser.add_argument("--n-cells", type=int, default=25)
    parser.add_argument("--limiar-mean", type=float, default=3.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
    parser.add_argument("--mcav-threshold", type=float, default=0.60)
    parser.add_argument("--min-presentations", type=int, default=1)
    parser.add_argument("--cells-per-antigen", type=int, default=5)
    parser.add_argument("--seeds", default="42,7,202")
    parser.add_argument("--tag", default="unsw")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    antigen_cols = _parse_cols(args.antigen_cols)
    weights = SignalWeights(pamp=args.w_pamp, danger=args.w_danger, safe=args.w_safe)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    train_df = pd.read_csv(args.train)
    _strip_columns(train_df)
    test_df = pd.read_csv(args.test)
    _strip_columns(test_df)
    if antigen_cols:
        _build_antigen_id(train_df, antigen_cols, args.antigen_col)
        _build_antigen_id(test_df, antigen_cols, args.antigen_col)
    elif (
        args.antigen_col not in train_df.columns
        or args.antigen_col not in test_df.columns
    ):
        raise ValueError(
            "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
        )
    label_col, benign_label = detect_label_config(train_df, "auto", "auto")
    train_df["label"] = build_labels(train_df, label_col, benign_label)
    test_df["label"] = build_labels(test_df, label_col, benign_label)
    stats = compute_stats(train_df)

    cov, incb, inca = [], [], []
    all_p, all_r, all_f1 = [], [], []
    con_p, con_r, con_f1 = [], [], []
    delays_mean, delays_median = [], []
    output_rows: list[dict[str, float | int | str]] = []

    for seed in seeds:
        res = run_dca_pipeline(
            test_df.copy(), antigen_col=args.antigen_col, stats=stats,
            n_cells=args.n_cells, limiar_mean=args.limiar_mean,
            limiar_std=args.limiar_std, weights=weights, seed=seed,
            mcav_mode="incremental", mcav_threshold=args.mcav_threshold,
            min_presentations=args.min_presentations,
            sampling_strategy="random_k", cells_per_antigen=args.cells_per_antigen,
        )
        n = len(res)
        state = res["dca_state"].to_numpy()
        y = res["label"].to_numpy()
        pred = res["dca_pred"].to_numpy()
        conclusive = state != "inconclusive"
        cov.append(conclusive.mean())

        inc_mask = ~conclusive
        inca.append(int((inc_mask & (y == 1)).sum()))
        incb.append(int((inc_mask & (y == 0)).sum()))

        p, r, f1, _ = precision_recall_fscore_support(
            y, pred, average="binary", zero_division=0)
        all_p.append(p); all_r.append(r); all_f1.append(f1)

        p2, r2, f2, _ = precision_recall_fscore_support(
            y[conclusive], pred[conclusive], average="binary", zero_division=0)
        con_p.append(p2); con_r.append(r2); con_f1.append(f2)

        # Ocorrencias inconclusivas anteriores a primeira decisao do antigenio.
        antig = res[args.antigen_col].astype(str).to_numpy()
        leading = defaultdict(int)
        decided = set()
        delays = []
        for a, st in zip(antig, state):
            if a in decided:
                continue
            if st == "inconclusive":
                leading[a] += 1
            else:
                delays.append(leading[a])
                decided.add(a)
        s = pd.Series(delays) if delays else pd.Series([0])
        delays_mean.append(float(s.mean()))
        delays_median.append(float(s.median()))
        output_rows.append({
            "dataset": args.tag,
            "seed": seed,
            "rows": n,
            "coverage": float(conclusive.mean()),
            "inconclusive_benign": int((inc_mask & (y == 0)).sum()),
            "inconclusive_attack": int((inc_mask & (y == 1)).sum()),
            "precision_all": float(p),
            "recall_all": float(r),
            "f1_all": float(f1),
            "precision_conclusive": float(p2),
            "recall_conclusive": float(r2),
            "f1_conclusive": float(f2),
            "leading_inconclusive_mean": float(s.mean()),
            "leading_inconclusive_median": float(s.median()),
            "antigens_reaching_conclusion": int(len(delays)),
        })
        print(f"[{args.tag}] seed {seed} done", flush=True)

    def ms(v: list[float]) -> str:
        m = sum(v) / len(v)
        sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 if len(v) > 1 else 0.0
        return f"{m:.4f}+/-{sd:.4f}"

    print(f"\n=== INCONCLUSIVE ({args.tag}, media de {len(seeds)} seeds) ===")
    print(f"cobertura (conclusivos):        {ms(cov)}")
    print(f"inconclusive benignos (medio):  {sum(incb)/len(incb):.1f}")
    print(f"inconclusive ataque (medio):    {sum(inca)/len(inca):.1f}")
    print(f"metricas TODAS: P={ms(all_p)} R={ms(all_r)} F1={ms(all_f1)}")
    print(f"metricas SO-CONCLUSIVOS: P={ms(con_p)} R={ms(con_r)} F1={ms(con_f1)}")
    print(
        "ocorrencias inconclusivas antes da 1a decisao/antigenio: "
        f"media={ms(delays_mean)} mediana={ms(delays_median)}"
    )

    out_path = Path(args.out or f"outputs/inconclusive_analysis_{args.tag}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(out_path, index=False)
    print(f"CSV guardado em: {out_path}")


if __name__ == "__main__":
    main()
