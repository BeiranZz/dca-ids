"""
Recall por familia de ataque (Fase 2c do plano de correcao).

Analise DIAGNOSTICA sobre a configuracao congelada: mantem a tarefa binaria
(benigno vs. ataque) mas reporta, por familia de ataque, quantos fluxos foram
detetados, falhados ou ficaram inconclusivos. Nao altera a selecao de config.

UNSW-NB15: familias em attack_cat (9 familias). CIC-IDS2017: PortScan e DDoS.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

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


def _find_family_col(df: pd.DataFrame, arg: str) -> str:
    if arg != "auto":
        return arg
    lower = {c.lower(): c for c in df.columns}
    for cand in ("attack_cat", "label"):
        if cand in lower:
            return lower[cand]
    raise ValueError("Nao encontrei coluna de familia (attack_cat/Label).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--antigen-cols", default="proto,state,ct_state_ttl")
    parser.add_argument("--antigen-col", default="antigen_id")
    parser.add_argument("--label-col", default="auto")
    parser.add_argument("--benign-label", default="auto")
    parser.add_argument("--family-col", default="auto")
    parser.add_argument("--benign-name", default="auto")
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
    label_col, benign_label = detect_label_config(
        train_df, args.label_col, args.benign_label
    )
    train_df["label"] = build_labels(train_df, label_col, benign_label)
    test_df["label"] = build_labels(test_df, label_col, benign_label)

    family_col = _find_family_col(test_df, args.family_col)
    if args.benign_name != "auto":
        benign_name = args.benign_name
    elif family_col.lower() == "label" and test_df[family_col].dtype == object:
        benign_name = "BENIGN"
    else:
        benign_name = str(benign_label)
    stats = compute_stats(train_df)

    families = [str(f) for f in test_df[family_col].astype(str).unique()]
    # acumular contagens por familia e seed
    per_seed_recall: dict[str, list[float]] = {f: [] for f in families}
    agg_counts: dict[str, dict[str, float]] = {
        f: {"support": 0.0, "detected": 0.0, "missed": 0.0, "inconclusive": 0.0}
        for f in families
    }

    for seed in seeds:
        res = run_dca_pipeline(
            test_df.copy(),
            antigen_col=args.antigen_col,
            stats=stats,
            n_cells=args.n_cells,
            limiar_mean=args.limiar_mean,
            limiar_std=args.limiar_std,
            weights=weights,
            seed=seed,
            mcav_mode="incremental",
            mcav_threshold=args.mcav_threshold,
            min_presentations=args.min_presentations,
            sampling_strategy="random_k",
            cells_per_antigen=args.cells_per_antigen,
        )
        fam = res[family_col].astype(str)
        for f in families:
            mask = fam == f
            support = int(mask.sum())
            detected = int(((res["dca_pred"] == 1) & mask).sum())
            inconclusive = int(((res["dca_state"] == "inconclusive") & mask).sum())
            missed = support - detected - inconclusive
            agg_counts[f]["support"] += support / len(seeds)
            agg_counts[f]["detected"] += detected / len(seeds)
            agg_counts[f]["missed"] += missed / len(seeds)
            agg_counts[f]["inconclusive"] += inconclusive / len(seeds)
            if support > 0:
                per_seed_recall[f].append(detected / support)
        print(f"[{args.tag}] seed {seed} done", flush=True)

    rows = []
    for f in families:
        c = agg_counts[f]
        recalls = per_seed_recall[f]
        recall_mean = sum(recalls) / len(recalls) if recalls else 0.0
        recall_std = (
            (sum((r - recall_mean) ** 2 for r in recalls) / (len(recalls) - 1)) ** 0.5
            if len(recalls) > 1 else 0.0
        )
        rows.append({
            "family": f,
            "is_benign": f == benign_name,
            "support": round(c["support"], 1),
            "detected": round(c["detected"], 1),
            "missed": round(c["missed"], 1),
            "inconclusive": round(c["inconclusive"], 1),
            "detected_rate": round(recall_mean, 4),
            "detected_rate_std": round(recall_std, 4),
        })

    df_out = pd.DataFrame(rows).sort_values(
        ["is_benign", "support"], ascending=[True, False]
    )
    out_csv = args.out or f"outputs/per_family_{args.tag}.csv"
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_csv, index=False)

    print(f"\n=== RECALL POR FAMILIA ({args.tag}) — media de {len(seeds)} seeds ===")
    print("(para benigno, 'detected_rate' = taxa de falsos alertas)")
    print(f"{'familia':>16} | {'suporte':>9} | {'detet.':>8} | {'falh.':>7} | {'incon.':>7} | {'taxa':>6}")
    for _, r in df_out.iterrows():
        tag = "BENIGNO" if r["is_benign"] else ""
        print(
            f"{r['family']:>16} | {r['support']:>9.1f} | {r['detected']:>8.1f} | "
            f"{r['missed']:>7.1f} | {r['inconclusive']:>7.1f} | {r['detected_rate']:>6.3f} {tag}"
        )
    print(f"\nCSV guardado em: {out_csv}")


if __name__ == "__main__":
    main()
