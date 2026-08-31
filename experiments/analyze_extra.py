from __future__ import annotations

"""
Analises complementares para o relatorio (nao alteram os resultados oficiais).

Gera, para uma configuracao final ja escolhida:
  1. Matriz de confusao no teste e taxa de falsos positivos (FP-rate).
  2. FP-rate na validacao interna (para comparar com o teste).
  3. Falsos positivos agregados por antigenio (grupos que mais alertas geram).
  4. Breakdown das decisoes inconclusive por classe verdadeira.
  5. Baseline de sinais aleatorios (mesmo DCA, sinais substituidos por ruido).

Escreve um resumo em markdown e imprime os numeros principais.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from dca.core import DCA, SignalWeights
from dca.pipeline import (
    classify_mcav,
    run_dca_pipeline,
    state_to_binary_prediction,
)
from experiments.evaluate_dca import (
    _build_antigen_id,
    _parse_cols,
    build_labels,
    compute_stats,
    detect_label_config,
)


def _strip_columns(df: pd.DataFrame) -> None:
    df.columns = [str(c).strip() for c in df.columns]


def _cm_rates(y_true, y_pred) -> tuple[int, int, int, int, float]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    fp_rate = fp / (fp + tn) if (fp + tn) else 0.0
    return tn, fp, fn, tp, fp_rate


def _metrics(y_true, y_pred, scores) -> dict[str, float]:
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return {
        "precision": float(p),
        "recall": float(r),
        "f1": float(f1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "ap": float(average_precision_score(y_true, scores)),
    }


def _random_signal_baseline(
    df: pd.DataFrame,
    antigen_col: str,
    threshold: float,
    weights: SignalWeights,
    n_cells: int,
    limiar_mean: float,
    limiar_std: float,
    seed: int,
    min_presentations: int,
    cells_per_antigen: int,
) -> dict[str, float]:
    """Mesmo DCA, mas os sinais PAMP/Danger/Safe sao ruido uniforme [0,1]."""
    rng = np.random.default_rng(seed)
    dca = DCA(
        n_cells=n_cells,
        limiar_mean=limiar_mean,
        limiar_std=limiar_std,
        weights=weights,
        seed=seed,
        sampling_strategy="random_k",
        cells_per_antigen=cells_per_antigen,
    )
    antigens = df[antigen_col].astype(str).tolist()
    y_true = df["label"].tolist()
    n = len(antigens)
    noise = rng.random((n, 3))
    preds: list[int] = []
    scores: list[float] = []
    for i in range(n):
        signals = {
            "pamp": float(noise[i, 0]),
            "danger": float(noise[i, 1]),
            "safe": float(noise[i, 2]),
        }
        dca.feed(signals, antigens[i])
        score = dca.mcav_for(antigens[i])
        presentations = dca.presentation_count_for(antigens[i])
        state = classify_mcav(score, presentations, threshold, min_presentations)
        preds.append(state_to_binary_prediction(state))
        scores.append(score)
    return _metrics(y_true, preds, scores)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analises complementares do DCA.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--label-col", default="auto")
    parser.add_argument("--benign-label", default="auto")
    parser.add_argument("--antigen-cols", required=True)
    parser.add_argument("--antigen-col", default="antigen_id")
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=1.0)
    parser.add_argument("--w-safe", type=float, default=1.0)
    parser.add_argument("--n-cells", type=int, default=50)
    parser.add_argument("--limiar-mean", type=float, default=5.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
    parser.add_argument("--mcav-threshold", type=float, default=0.60)
    parser.add_argument("--min-presentations", type=int, default=1)
    parser.add_argument("--cells-per-antigen", type=int, default=5)
    parser.add_argument("--validation-size", type=float, default=0.25)
    parser.add_argument("--split-seed", type=int, default=123)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-antigens", type=int, default=12)
    parser.add_argument(
        "--skip-internal",
        action="store_true",
        help="Nao correr a validacao interna (FP-rate).",
    )
    parser.add_argument(
        "--skip-random",
        action="store_true",
        help="Nao correr o baseline de sinais aleatorios.",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    weights = SignalWeights(pamp=args.w_pamp, danger=args.w_danger, safe=args.w_safe)
    antigen_cols = _parse_cols(args.antigen_cols)
    antigen_col = args.antigen_col

    print("A carregar dados...")
    train_df = pd.read_csv(args.train)
    test_df = pd.read_csv(args.test)
    _strip_columns(train_df)
    _strip_columns(test_df)

    label_col, benign_label = detect_label_config(
        train_df, args.label_col, args.benign_label
    )
    _build_antigen_id(train_df, antigen_cols, antigen_col)
    _build_antigen_id(test_df, antigen_cols, antigen_col)
    train_df["label"] = build_labels(train_df, label_col, benign_label)
    test_df["label"] = build_labels(test_df, label_col, benign_label)

    stats = compute_stats(train_df)

    common = dict(
        antigen_col=antigen_col,
        n_cells=args.n_cells,
        limiar_mean=args.limiar_mean,
        limiar_std=args.limiar_std,
        weights=weights,
        mcav_mode="incremental",
        mcav_threshold=args.mcav_threshold,
        min_presentations=args.min_presentations,
        sampling_strategy="random_k",
        cells_per_antigen=args.cells_per_antigen,
    )

    # 1) Corrida no teste (seed unica para analise)
    print("DCA no teste...")
    res = run_dca_pipeline(test_df.copy(), stats=stats, seed=args.seed, **common)
    tn, fp, fn, tp, fp_rate = _cm_rates(res["label"], res["dca_pred"])
    base_rate = float(res["label"].mean())

    # 3) FP por antigenio
    grp = res.groupby(antigen_col).agg(
        n=("label", "size"),
        attacks=("label", "sum"),
        mean_mcav=("mcav", "mean"),
    )
    grp["attack_rate"] = grp["attacks"] / grp["n"]
    fp_mask = (res["label"] == 0) & (res["dca_pred"] == 1)
    fp_by = (
        res[fp_mask]
        .groupby(antigen_col)
        .size()
        .sort_values(ascending=False)
        .head(args.top_antigens)
    )
    fp_table = grp.loc[fp_by.index].copy()
    fp_table["fp"] = fp_by
    fp_total = int(fp_mask.sum())

    # 4) Inconclusive por classe
    inc = res[res["dca_state"] == "inconclusive"]
    inc_total = int(len(inc))
    inc_attacks = int((inc["label"] == 1).sum())
    inc_normals = int((inc["label"] == 0).sum())

    # 2) FP-rate na validacao interna (split estratificado)
    itn = ifp = ifn = itp = 0
    ifp_rate = int_base_rate = None
    if not args.skip_internal:
        print("DCA na validacao interna...")
        cal_idx, val_idx = train_test_split(
            train_df.index,
            test_size=args.validation_size,
            random_state=args.split_seed,
            stratify=train_df["label"],
        )
        # sort_index repoe a ordem original do ficheiro (o DCA incremental
        # depende da ordem); mesma convencao usada no plot_threshold_sweep.
        cal_df = train_df.loc[cal_idx].sort_index()
        val_df = train_df.loc[val_idx].sort_index()
        stats_int = compute_stats(cal_df)
        res_val = run_dca_pipeline(val_df.copy(), stats=stats_int, seed=args.seed, **common)
        itn, ifp, ifn, itp, ifp_rate = _cm_rates(res_val["label"], res_val["dca_pred"])
        int_base_rate = float(val_df["label"].mean())

    # 5) Baseline de sinais aleatorios (opcional)
    rand_metrics = None
    if not args.skip_random:
        print("Baseline de sinais aleatorios...")
        rand_metrics = _random_signal_baseline(
            test_df,
            antigen_col=antigen_col,
            threshold=args.mcav_threshold,
            weights=weights,
            n_cells=args.n_cells,
            limiar_mean=args.limiar_mean,
            limiar_std=args.limiar_std,
            seed=args.seed,
            min_presentations=args.min_presentations,
            cells_per_antigen=args.cells_per_antigen,
        )
    real_metrics = _metrics(res["label"], res["dca_pred"], res["mcav"])

    # ----- Output -----
    lines: list[str] = []
    lines.append(f"# Analises complementares - {Path(args.test).name}")
    lines.append("")
    lines.append(f"- Antigenio: `{args.antigen_cols}` | pesos "
                 f"{args.w_pamp}/{args.w_danger}/{args.w_safe} | limiar "
                 f"{args.mcav_threshold} | min_presentations {args.min_presentations}")
    lines.append(f"- Seed de analise: {args.seed}")
    lines.append("")
    lines.append("## 1-2. FP-rate: teste vs validacao interna")
    lines.append("")
    lines.append("| Conjunto | Base rate | TN | FP | FN | TP | FP-rate (FP/(FP+TN)) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    if ifp_rate is not None:
        lines.append(f"| Validacao interna | {int_base_rate:.3f} | {itn} | {ifp} | {ifn} | {itp} | {ifp_rate:.3f} |")
    lines.append(f"| Teste oficial | {base_rate:.3f} | {tn} | {fp} | {fn} | {tp} | {fp_rate:.3f} |")
    lines.append("")
    lines.append("## 3. Falsos positivos por antigenio (top)")
    lines.append("")
    lines.append("| Antigenio | FP | n (teste) | attack_rate | MCAV medio |")
    lines.append("|---|---:|---:|---:|---:|")
    for ag, r in fp_table.iterrows():
        lines.append(
            f"| `{ag}` | {int(r['fp'])} | {int(r['n'])} | {r['attack_rate']:.3f} | {r['mean_mcav']:.3f} |"
        )
    lines.append("")
    lines.append(f"Total de FP no teste (seed {args.seed}): {fp_total}. "
                 f"Os {args.top_antigens} grupos acima concentram "
                 f"{int(fp_table['fp'].sum())} FP "
                 f"({100.0*fp_table['fp'].sum()/max(1,fp_total):.1f}% dos FP).")
    lines.append("")
    lines.append("## 4. Decisoes inconclusive por classe (teste)")
    lines.append("")
    lines.append(f"- Total inconclusive: {inc_total} "
                 f"({100.0*inc_total/len(res):.2f}% dos fluxos)")
    lines.append(f"- Inconclusive que eram ataque (viram FN): {inc_attacks}")
    lines.append(f"- Inconclusive que eram normais (viram TN): {inc_normals}")
    lines.append("")
    lines.append("## 5. Baseline de sinais aleatorios vs sinais reais (teste)")
    lines.append("")
    lines.append("| Sinais | Precision | Recall | F1 | Accuracy | AP |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(f"| Reais (DCA final) | {real_metrics['precision']:.3f} | {real_metrics['recall']:.3f} | {real_metrics['f1']:.3f} | {real_metrics['accuracy']:.3f} | {real_metrics['ap']:.3f} |")
    if rand_metrics is not None:
        lines.append(f"| Aleatorios (ruido) | {rand_metrics['precision']:.3f} | {rand_metrics['recall']:.3f} | {rand_metrics['f1']:.3f} | {rand_metrics['accuracy']:.3f} | {rand_metrics['ap']:.3f} |")
    lines.append(f"| Piso de prevalencia | {base_rate:.3f} | 1.000 | {2*base_rate/(1+base_rate):.3f} | {base_rate:.3f} | {base_rate:.3f} |")
    lines.append("")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\n[ok] Resumo escrito em {out_path}")


if __name__ == "__main__":
    main()
