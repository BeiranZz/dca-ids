"""
Controlos de contribuicao para o DCA.

Separa o contributo dos SINAIS, do ANTIGENIO e da ORDEM de processamento,
executando a mesma dinamica celular sob variantes controladas:

  - incremental_official : sinais reais na ordem do ficheiro
  - batch_official       : MCAV final, mantendo a ordem do ficheiro
  - random_signals       : sinais aleatorios U(0,1)
  - permuted_signals     : sinais reais baralhados entre fluxos
  - antigen_frequency    : frequencia do antigenio aprendida na calibracao
  - antigen_calibration_prior: taxa de ataque por antigenio aprendida apenas
                                na calibracao
  - incremental_shuffled / batch_shuffled: varias ordens aleatorias dos fluxos

Metricas: AP, F1, precisao, recall, cobertura (% conclusivos) e inconclusivos.
Diagnostico sobre o conjunto indicado; nao realimenta a selecao de config.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from dca.core import DCA, SignalWeights
from dca.pipeline import (
    DCA_STATE_INCONCLUSIVE,
    classify_mcav,
    state_to_binary_prediction,
)
from dca.signals import extract_signals_row
from experiments.evaluate_dca import (
    _build_antigen_id,
    _parse_cols,
    _strip_columns,
    build_labels,
    compute_stats,
    detect_label_config,
)


def _prepare(
    path: Path,
    antigen_cols: list[str],
    antigen_col: str,
    label_col_arg: str,
    benign_arg: str,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    _strip_columns(df)
    if antigen_cols:
        _build_antigen_id(df, antigen_cols, antigen_col)
    elif antigen_col not in df.columns:
        raise ValueError(
            "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
        )
    label_col, benign_label = detect_label_config(df, label_col_arg, benign_arg)
    df["label"] = build_labels(df, label_col, benign_label)
    return df


def _binary_metrics(
    y_true: list[int],
    y_pred: list[int],
    scores: list[float],
    states: list[str],
) -> dict[str, float]:
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    ap = average_precision_score(y_true, scores)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    n = len(y_true)
    inconclusive = int(sum(1 for s in states if s == DCA_STATE_INCONCLUSIVE))
    coverage = 1.0 - inconclusive / n if n else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(acc),
        "ap": float(ap),
        "coverage": float(coverage),
        "inconclusive": float(inconclusive),
        "tn": float(cm[0, 0]),
        "fp": float(cm[0, 1]),
        "fn": float(cm[1, 0]),
        "tp": float(cm[1, 1]),
    }


def _run_dca(
    signals: list[dict[str, float]],
    antigens: list[str],
    weights: SignalWeights,
    n_cells: int,
    limiar_mean: float,
    limiar_std: float,
    seed: int,
    threshold: float,
    min_presentations: int,
    cells_per_antigen: int,
    mcav_mode: str = "incremental",
) -> tuple[list[float], list[str], list[int], list[int]]:
    if mcav_mode not in {"incremental", "batch"}:
        raise ValueError("mcav_mode deve ser 'incremental' ou 'batch'.")

    dca = DCA(
        n_cells=n_cells,
        limiar_mean=limiar_mean,
        limiar_std=limiar_std,
        weights=weights,
        seed=seed,
        sampling_strategy="random_k",
        cells_per_antigen=cells_per_antigen,
    )
    scores: list[float] = []
    states: list[str] = []
    preds: list[int] = []
    presentation_counts: list[int] = []
    for sig, ag in zip(signals, antigens):
        dca.feed(sig, ag)
        if mcav_mode == "incremental":
            score = dca.mcav_for(ag)
            pres = dca.presentation_count_for(ag)
            state = classify_mcav(score, pres, threshold, min_presentations)
            scores.append(score)
            presentation_counts.append(pres)
            states.append(state)
            preds.append(state_to_binary_prediction(state))

    if mcav_mode == "batch":
        final_mcav = dca.compute_mcav()
        for ag in antigens:
            score = float(final_mcav.get(str(ag), 0.0))
            pres = dca.presentation_count_for(ag)
            state = classify_mcav(score, pres, threshold, min_presentations)
            scores.append(score)
            presentation_counts.append(pres)
            states.append(state)
            preds.append(state_to_binary_prediction(state))

    return scores, states, preds, presentation_counts


def _random_signals(n: int, rng: random.Random) -> list[dict[str, float]]:
    return [
        {"pamp": rng.random(), "danger": rng.random(), "safe": rng.random()}
        for _ in range(n)
    ]


def _antigen_calibration_prior(
    calibration_antigens: list[str],
    calibration_labels: list[int],
    evaluation_antigens: list[str],
    threshold: float,
    min_presentations: int,
) -> tuple[list[float], list[str], list[int]]:
    """Aplica na avaliacao taxas de ataque aprendidas apenas na calibracao."""
    calibration = pd.DataFrame(
        {"antigen": calibration_antigens, "label": calibration_labels}
    )
    grouped = calibration.groupby("antigen")["label"].agg(["mean", "count"])
    fallback = float(calibration["label"].mean())

    scores: list[float] = []
    states: list[str] = []
    preds: list[int] = []
    for ag in evaluation_antigens:
        if ag in grouped.index:
            score = float(grouped.at[ag, "mean"])
            presentations = int(grouped.at[ag, "count"])
        else:
            score = fallback
            presentations = 0
        state = classify_mcav(score, presentations, threshold, min_presentations)
        scores.append(score)
        states.append(state)
        preds.append(state_to_binary_prediction(state))
    return scores, states, preds


def _agg(rows: list[dict[str, float | str]]) -> dict[str, float]:
    keys = [
        "precision", "recall", "f1", "accuracy", "ap", "coverage",
        "inconclusive", "tn", "fp", "fn", "tp",
    ]
    out: dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in rows]
        mean = sum(vals) / len(vals)
        out[f"{k}_mean"] = mean
        if len(vals) > 1:
            var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
            out[f"{k}_std"] = var ** 0.5
        else:
            out[f"{k}_std"] = 0.0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--antigen-cols", default="proto,state,ct_state_ttl")
    parser.add_argument("--antigen-col", default="antigen_id")
    parser.add_argument("--label-col", default="auto")
    parser.add_argument("--benign-label", default="auto")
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
    parser.add_argument("--order-seeds", default="42,7,202,13,99")
    parser.add_argument("--sample-frac", type=float, default=1.0)
    parser.add_argument("--tag", default="unsw")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    antigen_cols = _parse_cols(args.antigen_cols)
    weights = SignalWeights(pamp=args.w_pamp, danger=args.w_danger, safe=args.w_safe)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    order_seeds = [int(s) for s in args.order_seeds.split(",") if s.strip()]

    train_df = _prepare(
        Path(args.train), antigen_cols, args.antigen_col,
        args.label_col, args.benign_label,
    )
    test_df = _prepare(
        Path(args.test), antigen_cols, args.antigen_col,
        args.label_col, args.benign_label,
    )
    if args.sample_frac < 1.0:
        test_df = test_df.sample(frac=args.sample_frac, random_state=42).reset_index(drop=True)

    stats = compute_stats(train_df)

    calibration_antigens = train_df[args.antigen_col].astype(str).tolist()
    calibration_labels = [int(x) for x in train_df["label"].tolist()]
    antigens = test_df[args.antigen_col].astype(str).tolist()
    labels = [int(x) for x in test_df["label"].tolist()]
    records = test_df.to_dict("records")
    print(f"[{args.tag}] test rows: {len(records)} | base rate: {sum(labels)/len(labels):.3f}")

    print(f"[{args.tag}] a extrair sinais reais...", flush=True)
    real_sig = [extract_signals_row(r, stats) for r in records]

    common = dict(
        weights=weights, n_cells=args.n_cells, limiar_mean=args.limiar_mean,
        limiar_std=args.limiar_std, threshold=args.mcav_threshold,
        min_presentations=args.min_presentations,
        cells_per_antigen=args.cells_per_antigen,
    )

    per_seed: list[dict[str, float | str]] = []

    def record(
        variant: str,
        replicate_seed: int,
        dca_seed: int | None,
        replicate_type: str,
        m: dict[str, float],
    ) -> None:
        row = {
            "variant": variant,
            "replicate_seed": float(replicate_seed),
            "dca_seed": math.nan if dca_seed is None else float(dca_seed),
            "replicate_type": replicate_type,
        }
        row.update(m)
        per_seed.append(row)

    for seed in seeds:
        sc, st, pr, _ = _run_dca(real_sig, antigens, seed=seed, **common)
        record(
            "incremental_official", seed, seed, "dca_seed",
            _binary_metrics(labels, pr, sc, st),
        )
        sc, st, pr, _ = _run_dca(
            real_sig, antigens, seed=seed, mcav_mode="batch", **common
        )
        record(
            "batch_official", seed, seed, "dca_seed",
            _binary_metrics(labels, pr, sc, st),
        )

        rng = random.Random(1000 + seed)
        rnd = _random_signals(len(records), rng)
        sc, st, pr, _ = _run_dca(rnd, antigens, seed=seed, **common)
        record(
            "random_signals", seed, seed, "dca_seed",
            _binary_metrics(labels, pr, sc, st),
        )

        prng = random.Random(2000 + seed)
        idx = list(range(len(real_sig)))
        prng.shuffle(idx)
        perm = [real_sig[i] for i in idx]
        sc, st, pr, _ = _run_dca(perm, antigens, seed=seed, **common)
        record(
            "permuted_signals", seed, seed, "dca_seed",
            _binary_metrics(labels, pr, sc, st),
        )
        print(f"[{args.tag}] seed {seed} done", flush=True)

    # Frequencia por antigenio aprendida na calibracao (ranking only).
    freq = pd.Series(calibration_antigens).value_counts()
    freq_score = [float(freq.get(a, 0)) for a in antigens]
    ap_freq = average_precision_score(labels, freq_score)
    ranking_only = {
        "precision": math.nan,
        "recall": math.nan,
        "f1": math.nan,
        "accuracy": math.nan,
        "ap": float(ap_freq),
        "coverage": math.nan,
        "inconclusive": math.nan,
        "tn": math.nan,
        "fp": math.nan,
        "fn": math.nan,
        "tp": math.nan,
    }
    record("antigen_frequency", 0, None, "single", ranking_only)

    sc, st, pr = _antigen_calibration_prior(
        calibration_antigens,
        calibration_labels,
        antigens,
        args.mcav_threshold,
        args.min_presentations,
    )
    record(
        "antigen_calibration_prior", 0, None, "single",
        _binary_metrics(labels, pr, sc, st),
    )

    # order sensitivity: real signals, several orders, dca seed fixed = first seed
    dca_seed = seeds[0]
    for oseed in order_seeds:
        org = random.Random(3000 + oseed)
        idx = list(range(len(real_sig)))
        org.shuffle(idx)
        sig_o = [real_sig[i] for i in idx]
        ag_o = [antigens[i] for i in idx]
        lab_o = [labels[i] for i in idx]
        sc, st, pr, _ = _run_dca(sig_o, ag_o, seed=dca_seed, **common)
        record(
            "incremental_shuffled", oseed, dca_seed, "order_seed",
            _binary_metrics(lab_o, pr, sc, st),
        )
        sc, st, pr, _ = _run_dca(
            sig_o, ag_o, seed=dca_seed, mcav_mode="batch", **common
        )
        record(
            "batch_shuffled", oseed, dca_seed, "order_seed",
            _binary_metrics(lab_o, pr, sc, st),
        )
    print(f"[{args.tag}] order sensitivity done", flush=True)

    df_raw = pd.DataFrame(per_seed)
    out_csv = args.out or f"outputs/control_contribution_{args.tag}.csv"
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    df_raw.to_csv(out_csv, index=False)

    # aggregated report
    print("\n=== RESUMO AGREGADO (media +/- desvio entre seeds/ordens) ===")
    header = ["variant", "ap", "f1", "precision", "recall", "coverage", "inconclusive"]
    print(" | ".join(f"{h:>12}" for h in header))
    variants = [
        "incremental_official", "batch_official", "incremental_shuffled",
        "batch_shuffled", "random_signals", "permuted_signals",
        "antigen_frequency", "antigen_calibration_prior",
    ]
    for variant in variants:
        rows = [r for r in per_seed if r["variant"] == variant]
        if not rows:
            continue
        a = _agg(rows)
        line = [variant]
        for k in header[1:]:
            line.append(f"{a[f'{k}_mean']:.3f}\u00b1{a[f'{k}_std']:.3f}")
        print(" | ".join(f"{v:>12}" for v in line))
    print(f"\nCSV por-seed guardado em: {out_csv}")


if __name__ == "__main__":
    main()
