from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple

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
            raise ValueError("Não encontrei coluna de rótulo.")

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
        raise ValueError(f"Colunas para antigen_id em falta: {missing}")
    df[antigen_col_name] = (
        df[antigen_cols].astype(str).agg("|".join, axis=1)
    )

def _parse_int_list(raw: str | None, default: Iterable[int]) -> list[int]:
    if not raw:
        return list(default)
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _evaluate_once(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stats: dict[str, float],
    antigen_col: str,
    threshold: float,
    weights: SignalWeights,
    n_cells: int,
    limiar_mean: float,
    limiar_std: float,
    seed: int,
    mcav_mode: str,
    min_presentations: int,
    sampling_strategy: str,
    cells_per_antigen: int,
    diagnostics_out: dict[str, int | float] | None = None,
) -> dict[str, float]:
    df_test_res = run_dca_pipeline(
        test_df.copy(),
        antigen_col=antigen_col,
        stats=stats,
        n_cells=n_cells,
        limiar_mean=limiar_mean,
        limiar_std=limiar_std,
        weights=weights,
        seed=seed,
        mcav_mode=mcav_mode,
        mcav_threshold=threshold,
        min_presentations=min_presentations,
        sampling_strategy=sampling_strategy,
        cells_per_antigen=cells_per_antigen,
        diagnostics_out=diagnostics_out,
    )

    y_true = df_test_res["label"]
    scores = df_test_res["mcav"]
    y_pred = df_test_res["dca_pred"]

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    acc = accuracy_score(y_true, y_pred)
    ap = average_precision_score(y_true, scores)
    cm = confusion_matrix(y_true, y_pred)

    result = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(acc),
        "ap": float(ap),
        "tn": float(cm[0, 0]),
        "fp": float(cm[0, 1]),
        "fn": float(cm[1, 0]),
        "tp": float(cm[1, 1]),
        "inconclusive": float(
            (df_test_res["dca_state"] == "inconclusive").sum()
        ),
    }
    if diagnostics_out is not None:
        result.update({key: float(value) for key, value in diagnostics_out.items()})
    return result


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return var ** 0.5


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Avaliação mais sólida do DCA (split oficial ou múltiplas seeds)."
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
        help=(
            "CSV de avaliacao final. Use uma string vazia explicitamente "
            "apenas para uma experiencia com split interno."
        ),
    )
    parser.add_argument(
        "--label-col",
        default="auto",
        help="Coluna com a categoria do ataque (auto/label/attack_cat).",
    )
    parser.add_argument(
        "--benign-label",
        default="auto",
        help="Valor que identifica tráfego benigno (auto/Normal/0).",
    )
    parser.add_argument(
        "--antigen-col",
        default="antigen_id",
        help=(
            "Coluna de antigenio existente ou nome da coluna criada por "
            "--antigen-cols."
        ),
    )
    parser.add_argument(
        "--antigen-cols",
        default="proto,state,ct_state_ttl",
        help="Lista de colunas (separadas por virgula) para criar antigen_id.",
    )
    parser.add_argument("--n-cells", type=int, default=25)
    parser.add_argument("--limiar-mean", type=float, default=3.0)
    parser.add_argument("--limiar-std", type=float, default=1.0)
    parser.add_argument("--w-pamp", type=float, default=1.0)
    parser.add_argument("--w-danger", type=float, default=3.0)
    parser.add_argument("--w-safe", type=float, default=0.8)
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
        help="Modo de cálculo do MCAV: incremental (sequencial) ou batch (final).",
    )
    parser.add_argument(
        "--seeds",
        default="42,7,202",
        help="Seeds separadas por vírgulas.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Percentagem para teste se não houver CSV oficial.",
    )
    parser.add_argument(
        "--diagnostics-out",
        default="",
        help="CSV opcional com metricas e telemetria celular por seed.",
    )
    args = parser.parse_args()

    train_path = Path(args.train)
    if not train_path.exists():
        raise FileNotFoundError(f"Train dataset não encontrado: {train_path}")

    test_path = Path(args.test) if args.test else None
    if test_path and not test_path.exists():
        raise FileNotFoundError(f"Test dataset não encontrado: {test_path}")

    train_df = pd.read_csv(train_path)
    _strip_columns(train_df)
    antigen_cols = _parse_cols(args.antigen_cols)
    if antigen_cols:
        _build_antigen_id(train_df, antigen_cols, args.antigen_col)
    elif args.antigen_col not in train_df.columns:
        raise ValueError(
            "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
        )

    label_col, benign_label = detect_label_config(
        train_df, args.label_col, args.benign_label
    )
    train_df["label"] = build_labels(train_df, label_col, benign_label)
    print(f"Label column: {label_col} | Benign label: {benign_label}")

    if test_path:
        test_df = pd.read_csv(test_path)
        _strip_columns(test_df)
        if antigen_cols:
            _build_antigen_id(test_df, antigen_cols, args.antigen_col)
        elif args.antigen_col not in test_df.columns:
            raise ValueError(
                "Defina --antigen-cols ou forneca uma coluna de antigenio existente."
            )
        if label_col not in test_df.columns:
            raise ValueError(
                f"O CSV de avaliacao nao tem a coluna '{label_col}'."
            )
        test_df["label"] = build_labels(test_df, label_col, benign_label)
        use_official_split = True
    else:
        test_df = None
        use_official_split = False

    seeds = _parse_int_list(args.seeds, [42, 7, 202])
    weights = SignalWeights(
        pamp=args.w_pamp,
        danger=args.w_danger,
        safe=args.w_safe,
    )
    results = []
    total_cm = {"tn": 0.0, "fp": 0.0, "fn": 0.0, "tp": 0.0}

    diagnostic_rows: list[dict[str, float]] = []
    for seed in seeds:
        if use_official_split:
            df_train = train_df
            df_test = test_df
        else:
            df_train, df_test = train_test_split(
                train_df,
                test_size=args.test_size,
                stratify=train_df["label"],
                random_state=seed,
            )

        stats = compute_stats(df_train)

        diagnostics: dict[str, int | float] | None = (
            {} if args.diagnostics_out else None
        )
        res = _evaluate_once(
            df_train,
            df_test,
            stats,
            antigen_col=args.antigen_col,
            threshold=args.mcav_threshold,
            weights=weights,
            n_cells=args.n_cells,
            limiar_mean=args.limiar_mean,
            limiar_std=args.limiar_std,
            seed=seed,
            mcav_mode=args.mcav_mode,
            min_presentations=args.min_presentations,
            sampling_strategy=args.sampling_strategy,
            cells_per_antigen=args.cells_per_antigen,
            diagnostics_out=diagnostics,
        )
        results.append(res)
        if args.diagnostics_out:
            diagnostic_rows.append({"seed": float(seed), **res})

        for key in total_cm:
            total_cm[key] += res[key]

        print(
            f"Seed {seed} -> P={res['precision']:.3f} "
            f"R={res['recall']:.3f} F1={res['f1']:.3f} "
            f"Acc={res['accuracy']:.3f} AP={res['ap']:.3f} "
            f"Inc={int(res['inconclusive'])} "
            f"CM=[[{int(res['tn'])},{int(res['fp'])}],"
            f"[{int(res['fn'])},{int(res['tp'])}]]"
        )

    def _collect(metric: str) -> list[float]:
        return [r[metric] for r in results]

    summary = {
        "precision": (_mean(_collect("precision")), _std(_collect("precision"))),
        "recall": (_mean(_collect("recall")), _std(_collect("recall"))),
        "f1": (_mean(_collect("f1")), _std(_collect("f1"))),
        "accuracy": (_mean(_collect("accuracy")), _std(_collect("accuracy"))),
        "ap": (_mean(_collect("ap")), _std(_collect("ap"))),
    }

    print("\nResumo (média ± desvio):")
    for key, (m, s) in summary.items():
        print(f"{key:9s}: {m:.3f} ± {s:.3f}")

    print(
        "\nMatriz de confusão agregada "
        f"(TN={int(total_cm['tn'])}, FP={int(total_cm['fp'])}, "
        f"FN={int(total_cm['fn'])}, TP={int(total_cm['tp'])})"
    )
    if args.diagnostics_out:
        diagnostics_path = Path(args.diagnostics_out)
        diagnostics_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(diagnostic_rows).to_csv(diagnostics_path, index=False)
        print(f"Telemetria celular guardada em: {diagnostics_path}")


if __name__ == "__main__":
    main()
