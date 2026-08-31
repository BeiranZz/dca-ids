from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def _strip_columns(df: pd.DataFrame) -> None:
    df.columns = [str(c).strip() for c in df.columns]


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    _strip_columns(df)
    return df


def _print_label_counts(df: pd.DataFrame, label_col: str, title: str) -> None:
    print(title)
    if label_col not in df.columns:
        print(f"  Label column '{label_col}' not found.")
        return
    counts = df[label_col].astype(str).value_counts().sort_index()
    for label, count in counts.items():
        print(f"  {label}: {count}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Agrega tres capturas de dois dias do CIC-IDS2017 num unico CSV "
            "e cria uma divisao calibracao/avaliacao estratificada."
        )
    )
    parser.add_argument(
        "--monday",
        default="datasets/Monday-WorkingHours.pcap_ISCX.csv",
        help="CSV Monday-WorkingHours.",
    )
    parser.add_argument(
        "--portscan",
        default="datasets/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
        help="CSV Friday PortScan.",
    )
    parser.add_argument(
        "--ddos",
        default="datasets/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
        help="CSV Friday DDoS.",
    )
    parser.add_argument(
        "--out-all",
        default="datasets/CIC2017_3days.csv",
        help="CSV agregado com tres capturas de dois dias (nome historico).",
    )
    parser.add_argument(
        "--out-train",
        default="datasets/CIC2017_train.csv",
        help="CSV de calibracao (argumento mantido por compatibilidade).",
    )
    parser.add_argument(
        "--out-test",
        default="datasets/CIC2017_test.csv",
        help="CSV de avaliacao final (argumento mantido por compatibilidade).",
    )
    parser.add_argument(
        "--label-col",
        default="Label",
        help="Nome da coluna de rótulo usada no split estratificado.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.3,
        help="Proporcao do conjunto de avaliacao final.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed da divisao calibracao/avaliacao.",
    )
    args = parser.parse_args()

    monday_df = _read_csv(Path(args.monday))
    portscan_df = _read_csv(Path(args.portscan))
    ddos_df = _read_csv(Path(args.ddos))

    full_df = pd.concat([monday_df, portscan_df, ddos_df], ignore_index=True)
    if args.label_col not in full_df.columns:
        raise ValueError(
            f"Coluna de label '{args.label_col}' nao existe no CSV agregado."
        )

    stratify = full_df[args.label_col].astype(str)
    train_df, test_df = train_test_split(
        full_df,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify,
    )

    out_all = Path(args.out_all)
    out_train = Path(args.out_train)
    out_test = Path(args.out_test)

    full_df.to_csv(out_all, index=False)
    train_df.to_csv(out_train, index=False)
    test_df.to_csv(out_test, index=False)

    print(f"Saved aggregate: {out_all}")
    print(f"Saved calibration: {out_train}")
    print(f"Saved evaluation:  {out_test}")
    print(f"Rows aggregate:  {len(full_df)}")
    print(f"Rows calibration: {len(train_df)}")
    print(f"Rows evaluation:  {len(test_df)}")
    _print_label_counts(full_df, args.label_col, "Label counts (aggregate):")
    _print_label_counts(train_df, args.label_col, "Label counts (calibration):")
    _print_label_counts(test_df, args.label_col, "Label counts (evaluation):")


if __name__ == "__main__":
    main()
