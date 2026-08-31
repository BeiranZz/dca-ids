from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def _antigen_group_summary(
    df: pd.DataFrame,
    dataset: str,
    columns: list[str],
) -> dict[str, float | int | str]:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing antigen columns in {dataset}: {missing}")

    antigen_ids = df[columns].astype(str).agg("|".join, axis=1)
    group_sizes = antigen_ids.value_counts(dropna=False)
    singleton_groups = int(group_sizes.eq(1).sum())

    return {
        "dataset": dataset,
        "antigen_columns": "|".join(columns),
        "rows": int(len(df)),
        "distinct_antigens": int(len(group_sizes)),
        "singleton_antigens": singleton_groups,
        "singleton_antigens_pct": 100.0 * singleton_groups / len(group_sizes),
        "rows_in_singletons": singleton_groups,
        "rows_in_singletons_pct": 100.0 * singleton_groups / len(df),
        "min_group_size": int(group_sizes.min()),
        "median_group_size": float(group_sizes.median()),
        "mean_group_size": float(group_sizes.mean()),
        "max_group_size": int(group_sizes.max()),
    }


def _pair_redundancy_summary(
    df: pd.DataFrame,
    split: str,
    first: str,
    second: str,
) -> dict[str, float | int | str]:
    missing = [column for column in (first, second) if column not in df.columns]
    if missing:
        raise ValueError(f"Missing signal columns in {split}: {missing}")

    first_values = pd.to_numeric(df[first], errors="coerce").fillna(0.0)
    second_values = pd.to_numeric(df[second], errors="coerce").fillna(0.0)
    first_active = first_values.gt(0.0)
    second_active = second_values.gt(0.0)
    equal = first_values.eq(second_values)

    return {
        "split": split,
        "first_feature": first,
        "second_feature": second,
        "rows": int(len(df)),
        "equal_value_rows": int(equal.sum()),
        "different_value_rows": int((~equal).sum()),
        "equal_value_pct": 100.0 * float(equal.mean()),
        "both_active_rows": int((first_active & second_active).sum()),
        "first_only_active_rows": int((first_active & ~second_active).sum()),
        "second_only_active_rows": int((~first_active & second_active).sum()),
        "neither_active_rows": int((~first_active & ~second_active).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Measure antigen-group fragmentation and redundancy between the "
            "UNSW-NB15 FTP signal fields."
        )
    )
    parser.add_argument(
        "--unsw-calibration",
        default="datasets/UNSW_NB15_training-set.csv",
    )
    parser.add_argument(
        "--unsw-evaluation",
        default="datasets/UNSW_NB15_testing-set.csv",
    )
    parser.add_argument(
        "--cic-calibration",
        default="datasets/CIC2017_train.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/representation_diagnostics",
    )
    args = parser.parse_args()

    unsw_calibration = _load_csv(Path(args.unsw_calibration))
    unsw_evaluation = _load_csv(Path(args.unsw_evaluation))
    cic_calibration = _load_csv(Path(args.cic_calibration))

    antigen_rows = [
        _antigen_group_summary(
            unsw_calibration,
            "UNSW-NB15",
            ["proto", "state", "ct_state_ttl"],
        ),
        _antigen_group_summary(
            cic_calibration,
            "CIC-IDS2017",
            ["Destination Port"],
        ),
    ]
    redundancy_rows = [
        _pair_redundancy_summary(
            unsw_calibration,
            "calibration",
            "is_ftp_login",
            "ct_ftp_cmd",
        ),
        _pair_redundancy_summary(
            unsw_evaluation,
            "final_evaluation_audit",
            "is_ftp_login",
            "ct_ftp_cmd",
        ),
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    antigen_path = out_dir / "antigen_group_summary.csv"
    redundancy_path = out_dir / "unsw_ftp_redundancy.csv"
    pd.DataFrame(antigen_rows).to_csv(antigen_path, index=False)
    pd.DataFrame(redundancy_rows).to_csv(redundancy_path, index=False)

    print(pd.DataFrame(antigen_rows).to_string(index=False))
    print()
    print(pd.DataFrame(redundancy_rows).to_string(index=False))
    print(f"\nSaved: {antigen_path}")
    print(f"Saved: {redundancy_path}")


if __name__ == "__main__":
    main()
