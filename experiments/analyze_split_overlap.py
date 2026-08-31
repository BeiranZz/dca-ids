from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class SplitOverlapSummary:
    dataset: str
    feature_columns: int
    calibration_rows: int
    evaluation_rows: int
    calibration_unique_vectors: int
    evaluation_unique_vectors: int
    calibration_duplicate_rows: int
    evaluation_duplicate_rows: int
    shared_unique_vectors: int
    evaluation_rows_with_shared_vector: int
    evaluation_overlap_pct: float
    shared_vectors_with_ambiguous_calibration_label: int
    evaluation_rows_with_ambiguous_calibration_label: int
    evaluation_rows_with_disjoint_calibration_label: int


@dataclass
class _PartitionDigest:
    rows: int
    vector_counts: Counter[bytes]
    labels_by_vector: dict[bytes, set[str]]


def _parse_columns(raw: str) -> set[str]:
    return {item.strip() for item in raw.split(",") if item.strip()}


def _row_digest(row: list[str], indices: list[int]) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    for index in indices:
        value = row[index].encode("utf-8")
        digest.update(len(value).to_bytes(8, byteorder="little"))
        digest.update(value)
    return digest.digest()


def _scan_partition(
    path: Path,
    feature_names: list[str] | None,
    drop_columns: set[str],
    label_column: str,
) -> tuple[list[str], _PartitionDigest]:
    if not path.exists():
        raise FileNotFoundError(path)

    counts: Counter[bytes] = Counter()
    labels: dict[bytes, set[str]] = defaultdict(set)
    rows = 0

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = [column.strip() for column in next(reader)]
        except StopIteration as exc:
            raise ValueError(f"CSV vazio: {path}") from exc

        if len(header) != len(set(header)):
            raise ValueError(f"O CSV tem nomes de colunas repetidos: {path}")
        column_index = {name: index for index, name in enumerate(header)}

        if feature_names is None:
            feature_names = [name for name in header if name not in drop_columns]
        else:
            missing = [name for name in feature_names if name not in column_index]
            extra = [
                name
                for name in header
                if name not in drop_columns and name not in feature_names
            ]
            if missing or extra:
                raise ValueError(
                    "As particoes nao possuem o mesmo conjunto de atributos. "
                    f"Em falta: {missing}; adicionais: {extra}."
                )

        if not feature_names:
            raise ValueError("Nao existem atributos para comparar.")
        feature_indices = [column_index[name] for name in feature_names]
        if label_column not in column_index:
            raise ValueError(
                f"A coluna de rotulo '{label_column}' nao existe em {path}."
            )
        label_index = column_index[label_column]

        for row_number, row in enumerate(reader, start=2):
            if len(row) != len(header):
                raise ValueError(
                    f"Linha {row_number} de {path} tem {len(row)} campos; "
                    f"eram esperados {len(header)}."
                )
            key = _row_digest(row, feature_indices)
            counts[key] += 1
            labels[key].add(row[label_index])
            rows += 1

    return feature_names, _PartitionDigest(rows, counts, dict(labels))


def analyze_split_overlap(
    calibration_path: Path,
    evaluation_path: Path,
    dataset_name: str,
    drop_columns: set[str],
    label_column: str,
) -> SplitOverlapSummary:
    effective_drop_columns = set(drop_columns)
    effective_drop_columns.add(label_column)

    feature_names, calibration = _scan_partition(
        calibration_path,
        feature_names=None,
        drop_columns=effective_drop_columns,
        label_column=label_column,
    )
    _, evaluation = _scan_partition(
        evaluation_path,
        feature_names=feature_names,
        drop_columns=effective_drop_columns,
        label_column=label_column,
    )

    shared_vectors = set(calibration.vector_counts).intersection(
        evaluation.vector_counts
    )
    evaluation_overlap_rows = sum(
        evaluation.vector_counts[key] for key in shared_vectors
    )
    ambiguous_vectors = {
        key
        for key in shared_vectors
        if len(calibration.labels_by_vector.get(key, set())) > 1
    }
    disjoint_label_rows = sum(
        evaluation.vector_counts[key]
        for key in shared_vectors
        if calibration.labels_by_vector.get(key, set()).isdisjoint(
            evaluation.labels_by_vector.get(key, set())
        )
    )

    return SplitOverlapSummary(
        dataset=dataset_name,
        feature_columns=len(feature_names),
        calibration_rows=calibration.rows,
        evaluation_rows=evaluation.rows,
        calibration_unique_vectors=len(calibration.vector_counts),
        evaluation_unique_vectors=len(evaluation.vector_counts),
        calibration_duplicate_rows=(
            calibration.rows - len(calibration.vector_counts)
        ),
        evaluation_duplicate_rows=evaluation.rows - len(evaluation.vector_counts),
        shared_unique_vectors=len(shared_vectors),
        evaluation_rows_with_shared_vector=evaluation_overlap_rows,
        evaluation_overlap_pct=(
            100.0 * evaluation_overlap_rows / evaluation.rows
            if evaluation.rows
            else 0.0
        ),
        shared_vectors_with_ambiguous_calibration_label=len(ambiguous_vectors),
        evaluation_rows_with_ambiguous_calibration_label=sum(
            evaluation.vector_counts[key] for key in ambiguous_vectors
        ),
        evaluation_rows_with_disjoint_calibration_label=disjoint_label_rows,
    )


def _write_csv(path: Path, summary: SplitOverlapSummary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = asdict(summary)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def _write_markdown(
    path: Path,
    summary: SplitOverlapSummary,
    calibration_path: Path,
    evaluation_path: Path,
    drop_columns: set[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Split overlap diagnostic: {summary.dataset}",
        "",
        f"- Calibration: `{calibration_path.as_posix()}`",
        f"- Evaluation: `{evaluation_path.as_posix()}`",
        f"- Excluded columns: `{', '.join(sorted(drop_columns))}`",
        f"- Compared feature columns: {summary.feature_columns}",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Calibration rows | {summary.calibration_rows} |",
        f"| Evaluation rows | {summary.evaluation_rows} |",
        (
            "| Unique calibration vectors | "
            f"{summary.calibration_unique_vectors} |"
        ),
        f"| Unique evaluation vectors | {summary.evaluation_unique_vectors} |",
        f"| Shared unique vectors | {summary.shared_unique_vectors} |",
        (
            "| Evaluation rows with a shared vector | "
            f"{summary.evaluation_rows_with_shared_vector} |"
        ),
        f"| Evaluation overlap | {summary.evaluation_overlap_pct:.4f}% |",
        (
            "| Evaluation rows whose calibration vector has multiple labels | "
            f"{summary.evaluation_rows_with_ambiguous_calibration_label} |"
        ),
        (
            "| Evaluation rows whose label is absent from the matching "
            "calibration vector | "
            f"{summary.evaluation_rows_with_disjoint_calibration_label} |"
        ),
        "",
        (
            "Equality means that all retained CSV values are textually equal. "
            "It does not prove that two rows represent the same underlying flow."
        ),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Quantify exact observable feature-vector overlap between a "
            "calibration CSV and an evaluation CSV."
        )
    )
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--evaluation", required=True)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument(
        "--drop-cols",
        default="id,label,attack_cat",
        help="Comma-separated identifier and target columns to exclude.",
    )
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--out-md", default="")
    args = parser.parse_args()

    calibration_path = Path(args.calibration)
    evaluation_path = Path(args.evaluation)
    drop_columns = _parse_columns(args.drop_cols)
    summary = analyze_split_overlap(
        calibration_path=calibration_path,
        evaluation_path=evaluation_path,
        dataset_name=args.dataset_name,
        drop_columns=drop_columns,
        label_column=args.label_col,
    )

    _write_csv(Path(args.out_csv), summary)
    if args.out_md:
        _write_markdown(
            Path(args.out_md),
            summary,
            calibration_path,
            evaluation_path,
            drop_columns | {args.label_col},
        )

    print(
        f"{summary.dataset}: "
        f"{summary.evaluation_rows_with_shared_vector}/"
        f"{summary.evaluation_rows} evaluation rows "
        f"({summary.evaluation_overlap_pct:.4f}%) share an observable vector."
    )


if __name__ == "__main__":
    main()
