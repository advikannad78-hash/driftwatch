"""Zero-dependency CSV/JSONL loaders and column type inference."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

MISSING_TOKENS = frozenset({"", "null", "none", "nan", "na", "n/a", "nil", "-"})


def is_missing(value: Any) -> bool:
    """Return True if a value represents a missing/null observation."""
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, str):
        return value.strip().lower() in MISSING_TOKENS
    return False


def to_float(value: Any) -> float | None:
    """Try parsing a finite float; return None if not numeric."""
    if is_missing(value) or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    try:
        fval = float(str(value).strip())
    except (ValueError, TypeError):
        return None
    return fval if math.isfinite(fval) else None


def load_records(path: str | Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Load tabular or text records from CSV, JSONL, or JSON array files.

    Returns:
        Tuple of (records, ordered_column_names).
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return _load_csv(file_path)
    if suffix in {".jsonl", ".ndjson"}:
        return _load_jsonl(file_path)
    if suffix == ".json":
        return _load_json(file_path)
    raise ValueError(
        f"Unsupported dataset format '{suffix}' for {file_path}. "
        "Supported formats: .csv, .jsonl, .ndjson, .json"
    )


def _load_csv(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        for row in reader:
            records.append(dict(row))
    return records, columns


def _load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    records: list[dict[str, Any]] = []
    seen_cols: dict[str, None] = {}
    with path.open("r", encoding="utf-8-sig") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_no} of {path}, got {type(obj).__name__}"
                )
            records.append(obj)
            for key in obj:
                seen_cols.setdefault(str(key), None)
    return records, list(seen_cols.keys())


def _load_json(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    with path.open("r", encoding="utf-8-sig") as fh:
        payload = json.load(fh)
    if not isinstance(payload, list) or not all(isinstance(r, dict) for r in payload):
        raise ValueError(f"JSON dataset {path} must be a list of JSON objects.")
    seen_cols: dict[str, None] = {}
    for row in payload:
        for key in row:
            seen_cols.setdefault(str(key), None)
    return payload, list(seen_cols.keys())


def infer_column_type(
    values: list[Any],
    *,
    col_name: str = "",
    explicit_text_cols: set[str] | None = None,
    categorical_max_unique: int = 25,
    text_min_avg_len: float = 28.0,
) -> str:
    """Infer whether a column is 'numeric', 'categorical', or 'text'."""
    if explicit_text_cols and col_name in explicit_text_cols:
        return "text"

    non_missing = [v for v in values if not is_missing(v)]
    if not non_missing:
        return "categorical"

    numeric_count = sum(1 for v in non_missing if to_float(v) is not None)
    if numeric_count / len(non_missing) >= 0.90:
        return "numeric"

    str_vals = [str(v).strip() for v in non_missing]
    unique_count = len(set(str_vals))
    avg_len = sum(len(s) for s in str_vals) / len(str_vals)
    avg_words = sum(len(s.split()) for s in str_vals) / len(str_vals)

    if avg_len >= text_min_avg_len or (avg_words >= 4.0 and unique_count > categorical_max_unique):
        return "text"
    if unique_count <= categorical_max_unique:
        return "categorical"
    if avg_words >= 2.5 or avg_len >= 20.0:
        return "text"
    return "categorical"


def extract_column(records: list[dict[str, Any]], col: str) -> list[Any]:
    """Extract raw values for a column across all records."""
    return [row.get(col) for row in records]


def missing_rate(values: list[Any]) -> float:
    """Fraction of missing values in a column."""
    if not values:
        return 0.0
    return sum(1 for v in values if is_missing(v)) / len(values)
