from __future__ import annotations

import csv
import difflib
import functools
import inspect
import io
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


class Stop(Exception):
    """A tool cannot go on. Raise it from any depth; `@tool` turns it into the reply the caller sees."""

    def __init__(self, error: str, **details):
        super().__init__(error)
        self.reply = {"error": error, **details}


def tool(function):
    """Make a tool answer with an error reply when anything it calls raises `Stop`."""
    if inspect.iscoroutinefunction(function):
        @functools.wraps(function)
        async def run(*args, **kwargs):
            try:
                return await function(*args, **kwargs)
            except Stop as stop:
                return stop.reply
    else:
        @functools.wraps(function)
        def run(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except Stop as stop:
                return stop.reply
    return run


def _detect_csv_delimiter(sample: str) -> str:
    candidates = ",;\t|"
    try:
        return csv.Sniffer().sniff(sample, delimiters=candidates).delimiter
    except csv.Error:
        single_column = True
        for delimiter in candidates:
            rows = csv.reader(io.StringIO(sample), delimiter=delimiter)
            if any(len(row) > 1 for row in rows):
                single_column = False
                break
        if single_column:
            return ","
        raise


EMPTY_WORDS = {"", "n.a.", "n.a", "na", "n/a", "-", "--", "?", "none", "null", "nan", "missing", "unknown"}


def _text_to_numbers(df: pd.DataFrame) -> list[str]:
    """Turn number columns that loaded as text ($5, 1,200, 12%, N.A) into numbers; return notes for the user.

    A column changes only if every value that is not an empty word is a number in the same unit.
    """
    notes = []
    for name in df.columns[[not pd.api.types.is_numeric_dtype(dtype) for dtype in df.dtypes]]:
        text = df[name].astype("string").str.strip()
        empty = text.str.casefold().isin(EMPTY_WORDS)
        values = text[text.notna() & ~empty]
        if values.empty:
            continue
        units = values.str.extract(r"([$€£¥₹%])", expand=False)
        unit = units.dropna().unique()
        if len(unit) > 1 or ("%" in unit and units.isna().any()):
            continue
        plain = values.str.replace(r"^([-+]?)\s*[$€£¥₹]\s*", r"\1", regex=True).str.replace(r"\s*%$", "", regex=True)
        grouped = plain.str.fullmatch(r"[-+]?\d{1,3}(,\d{3})+(\.\d+)?")
        plain = plain.mask(grouped, plain.str.replace(",", ""))
        numbers = pd.to_numeric(plain.astype(object), errors="coerce")
        if numbers.isna().any():
            continue
        df[name] = numbers.reindex(df.index)
        changes = [f"dropped the {unit[0]} sign"] if len(unit) else []
        if grouped.any():
            changes.append("read commas as thousands separators")
        words = int((empty & text.ne("")).sum())
        if words:
            changes.append(f"treated {words:,} cell(s) such as 'N.A' or '-' as empty")
        if changes:
            notes.append(f"Read `{name}` as numbers: {', '.join(changes)}.")
    return notes


def _read_text_table(path: Path, **encoding) -> pd.DataFrame:
    with path.open("r", newline="", encoding=encoding["encoding"], errors=encoding["encoding_errors"]) as source:
        delimiter = _detect_csv_delimiter(source.read(65536))
    return pd.read_csv(path, sep=delimiter, **encoding)


def load_csv(
    file: str, target: str | None = None, *, like: str | None = None, day_first: list[str] | None = None
) -> pd.DataFrame:
    """Read a CSV the one way every tool sees it. `df.attrs` holds `notes` for the user and `day_first`.

    Date columns the user called day first, for this file or for the file it is `like`, become YYYY-MM-DD.
    `day_first` replaces what the user said, for scripts that run away from the Stratum database.
    """
    path = Path(file).expanduser()
    if not path.is_file():
        raise Stop(f"File not found: {path}")
    with path.open("rb") as source:
        signature = source.read(4)
    if path.suffix.lower() in {".xlsx", ".xls", ".xlsm", ".ods"} or signature in {b"PK\x03\x04", b"\xd0\xcf\x11\xe0"}:
        raise Stop(f"'{path}' is a spreadsheet, not a CSV. Open it and save the sheet as CSV first.")
    try:
        try:
            df = _read_text_table(path, encoding="utf-8-sig", encoding_errors="strict")
        except UnicodeDecodeError:  # Older Excel exports use the Windows encoding.
            df = _read_text_table(path, encoding="cp1252", encoding_errors="replace")
    except csv.Error as exc:
        raise Stop(f"Unable to infer CSV delimiter for '{path}': {exc}") from exc
    except Exception as exc:
        raise Stop(f"Unable to read CSV '{path}': {exc}") from exc
    if target is not None and target not in df.columns:
        names = {str(name).lower(): str(name) for name in df.columns}
        close = difflib.get_close_matches(target.lower(), names, n=1)
        hint = f"Did you mean '{names[close[0]]}'? " if close else ""
        raise Stop(f"Column '{target}' not found. {hint}Available columns: {list(df.columns)}")
    if df.empty:
        raise Stop(f"CSV file is empty: {path}")
    from .columns import day_first_to_iso  # These modules import this one.
    from .session import get_day_first

    df.attrs["notes"] = _text_to_numbers(df)
    df.attrs["day_first"] = []
    for name in get_day_first(file, like) if day_first is None else day_first:
        dates = day_first_to_iso(df[name]) if name in df.columns else None
        if dates is not None:
            df[name] = dates
            df.attrs["day_first"].append(name)
    return df


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None  # JSON has no NaN or Infinity.
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value) if not isinstance(value, (str, bytes)) else False:
        return None
    return value


def stratum_home() -> Path:
    return Path(os.environ.get("STRATUM_HOME", "~/.stratum")).expanduser()
