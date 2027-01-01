"""The one place that decides what a CSV column means: a date, an ID, free text, or a usable target."""
from __future__ import annotations

import re
import warnings

import pandas as pd

from .common import Stop, load_csv
from .session import set_day_first

ID_WORDS = {"id", "key", "index", "idx", "no"}


def is_number(values: pd.Series) -> bool:
    """True for measurements and counts. pandas also calls True/False numeric; here it is a category."""
    return pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)


def as_text(values: pd.Series) -> pd.Series:
    """Values as text that matches across files: one empty cell makes pandas read 1 as 1.0, and both give "1"."""
    if pd.api.types.is_float_dtype(values):
        text = values.map(lambda value: str(int(value)) if float(value).is_integer() else str(value))
    else:
        text = values.astype(str)
    return text.where(values.notna(), "<null>")


def parse_times(values: pd.Series) -> pd.Series:
    """Read dates in whichever order (ISO, month first, day first) fits the whole column; failures become NaT.

    shortcut: if no day is above 12 the order cannot be known and month first is assumed (`inspect` says so)
    unless the user says otherwise: see `state_day_first`.
    """
    text = not (pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values))
    best = None
    for options in ({}, {"format": "ISO8601"}, {"dayfirst": True}) if text else ({},):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            parsed = pd.to_datetime(values, errors="coerce", utc=True, **options)
        if best is None or parsed.notna().sum() > best.notna().sum():
            best = parsed
        if best.notna().sum() == values.notna().sum():
            break
    return best.dt.tz_convert(None)


def day_first_to_iso(values: pd.Series) -> pd.Series | None:
    """Dates written day first as YYYY-MM-DD text; None if any value is not a date."""
    if pd.api.types.is_numeric_dtype(values):
        return None
    times = pd.to_datetime(values, errors="coerce", utc=True, format="ISO8601")  # Never swap 2024-03-04.
    times = times.fillna(pd.to_datetime(values, errors="coerce", utc=True, format="mixed", dayfirst=True))
    if times.isna().sum() > values.isna().sum():
        return None
    return times.dt.tz_convert(None).astype("str").where(values.notna())


def state_day_first(file: str, columns: list[str]) -> None:
    """Remember that these date columns of the file are day first; an empty list forgets it."""
    df = load_csv(file, day_first=[])
    for name in columns:
        if name not in df.columns:
            raise Stop(f"Column '{name}' not found. Available columns: {list(df.columns)}")
        if day_first_to_iso(df[name]) is None:
            raise Stop(f"Column '{name}' cannot be read as day-first dates.")
    set_day_first(file, columns)


def unclear_date_order(values: pd.Series) -> bool:
    """True when every date reads equally well day first and month first, such as 03/04/2024."""
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return False
    parts = values.dropna().astype(str).str.extract(r"^\s*(\d{1,2})[/.-](\d{1,2})[/.-]\d{2,4}\b")
    if parts.empty or parts.isna().any(axis=None):
        return False
    parts = parts.astype(int)
    return bool((parts <= 12).all(axis=None) and (parts[0] != parts[1]).any())


def is_datetime_column(values: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(values):
        return True
    if pd.api.types.is_numeric_dtype(values):
        return False
    known = values.dropna()
    sample = known.sample(min(len(known), 200), random_state=0)
    # Bare month or weekday names parse, but have no year to order them by.
    return len(sample) > 0 and float((
        parse_times(sample).notna() & sample.astype(str).str.contains(r"\d")
    ).mean()) >= .8


def _mostly_distinct_text(values: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return False
    known = values.dropna()
    if known.nunique() <= 20 or known.nunique() <= .5 * len(known):
        return False
    # Numbers stored as text (blank cells, stray symbols) are measurements, not labels.
    return bool(pd.to_numeric(known, errors="coerce").notna().mean() < .8) and not is_datetime_column(values)


def _is_row_counter(values: pd.Series) -> bool:
    if len(values) <= 20 or not pd.api.types.is_integer_dtype(values):
        return False
    # A few gaps are allowed: rows removed from the file leave them.
    steps = values.diff().dropna()
    return bool((steps > 0).all() and (steps == 1).mean() > .9)


def name_words(name: str) -> list[str]:
    """The lower-case words of a column name: "PaidDate" and "paid_date" are both paid, date."""
    return re.findall(r"[a-z]+", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name)).lower())


def has_id_name(name: str) -> bool:
    words = name_words(name)
    return bool(words) and (words[-1] in ID_WORDS or "uuid" in words)


def id_evidence(name: str, values: pd.Series) -> tuple[float, str] | None:
    """(confidence, reason) when a column identifies rows instead of describing them."""
    unique_ratio = values.nunique(dropna=True) / max(len(values), 1)
    if _is_row_counter(values):
        return 1.0, "It counts up row by row, like a row number."
    if _mostly_distinct_text(values):
        known = values.dropna()
        return .95, f"Text with {known.nunique():,} different values in {len(known):,} filled rows."
    if has_id_name(name):
        return min(1.0, .7 + .3 * unique_ratio), f"ID-like name with {unique_ratio:.1%} unique values."
    return None


def target_problem(name: str, values: pd.Series) -> str | None:
    """Why this column cannot be predicted, or None."""
    known = values.dropna()
    if known.empty:
        return f"Target column '{name}' is empty."
    if known.nunique() < 2:
        return f"Target column '{name}' has the same value on every row, so there is nothing to predict."
    if _mostly_distinct_text(values) or (has_id_name(name) and _is_row_counter(values)):
        return (
            f"Target column '{name}' has a different value on almost every row, like a name or an ID, "
            "so it cannot be predicted. Choose the column that holds the outcome."
        )
    return None


def labeled_rows(file: str, target: str, **options) -> tuple[pd.DataFrame, list[str]]:
    """Load a CSV for learning or scoring against `target`: the rows that have one, and notes for the user."""
    df = load_csv(file, target, **options)
    notes = df.attrs["notes"]
    problem = target_problem(target, df[target])
    if problem:
        raise Stop(problem)
    missing = int(df[target].isna().sum())
    if not missing:
        return df, notes
    df = df[df[target].notna()].reset_index(drop=True)
    values = df[target]
    if pd.api.types.is_float_dtype(values) and (values % 1 == 0).all():
        df[target] = values.astype("int64")  # Empty cells had turned whole numbers into decimals.
    return df, [*notes, f"Left out {missing:,} row(s) with an empty '{target}'."]


def load_labeled(file: str, target: str, **options) -> tuple[pd.DataFrame | None, list[str], dict | None]:
    """`labeled_rows` in the (rows, notes, error) form that exported training scripts call."""
    try:
        return *labeled_rows(file, target, **options), None
    except Stop as stop:
        return None, [], stop.reply
