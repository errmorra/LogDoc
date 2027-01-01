"""
security.py — Input and output hardening for the dashboard
============================================================
Upload validation, per-upload temporary files, CSV formula neutralisation
and HTML escaping. Kept free of Streamlit so it can be unit tested.
"""

import contextlib
import csv
import html
import os
import tempfile
from pathlib import Path

import pandas as pd

ALLOWED_SUFFIXES = (".csv", ".json", ".jsonl", ".log", ".txt")
MAX_UPLOAD_MB = 10
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024


class UploadError(ValueError):
    """An upload was rejected. The message is safe to show to the user."""


def validate_upload(name: str, data: bytes) -> str:
    """Return the normalised suffix, or raise UploadError."""
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise UploadError(f"Unsupported file type. Allowed: {', '.join(ALLOWED_SUFFIXES)}")
    if not data:
        raise UploadError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    if b"\x00" in data:
        raise UploadError("The file looks binary. Upload a UTF-8 text log.")
    return suffix


@contextlib.contextmanager
def temporary_upload(name: str, data: bytes):
    """Write a validated upload to a unique private file and remove it afterwards."""
    suffix = validate_upload(name, data)
    fd, filename = tempfile.mkstemp(prefix="logdoc_", suffix=suffix)
    path = Path(filename)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        yield path
    finally:
        path.unlink(missing_ok=True)


def _neutralise(value):
    """Prefix a quote to text that a spreadsheet would treat as a formula."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        if value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
    return value


def export_csv(df: pd.DataFrame) -> bytes:
    """CSV bytes with formula-like text cells and headers neutralised."""
    safe = df.copy()
    for position in range(safe.shape[1]):
        column = safe.iloc[:, position]
        if not (pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column)):
            safe.isetitem(position, column.astype(object).map(_neutralise))
    safe.columns = [_neutralise(str(c)) for c in safe.columns]
    return safe.to_csv(index=False, quoting=csv.QUOTE_ALL).encode()


def safe_html(value) -> str:
    """
    Escape a log value for embedding in st.markdown HTML. Newlines are
    collapsed too: a blank line would end the HTML block and let the rest
    render as Markdown (links, images).
    """
    return html.escape(" ".join(str(value).splitlines()))
