import io

import pandas as pd
import pytest

from src import security as sec


@pytest.mark.parametrize("value", [
    "=1+1", "+SUM(A1)", "-2+3", "@cmd", "\tx", "\r=1", "\n=1", "  =HYPERLINK(1)",
])
def test_formula_cells_are_neutralised(value):
    out = sec.export_csv(pd.DataFrame({"user": [value]}))
    cell = pd.read_csv(io.BytesIO(out), keep_default_na=False)["user"].iloc[0]
    assert cell == "'" + value


def test_export_leaves_numbers_alone_and_escapes_headers():
    df = pd.DataFrame({"=evil": ["ok"], "z": [-1.5]})
    back = pd.read_csv(io.BytesIO(sec.export_csv(df)))
    assert list(back.columns) == ["'=evil", "z"] and back["z"].iloc[0] == -1.5
    assert list(df.columns) == ["=evil", "z"]      # input is not mutated


def test_embedded_carriage_return_cannot_start_a_new_row():
    out = sec.export_csv(pd.DataFrame({"user": ["a\r=1+1"]}))
    assert b'"a\r=1+1"' in out


@pytest.mark.parametrize("name,data", [
    ("x.exe", b"a"), ("noext", b"a"), ("x.csv", b""), ("x.csv", b"a\x00b"),
    ("x.csv", b"a" * (sec.MAX_UPLOAD_BYTES + 1)),
])
def test_bad_uploads_are_rejected(name, data):
    with pytest.raises(sec.UploadError):
        sec.validate_upload(name, data)


def test_temp_files_are_unique_and_removed():
    with sec.temporary_upload("../../a.CSV", b"one") as first:
        with sec.temporary_upload("a.csv", b"two") as second:
            assert first != second
            assert (first.read_bytes(), second.read_bytes()) == (b"one", b"two")
            assert first.suffix == ".csv"
    assert not first.exists() and not second.exists()


def test_temp_file_removed_when_processing_fails():
    with pytest.raises(RuntimeError):
        with sec.temporary_upload("a.csv", b"x") as path:
            raise RuntimeError
    assert not path.exists()


def test_html_escaping_collapses_newlines():
    out = sec.safe_html("a\n\n[click](http://evil)<b>")
    assert "\n" not in out and "<b>" not in out
