import pandas as pd

from utils import history_manager as hm


RESULT = {
    "predicted_class": "Brown Spot",
    "confidence": 0.9,
    "is_low_confidence": False,
}


def test_missing_file_returns_empty(tmp_path):
    assert hm.read_history(tmp_path / "x.csv").empty


def test_append_and_clear(tmp_path):
    p = tmp_path / "h.csv"

    hm.append_record("a.jpg", RESULT, p)
    hm.append_record("b.jpg", RESULT, p)

    assert len(hm.read_history(p)) == 2

    hm.clear_history(p)

    assert hm.read_history(p).empty


def test_corrupted_csv_returns_empty(tmp_path):
    p = tmp_path / "corrupted.csv"

    p.write_text(
        'timestamp,filename,predicted_class\n'
        '"unterminated_quote,a.jpg,Brown Spot\n\x00\x01',
        encoding="utf-8",
    )

    df = hm.read_history(p)

    assert isinstance(df, pd.DataFrame)
    assert df.empty


def test_wrong_schema_csv_normalizes_columns(tmp_path):
    p = tmp_path / "wrong_schema.csv"

    p.write_text(
        "unrelated_col_1,unrelated_col_2\n"
        "foo,bar\n"
        "baz,qux\n",
        encoding="utf-8",
    )

    df = hm.read_history(p)

    assert isinstance(df, pd.DataFrame)

    expected_cols = {
        "timestamp",
        "filename",
        "image_path",
        "predicted_class",
        "confidence",
        "is_low_confidence",
    }

    assert set(df.columns) == expected_cols
    assert df.isna().all().all()
