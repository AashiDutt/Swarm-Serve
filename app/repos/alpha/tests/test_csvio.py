from tabby.csvio import read_csv_text, write_csv_text


def test_schema_inferred_on_read(scores):
    assert scores.schema == {
        "name": "str", "team": "str", "score": "int",
        "joined": "date", "active": "bool", "note": "str",
    }


def test_nulls_read_as_none(scores):
    assert scores.column("score")[3] is None          # ken
    assert scores.column("note")[0] is None           # empty
    assert scores.column("note")[2] is None           # "-"


def test_round_trip(scores):
    again = read_csv_text(write_csv_text(scores))
    assert again.columns == scores.columns
    assert again.schema == scores.schema
    assert again.to_dicts() == scores.to_dicts()


def test_booleans_written_as_words(scores):
    text = write_csv_text(scores)
    assert "true" in text and "false" in text


def test_no_header_is_refused():
    import pytest

    from tabby.csvio import CSVError

    with pytest.raises(CSVError):
        read_csv_text("")
