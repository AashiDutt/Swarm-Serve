import pytest

from tabby.query import QueryError, run_query, tokenise


def test_select_columns(scores):
    out = run_query(scores, "select name, score")
    assert out.columns == ("name", "score")
    assert len(out) == 8


def test_select_star(scores):
    assert run_query(scores, "select *").columns == scores.columns


def test_where_numeric(scores):
    out = run_query(scores, "select name where score >= 88")
    assert sorted(out.column("name")) == ["ada", "alan", "barbara", "grace"]


def test_where_string_equality(scores):
    out = run_query(scores, 'select name where team == "red"')
    assert sorted(out.column("name")) == ["ada", "alan", "grace"]


def test_where_against_a_null_is_false(scores):
    """ken's score is missing, so he is in neither result."""
    assert "ken" not in run_query(scores, "select name where score > 0").column("name")
    assert "ken" not in run_query(scores, "select name where score != 91").column("name")


def test_is_null_and_is_not_null(scores):
    assert run_query(scores, "select name where score is null").column("name") == ["ken"]
    assert len(run_query(scores, "select name where score is not null")) == 7


def test_and_binds_tighter_than_or(scores):
    """red and >=90, or anyone on green: ada, linus, barbara."""
    out = run_query(scores, 'select name where team == "red" and score >= 90 or team == "green"')
    assert sorted(out.column("name")) == ["ada", "barbara", "linus"]


def test_contains(scores):
    out = run_query(scores, 'select name where note contains "stead"')
    assert out.column("name") == ["linus"]


def test_order_by_and_limit(scores):
    out = run_query(scores, "select name, score order by score desc limit 2")
    assert out.column("name") == ["barbara", "ada"]


def test_order_by_ascending_by_default(scores):
    out = run_query(scores, "select name, score where score is not null order by score limit 1")
    assert out.column("name") == ["edsger"]


def test_dates_compare_as_dates(scores):
    out = run_query(scores, "select name where joined < 2019-01-01")
    assert sorted(out.column("name")) == ["alan", "barbara"]


def test_booleans(scores):
    out = run_query(scores, "select name where active == no")
    assert sorted(out.column("name")) == ["edsger", "grace"]


def test_group_by_with_aggregates(scores):
    out = run_query(scores, "group by team agg count(name) as n, mean(score) as avg order by n desc")
    rows = out.to_dicts()
    assert rows[0]["n"] == 3
    assert {r["team"] for r in rows} == {"red", "green", "blue"}


def test_default_alias(scores):
    out = run_query(scores, "group by team agg sum(score)")
    assert "sum_score" in out.columns


def test_where_is_applied_before_grouping(scores):
    out = run_query(scores, 'group by team agg count(name) as n where team != "blue"')
    assert {r["team"] for r in out.to_dicts()} == {"red", "green"}


def test_group_by_without_agg_is_refused(scores):
    with pytest.raises(QueryError, match="agg"):
        run_query(scores, "group by team")


def test_unknown_column_is_refused(scores):
    with pytest.raises(Exception):
        run_query(scores, "select nope")


def test_trailing_text_is_refused(scores):
    with pytest.raises(QueryError, match="trailing"):
        run_query(scores, "select name limit 2 extra")


def test_bad_start_is_refused(scores):
    with pytest.raises(QueryError, match="starts with"):
        run_query(scores, "fetch name")


def test_tokenise_keeps_quoted_strings_whole():
    assert tokenise('where note == "a b c"') == ["where", "note", "==", '"a b c"']
