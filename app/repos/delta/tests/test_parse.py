import sqlparse


def first(text):
    return sqlparse.parse(text)[0].tokens[0]


def test_names():
    assert first("a.b as c").get_alias() == "c"
    assert first("a.b as c").get_real_name() == "b"
    assert first("a.b").get_parent_name() == "a"


def test_quoted_names():
    assert first('"users"').get_real_name() == "users"
    assert first("`users`").get_real_name() == "users"


def test_ordering():
    assert first("a desc").get_ordering() == "DESC"
    assert first("a").get_ordering() is None


def test_statement_type():
    assert sqlparse.parse("insert into t values (1)")[0].get_type() == "INSERT"


def test_split():
    assert sqlparse.split("select 1; select 2;") == ["select 1;", "select 2;"]
    assert sqlparse.split("select ';'; select 2") == ["select ';';", "select 2"]


def test_split_on_go():
    assert sqlparse.split("select 1\nGO\nselect 2") == ["select 1\nGO", "select 2"]
    assert sqlparse.split("select 1\nGO 2\nselect 2") == ["select 1\nGO 2", "select 2"]


def test_case_expression():
    text = "select case when a then 1 else 2 end from t"
    assert str(sqlparse.parse(text)[0]) == text
