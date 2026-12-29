import pytest
import sqlparse
from sqlparse.exceptions import SQLParseError


def test_case():
    assert sqlparse.format("select a from b", keyword_case="upper") == "SELECT a FROM b"
    assert sqlparse.format('select aB, "aB"', identifier_case="upper") == 'select AB, "aB"'


def test_comments():
    assert sqlparse.format("select 1 -- x\n", strip_comments=True).strip() == "select 1"


def test_strip_whitespace():
    assert sqlparse.format("select   a  from t", strip_whitespace=True) == "select a from t"


def test_truncate_strings():
    assert sqlparse.format("select 'abcdef'", truncate_strings=6) == "select 'abcdef'"
    assert sqlparse.format("select 'abcdefg'", truncate_strings=6) == "select 'abcdef[...]'"


def test_truncate_strings_limits():
    assert sqlparse.format("select 1", truncate_strings=2) == "select 1"
    with pytest.raises(SQLParseError):
        sqlparse.format("select 1", truncate_strings=0)


def test_reindent():
    assert sqlparse.format("select a, b from t where x = 1", reindent=True) == (
        "select a,\n       b\nfrom t\nwhere x = 1")


def test_reindent_comma_first():
    assert sqlparse.format("select a, b from t", reindent=True, comma_first=True) == (
        "select a\n     , b\nfrom t")


def test_python_output():
    assert sqlparse.format("select 'a'", output_format="python") == "sql = 'select \\'a\\''"


def test_php_output():
    assert sqlparse.format("select 1", output_format="php") == '$sql = "select 1";'
