import re

import mistune


def md(*plugins):
    return mistune.create_markdown(plugins=list(plugins))


def test_table_alignment():
    html = md("table")("| a | b | c |\n|:---|:---:|---:|\n| 1 | 2 | 3 |\n")
    assert re.findall(r"text-align:(\w+)", html) == ["left", "center", "right"] * 2


def test_table_needs_equal_columns():
    assert "<table>" not in md("table")("| a | b |\n|---|\n| 1 | 2 |\n")


def test_footnote_numbers():
    html = md("footnotes")("a[^x] b[^y] c[^x]\n\n[^x]: one\n[^y]: two\n")
    assert re.findall(r'href="#fn-(\d+)"', html) == ["1", "2", "1"]


def test_task_list_marks():
    html = md("task_lists")("- [X] a\n- [ ] b\n")
    assert html.count("checked/>") == 1


def test_definition_list():
    assert "<dd>one</dd>" in md("def_list")("A\n: one\n")
    assert "<dd><p>one</p>" in md("def_list")("A\n\n: one\n")


def test_strikethrough_and_url():
    assert "<del>a</del>" in md("strikethrough")("~~a~~")
    assert '<a href="https://a.example/b">' in md("url")("see https://a.example/b now")


def test_abbreviation():
    html = md("abbr")("The HTML text\n\n*[HTML]: Hyper Text\n")
    assert '<abbr title="Hyper Text">HTML</abbr> text' in html
