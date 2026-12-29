import mistune
from mistune.renderers.markdown import MarkdownRenderer
from mistune.toc import add_toc_hook, render_toc_ul


def test_blocks():
    html = mistune.html("# T\n\na *b* **c** `d`\n\n1. x\n2. y\n\n> q\n")
    for piece in ("<h1>T</h1>", "<em>b</em>", "<strong>c</strong>", "<code>d</code>", "<ol>",
                  "<blockquote>"):
        assert piece in html


def test_reference_links_ignore_case():
    assert '<a href="/start">Docs</a>' in mistune.html("[Docs][HOME]\n\n[home]: /start\n")


def test_harmful_links():
    assert "#harmful-link" in mistune.html("[a](javascript:alert)")
    assert "#harmful-link" in mistune.html("[a](JavaScript:alert)")


def test_text_is_escaped():
    assert mistune.create_markdown()("a < b & c") == "<p>a &lt; b &amp; c</p>\n"


def test_markdown_round_trip():
    md = mistune.create_markdown(renderer=MarkdownRenderer())
    assert md("# T\n\n[a](/b)\n") == "# T\n\n[a](/b)\n"


def test_markdown_fence_is_long_enough():
    md = mistune.create_markdown(renderer=MarkdownRenderer())
    source = "    ```\n    x\n    ```\n    ~~~\n    y\n    ~~~\n"
    assert md(source) == "````\n```\nx\n```\n~~~\ny\n~~~\n````\n"


def test_table_of_contents():
    md = mistune.create_markdown()
    add_toc_hook(md, 1, 2)
    _, state = md.parse("# a\n\n## b\n\n### c\n")
    assert [item[2] for item in state.env["toc_items"]] == ["a", "b"]
    assert render_toc_ul(state.env["toc_items"]).count("<li>") == 2
