from semble.locate.issue import Frame, parse_issue

ISSUE = """\
QuerySet.get_or_create fails for `defaults`
<!-- Please read CONTRIBUTING.md and fill in template_field -->
Calling the manager raises, see https://github.com/o/r/blob/abc/django/db/models/query.py#L10-L12.
It is probably caused by save_base in django/db/models/base.py:88.

```python
obj = Model.objects.get_or_create(name=value)
```

```
Traceback (most recent call last):
  File "/home/me/app.py", line 3, in <module>
    run()
  File "/venv/lib/site-packages/django/db/models/query.py", line 581, in get_or_create
    return self.get(**kwargs)
```
"""


def test_mentions_are_weighted_by_where_they_appear() -> None:
    """Names in the title count most, then inline code, prose and code blocks."""
    mentions = parse_issue(ISSUE).mentions
    assert mentions["QuerySet.get_or_create"] > mentions["defaults"] > mentions["save_base"]
    assert mentions["save_base"] > mentions["Model.objects.get_or_create"]


def test_plain_words_and_template_comments_are_not_mentions() -> None:
    """Ordinary English, builtins and hidden template instructions would only add noise."""
    mentions = parse_issue(ISSUE).mentions
    assert not {"Calling", "manager", "template_field", "self", "CONTRIBUTING.md"} & mentions.keys()


def test_frames_keep_call_order() -> None:
    """Frames are returned outermost first; <module> isn't a function name."""
    assert parse_issue(ISSUE).frames == [
        Frame("/home/me/app.py", 3, None),
        Frame("/venv/lib/site-packages/django/db/models/query.py", 581, "get_or_create"),
    ]


def test_paths_carry_line_ranges() -> None:
    """Both GitHub anchors and path:line references are understood."""
    paths = parse_issue(ISSUE).paths
    assert paths["github.com/o/r/blob/abc/django/db/models/query.py"] == {10, 11, 12}
    assert paths["django/db/models/base.py"] == {88}


def test_pytest_style_frames() -> None:
    """Pytest prints path:line: in function."""
    issue = parse_issue("Crash\n\nsrc/_pytest/python.py:1234: in runtest\n    self.funcargs\n")
    assert issue.frames == [Frame("src/_pytest/python.py", 1234, "runtest")]
    assert issue.paths == {}


def test_empty_issue() -> None:
    """An empty issue parses to no signals."""
    issue = parse_issue("  \n ")
    assert (issue.title, issue.mentions, issue.paths, issue.frames) == ("", {}, {}, [])
