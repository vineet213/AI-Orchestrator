from __future__ import annotations

import os
import random
import subprocess
from pathlib import Path

import pytest

from orchestrator.coders import edits as edits_module
from orchestrator.coders.edits import Edit, EditError, apply_edits, parse_edits, resolve_path
from orchestrator.workspace.git import GitWorkspace


def writes(reply: str) -> dict[str, str]:
    edits = parse_edits(reply)
    assert all(e.kind == "write" for e in edits)
    return {e.path: e.content for e in edits}


def replace(path: str, search: str, new: str) -> Edit:
    return Edit("replace", path, content=new, search=search)


# ---------------------------------------------------------------- parsing whole files

CODE = "x = 1\ny = 2\n"


@pytest.mark.parametrize(
    "reply",
    [
        "FILE: src/a.py\n```\nx = 1\ny = 2\n```\nEND FILE\n",
        "Sure! Here you go.\n\nFILE: src/a.py\n```python\nx = 1\ny = 2\n```\n\nHope this helps!",
        "FILE: src/a.py\r\n```python\r\nx = 1\r\ny = 2\r\n```\r\nEND FILE\r\n",
        "**File: `src/a.py`**\n\n```python\nx = 1\ny = 2\n```",
        "### FILE: src/a.py (new)\n~~~\nx = 1\ny = 2\n~~~",
        "**FILE:** src/a.py\nHere is the code:\n```python\nx = 1\ny = 2\n```",
        "`src/a.py`:\n```python\nx = 1\ny = 2\n```",
        "### src/a.py\n\n```python\nx = 1\ny = 2\n```",
        "1. src/a.py\n```python\nx = 1\ny = 2\n```",
        "```python src/a.py\nx = 1\ny = 2\n```",
        "```python:src/a.py\nx = 1\ny = 2\n```",
        '```python title="src/a.py"\nx = 1\ny = 2\n```',
        "```python\n# src/a.py\nx = 1\ny = 2\n```",
        "```js\n// filename: src/a.py\nx = 1\ny = 2\n```",
        "FILE: src/a.py\nx = 1\ny = 2\nEND FILE",
        "FILE: src/a.py\n```\nx = 1\ny = 2\nEND FILE",
        "```\nFILE: src/a.py\n```python\nx = 1\ny = 2\n```\n```",
        "```\nFILE: src/a.py\n```python\nx = 1\ny = 2\n```\nEND FILE\n```",
        "<think>FILE: no.py\n```\nbad\n```</think>\nFILE: src/a.py\n```\nx = 1\ny = 2\n```",
        "Here's the code for `src/a.py`:\n\n```python\nx = 1\ny = 2\n```",
        "First, create a new file named `src/a.py`:\n```python\nx = 1\ny = 2\n```",
        "1. Create a file called **src/a.py** with the following content:\n```python\nx = 1\ny = 2\n```",
        "### Step 1: Create `src/a.py`\n\n```python\nx = 1\ny = 2\n```",
        "1. **`src/a.py`** - the main file\n```python\nx = 1\ny = 2\n```",
        "1. **Create `src/a.py`:**\n\n   ```python\n   x = 1\n   y = 2\n   ```",
        "```python\nFILE: src/a.py\nx = 1\ny = 2\n```",
        "FILE: src/a.py\n```python\nx = 1\ny = 2\nEND FILE\n```",
        "### src/a.py\n```python\nx = 1\ny = 2\n```\nRun it:\n```\npython src/a.py\n```",
        "FILE: src/a.py\n```\nx = 1\ny = 2\n```\nRun it:\n```bash\npython src/a.py\n```",
    ],
)
def test_layouts_that_mean_one_file(reply):
    assert writes(reply) == {"src/a.py": CODE}


def test_several_files_with_and_without_end_markers():
    reply = "FILE: a.py\n```\na\n```\n\nNow the next one.\n\nFILE: b.py\n```\nb\n```\nEND FILE\nFILE: c.py\nc\n\nFILE: d.py\n```\n```\n"
    assert writes(reply) == {"a.py": "a\n", "b.py": "b\n", "c.py": "c\n", "d.py": ""}


README = "# Hi\n\n```\nnpm i\n```\n\nand\n\n```python\nx\n```\nbye\n"


def test_nested_fences():
    assert writes(f"FILE: README.md\n```markdown\n{README}```\nEND FILE\n") == {"README.md": README}
    assert writes(f"FILE: README.md\n````\n{README}````\n") == {"README.md": README}
    tagged = "# Hi\n```bash\nls\n```\nbye\n"
    assert writes(f"FILE: README.md\n```md\n{tagged}```\n") == {"README.md": tagged}
    docstring = '"""\n    ```\n    a\n    ```\n"""\n'
    assert writes(f"FILE: a.py\n```python\n{docstring}```\n") == {"a.py": docstring}


def test_unclear_or_missing_ends_are_errors_not_truncated_files():
    with pytest.raises(EditError, match="unclear where README.md ends"):
        parse_edits(f"FILE: README.md\n```\n{README}```\n")
    with pytest.raises(EditError, match="never ends"):
        parse_edits("FILE: a.py\n```python\nx = 1\ndef f(")
    with pytest.raises(EditError, match="no end"):
        parse_edits("FILE: a.py\nx = 1\ndef f(")


def test_file_content_that_looks_like_headers():
    yaml = "services:\n  file: x.yml\nfile: y.yml\n"
    assert writes(f"FILE: c.yml\n```yaml\n{yaml}```\nEND FILE") == {"c.yml": yaml}
    assert writes(f"FILE: c.yml\n{yaml}END FILE") == {"c.yml": yaml}


def test_shell_snippets_and_unnamed_blocks_are_not_files():
    with pytest.raises(EditError, match="without a file name"):
        parse_edits("Run:\n```bash\n# app.py\npython app.py\n```")
    with pytest.raises(EditError, match="without a file name"):
        parse_edits("```python\nx = 1\n```")
    with pytest.raises(EditError, match="no FILE, EDIT or DELETE"):
        parse_edits("I cannot do that.")


def test_diffs_are_refused():
    with pytest.raises(EditError, match="do not send a diff"):
        parse_edits("FILE: a.py\n```diff\n-x\n+y\n```")


def test_delete():
    assert parse_edits("DELETE: src/old.py\nI strip `<think>` tags.\nDELETE: b.py") == [
        Edit("delete", "src/old.py"),
        Edit("delete", "b.py"),
    ]


WRITE = "FILE: a.py\n```\nx = 1\n```\nEND FILE\n"


@pytest.mark.parametrize(
    "text",
    [
        "Sure.\n<think>\nDELETE: other.py\nNo, keep it.\n</think>",
        "Sure. <think>I could\nDELETE: other.py\n</think> No.",
        "```\n<think>\nDELETE: other.py\n</think>\n```",
        "DELETE: other.py\nNo, keep it.\n</think>",  # the template swallowed the opening tag
        "- Delete: other.py",
        "* DELETE: other.py",
        "**DELETE: other.py**",
        "delete: other.py",
        " DELETE: other.py",
        "DELETE: `other.py`",
        "DELETE: other.py (not needed)",
        "DELETE FILE: other.py",
        "DELETE: nothing here",
        "```\nTo remove it, write\nDELETE: other.py\n```",
    ],
)
def test_only_a_plain_line_deletes(text):
    assert [(e.kind, e.path) for e in parse_edits(f"{text}\n{WRITE}")] == [("write", "a.py")]
    with pytest.raises(EditError):
        parse_edits(text)


def test_unfinished_thought_and_trailing_summary_do_not_delete():
    assert len(parse_edits(f"{WRITE}Summary:\n- Delete: other.py\n")) == 1
    assert len(parse_edits(f"{WRITE}<think>\nDELETE: other.py\n")) == 1
    with pytest.raises(EditError, match="unclear whether the DELETE line"):
        parse_edits("FILE: notes.txt\nWrite\nDELETE: other.py\nto delete.\nEND FILE")


def test_think_tags_in_file_contents_survive():
    text = "<think>\nDELETE: b.py\n</think>\n"
    assert writes(f"<think>hm</think>\nFILE: a.txt\n```\n{text}```\nEND FILE") == {"a.txt": text}
    reply = "EDIT: a.py\n<<<<<<< SEARCH\n<think>\n=======\n</think>\n>>>>>>> REPLACE"
    assert parse_edits(reply) == [replace("a.py", "<think>\n", "</think>\n")]


# ---------------------------------------------------------------- parsing SEARCH/REPLACE

BLOCK = "<<<<<<< SEARCH\nold\n=======\nnew\n>>>>>>> REPLACE\n"


@pytest.mark.parametrize(
    "reply",
    [
        f"EDIT: a.py\n{BLOCK}",
        f"FILE: a.py\n{BLOCK}",
        f"FILE: a.py\n```python\n{BLOCK}```\n",
        f"a.py\n```python\n{BLOCK}```\n",
        f"```python\na.py\n{BLOCK}```\n",
        f"```python\n# a.py\n{BLOCK}```\n",
        f"```\nEDIT: a.py\n{BLOCK}```\n",
        f"EDIT: a.py\nReplace the old line:\n\n{BLOCK}",
        "EDIT: a.py\n<<<<<< SEARCH\nold\n======\nnew\n>>>>>> REPLACE",
    ],
)
def test_layouts_that_mean_one_replacement(reply):
    assert parse_edits(reply) == [replace("a.py", "old\n", "new\n")]


def test_many_blocks_go_to_the_right_files():
    reply = (
        f"EDIT: a.py\n```\n{BLOCK}\n{BLOCK}```\nsome prose\n\nb.py\n```\n{BLOCK}```\nprose\nEDIT: c.py\n{BLOCK}\n"
        "FILE: d.py\n```\nd\n```\n"
    )
    assert [e.path for e in parse_edits(reply)] == ["a.py", "a.py", "b.py", "c.py", "d.py"]


def test_stray_fence_does_not_swallow_the_next_edit():
    reply = f"EDIT: a.py\n{BLOCK}```\nprose\nEDIT: b.py\n```\n{BLOCK}```\n"
    assert [e.path for e in parse_edits(reply)] == ["a.py", "b.py"]


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (BLOCK, "no file name"),
        ("EDIT: a.py\n<<<<<<< SEARCH\nold\n=======\nnew\n", "no `>>>>>>> REPLACE`"),
        (f"EDIT: a.py\n<<<<<<< SEARCH\nold\n=======\nnew\n{BLOCK}", "no `>>>>>>> REPLACE`"),
        ("EDIT: a.py\n<<<<<<< SEARCH\nold\n>>>>>>> REPLACE", "no ======= line"),
        ("EDIT: a.py\n<<<<<<< SEARCH\na\n=======\nb\n=======\nc\n>>>>>>> REPLACE", "more than one"),
        ("EDIT: a.py\nx = 1\n", "not followed by"),
        (f"EDIT: a.py\nx = 1\nEDIT: b.py\n{BLOCK}", "a.py is not followed by"),
    ],
)
def test_broken_blocks(reply, message):
    with pytest.raises(EditError, match=message):
        parse_edits(reply)


def test_blank_lines_in_a_block_are_kept():
    edit = parse_edits("EDIT: a\n<<<<<<< SEARCH\nx\n\n=======\n\n>>>>>>> REPLACE")[0]
    assert (edit.search, edit.content) == ("x\n\n", "\n")


def test_parser_never_crashes_on_noise():
    pieces = [
        *(
            "FILE: a.py",
            "EDIT: b.py",
            "DELETE: c.py",
            "```",
            "```python",
            "````",
            "~~~",
            "END FILE",
            "",
            "x = 1",
        ),
        *("<think>", "x </think> y", "### Create `g.py`:"),
        *("<<<<<<< SEARCH", "=======", ">>>>>>> REPLACE", "# src/d.py", "e.py", "file: f.yml", "prose here"),
    ]
    rng = random.Random(1)
    for _ in range(20000):
        reply = "\n".join(rng.choices(pieces, k=rng.randint(0, 14)))
        try:
            assert parse_edits(reply)
        except EditError:
            pass


# ---------------------------------------------------------------- applying


def test_create_change_and_delete_together(tmp_path):
    (tmp_path / "a.py").write_text("one\ntwo\nthree\n")
    (tmp_path / "old.py").write_text("x\n")
    changed = apply_edits(
        tmp_path,
        [replace("a.py", "two\n", "2\n2b\n"), Edit("write", "p/q/new.py", "n\n"), Edit("delete", "old.py")],
    )
    assert changed == ["a.py", "p/q/new.py", "old.py"]
    assert (tmp_path / "a.py").read_text() == "one\n2\n2b\nthree\n"
    assert (tmp_path / "p/q/new.py").read_text() == "n\n"
    assert not (tmp_path / "old.py").exists()


def snapshot(root: Path) -> dict[str, bytes | None]:
    return {str(p.relative_to(root)): p.read_bytes() if p.is_file() else None for p in root.rglob("*")}


def test_one_bad_edit_means_no_change_and_all_problems_are_listed(tmp_path):
    (tmp_path / "a.py").write_text("one\n")
    before = snapshot(tmp_path)
    with pytest.raises(EditError) as info:
        apply_edits(
            tmp_path,
            [
                replace("a.py", "one\n", "1\n"),
                Edit("write", "d/new.py", "n\n"),
                replace("a.py", "nope\n", "1\n"),
                Edit("delete", "gone.py"),
            ],
        )
    assert "not found" in str(info.value) and "gone.py does not exist" in str(info.value)
    assert snapshot(tmp_path) == before


def test_write_failure_rolls_everything_back(tmp_path, monkeypatch):
    (tmp_path / "a.py").write_text("one\n")
    (tmp_path / "b.py").write_text("two\n")
    before = snapshot(tmp_path)
    real_store, calls = edits_module._store, []

    def store(path, data):
        calls.append(path)
        if len(calls) == 4:
            path.write_bytes(b"half")
            raise OSError("disk full")
        real_store(path, data)

    monkeypatch.setattr(edits_module, "_store", store)
    with pytest.raises(EditError, match="disk full"):
        apply_edits(
            tmp_path,
            [
                Edit("write", "a.py", "1\n"),
                Edit("delete", "b.py"),
                Edit("write", "x/y.py", "n\n"),
                Edit("write", "z.py", "n\n"),
            ],
        )
    assert snapshot(tmp_path) == before


def test_newlines_bom_and_missing_final_newline_are_kept(tmp_path):
    file = tmp_path / "a.txt"
    file.write_bytes(b"\xef\xbb\xbfone\r\ntwo\r\nthree")
    apply_edits(tmp_path, [replace("a.txt", "one\n", "1\n1b\n"), replace("a.txt", "three\n", "3\n")])
    assert file.read_bytes() == b"\xef\xbb\xbf1\r\n1b\r\ntwo\r\n3"
    apply_edits(tmp_path, [Edit("write", "a.txt", "x\ny\n")])
    assert file.read_bytes() == b"\xef\xbb\xbfx\r\ny\r\n"


def test_mixed_newlines_elsewhere_and_form_feeds_are_untouched(tmp_path):
    file = tmp_path / "a.txt"
    file.write_bytes(b"a\r\nb\nc\x0cd\ne\n")
    apply_edits(tmp_path, [replace("a.txt", "e\n", "E\n")])
    assert file.read_bytes() == b"a\r\nb\nc\x0cd\nE\n"


def test_file_mode_is_kept(tmp_path):
    file = tmp_path / "run.sh"
    file.write_text("echo a\n")
    file.chmod(0o755)
    mode = file.stat().st_mode
    apply_edits(tmp_path, [replace("run.sh", "echo a\n", "echo b\n")])
    assert file.stat().st_mode == mode


SOURCE = "class A:\n    def f(self):\n        return 1   \n\n    def g(self):\n        return 2\n"


def test_trailing_whitespace_and_indentation_are_forgiven(tmp_path):
    file = tmp_path / "a.py"
    file.write_text(SOURCE)
    apply_edits(tmp_path, [replace("a.py", "        return 1\n", "        return 10\n")])
    apply_edits(
        tmp_path,
        [replace("a.py", "def g(self):\n    return 2\n", "def g(self):\n    if 1:\n\n        return 20\n")],
    )
    assert file.read_text() == (
        "class A:\n    def f(self):\n        return 10\n\n"
        "    def g(self):\n        if 1:\n\n            return 20\n"
    )
    apply_edits(tmp_path, [replace("a.py", "            def f(self):\n", "            def h(self):\n")])
    assert "\n    def h(self):\n" in file.read_text()


def test_uneven_indentation_is_not_a_match(tmp_path):
    (tmp_path / "a.py").write_text(SOURCE)
    with pytest.raises(EditError, match="not found"):
        apply_edits(tmp_path, [replace("a.py", "def g(self):\nreturn 2\n", "pass\n")])


def test_exact_match_beats_a_looser_one(tmp_path):
    (tmp_path / "a.py").write_text("  x\nx\n")
    apply_edits(tmp_path, [replace("a.py", "x\n", "y\n")])
    assert (tmp_path / "a.py").read_text() == "  x\ny\n"


def test_blank_lines_around_search(tmp_path):
    (tmp_path / "a.py").write_text("a\nb\nc\n")
    apply_edits(tmp_path, [replace("a.py", "\nb\n\n", "\nB\n\n")])
    assert (tmp_path / "a.py").read_text() == "a\nB\nc\n"


def test_ambiguous_and_missing_matches_say_where(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\nfoo(bar)\nx = 1\n")
    with pytest.raises(EditError, match=r"occurs 2 times \(at lines 1, 3\)"):
        apply_edits(tmp_path, [replace("a.py", "x = 1\n", "x = 2\n")])
    with pytest.raises(EditError, match=r"(?s)closest place, at line 2, is:\nfoo\(bar\)"):
        apply_edits(tmp_path, [replace("a.py", "foo(baz)\n", "x\n")])


def test_replacing_with_nothing_and_whole_file(tmp_path):
    (tmp_path / "a.py").write_text("a\nb\n")
    apply_edits(tmp_path, [replace("a.py", "b\n", "")])
    assert (tmp_path / "a.py").read_text() == "a\n"


def test_empty_search(tmp_path):
    (tmp_path / "a.py").write_text("a\n")
    (tmp_path / "empty.py").write_text("")
    with pytest.raises(EditError, match="SEARCH part is empty"):
        apply_edits(tmp_path, [replace("a.py", "", "b\n")])
    apply_edits(tmp_path, [replace("empty.py", "", "b\n"), replace("new.py", "", "c\n")])
    assert (tmp_path / "empty.py").read_text() == "b\n" and (tmp_path / "new.py").read_text() == "c\n"


def test_no_change_is_an_error(tmp_path):
    (tmp_path / "a.py").write_text("a\n")
    with pytest.raises(EditError, match="change nothing"):
        apply_edits(tmp_path, [Edit("write", "a.py", "a\n")])


def test_binary_other_encodings_and_folders(tmp_path):
    (tmp_path / "b.bin").write_bytes(b"\0\1")
    (tmp_path / "l.txt").write_bytes("é\n".encode("latin-1"))
    (tmp_path / "dir").mkdir()
    for path in ("b.bin", "l.txt", "dir", "l.txt/x.py"):
        with pytest.raises(EditError):
            apply_edits(tmp_path, [Edit("write", path, "x\n")])


# ---------------------------------------------------------------- lost code


def test_truncated_rewrite_is_refused(tmp_path):
    old = "".join(f"line {n}\n" for n in range(100))
    (tmp_path / "a.py").write_text(old)
    with pytest.raises(EditError, match="100 lines but your version has only 3"):
        apply_edits(tmp_path, [Edit("write", "a.py", "a\nb\nc\n")])
    apply_edits(tmp_path, [Edit("write", "a.py", "".join(f"new {n}\n" for n in range(60)))])


PLACEHOLDERS = [
    "# ... rest of code unchanged ...",
    "    # ...",
    "// ... existing code ...",
    "// rest of the file remains the same",
    "/* ... */",
    "<!-- rest of the content unchanged -->",
    "{/* ... existing imports ... */}",
    "# existing code here",
    "# Rest of the code...",
    "... rest of the code unchanged ...",
    "# … (rest of the functions)",
]


@pytest.mark.parametrize("line", PLACEHOLDERS)
def test_placeholders_are_refused(tmp_path, line):
    (tmp_path / "a.py").write_text("a\nb\n")
    with pytest.raises(EditError, match="code you left out"):
        apply_edits(tmp_path, [Edit("write", "a.py", f"a\n{line}\n")])
    with pytest.raises(EditError, match="code you left out"):
        apply_edits(tmp_path, [replace("a.py", "b\n", f"{line}\n")])


@pytest.mark.parametrize(
    "line",
    [
        "    ...",
        "x: tuple[int, ...]",
        "# Loading...",
        "# the rest of the arguments are passed on",
        "# same as numpy.sum",
        "# other helpers",
        "console.log('...')",
        "...rest,",
        "const { a, ...rest } = b",
        "## Existing users",
        "---",
    ],
)
def test_ordinary_lines_are_not_placeholders(tmp_path, line):
    (tmp_path / "a.py").write_text("a\n")
    apply_edits(tmp_path, [Edit("write", "a.py", f"a\n{line}\n")])


def test_a_placeholder_that_was_already_there_is_fine(tmp_path):
    (tmp_path / "a.py").write_text("a\n# ...\n")
    apply_edits(tmp_path, [Edit("write", "a.py", "b\n# ...\n")])


# ---------------------------------------------------------------- paths


@pytest.mark.parametrize(
    "path",
    [
        *(
            "/etc/passwd",
            "\\\\server\\share\\x",
            "\\x.py",
            "C:\\x.py",
            "c:x.py",
            "~/x.py",
            "",
            " ",
            "dir/",
            ".",
        ),
        *("../x.py", "a/../../x.py", "a\\..\\..\\x.py", ".. /x.py", "a/../b.py", "..."),
        *(".git/config", ".GIT/hooks/pre-commit", "sub/.git/config", ".git", ".git./config", ".git /config"),
        *("a\\.Git\\config", ".git::$INDEX_ALLOCATION/config", "git~1/config", ".g\u200cit/config"),
        *(".orchestrator/runs/x.json", ".Orchestrator\\x", "ORCHES~1/x", "a\0b", "a\nb"),
    ],
)
def test_forbidden_paths(tmp_path, path):
    with pytest.raises(EditError):
        resolve_path(tmp_path, path)
    with pytest.raises(EditError):
        apply_edits(tmp_path, [Edit("write", path, "x\n")])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("path", "clean"),
    [
        ("./a.py", "a.py"),
        ("a\\b.py", "a/b.py"),
        (".gitignore", ".gitignore"),
        (".github/x.yml", ".github/x.yml"),
    ],
)
def test_allowed_paths(tmp_path, path, clean):
    assert resolve_path(tmp_path, path)[0] == clean


@pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")
def test_links(tmp_path):
    repo, outside = tmp_path / "repo", tmp_path / "outside"
    (repo / ".git").mkdir(parents=True)
    (repo / "real").mkdir()
    outside.mkdir()
    (outside / "f.txt").write_text("safe\n")
    (repo / "out").symlink_to(outside)
    (repo / "f.txt").symlink_to(outside / "f.txt")
    (repo / "g").symlink_to(repo / ".git")
    (repo / "in").symlink_to(repo / "real")
    (repo / "loop").symlink_to(repo / "loop")
    for path in ("out/x.py", "f.txt", "g/config", "loop"):
        with pytest.raises(EditError):
            apply_edits(repo, [Edit("write", path, "x\n")])
    with pytest.raises(EditError, match="is a link"):
        apply_edits(repo, [Edit("delete", "in")])
    apply_edits(repo, [Edit("write", "in/x.py", "x\n")])
    assert (repo / "real/x.py").exists() and (outside / "f.txt").read_text() == "safe\n"


# ---------------------------------------------------------------- protected and ignored files


def test_several_titled_blocks():
    reply = "### `a.py`\n```python\nx = 1\n```\n\n### `requirements.txt`\n```\nFlask\n```\n"
    assert writes(reply) == {"a.py": "x = 1\n", "requirements.txt": "Flask\n"}


@pytest.mark.parametrize("intro", ["Here is how to call `a.py`:", "Create a route in `a.py`:"])
def test_a_snippet_that_mentions_a_file_is_not_the_file(intro):
    with pytest.raises(EditError, match="without a file name"):
        parse_edits(f"{intro}\n```python\nx = 1\n```")


@pytest.fixture
def git_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.name", "T"], ["config", "user.email", "t@example.com"]):
        subprocess.run(["git", *args], cwd=repo, check=True)
    (repo / ".gitignore").write_text(".env\nlocal.db\ncache/\n")
    (repo / "app.py").write_text("x = 1\n")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "first"], cwd=repo, check=True)
    (repo / ".env").write_text("TOKEN=PRIVATE\n")
    (repo / "local.db").write_text("PRIVATE\n")
    (repo / "cache").mkdir()
    (repo / "cache/x.txt").write_text("PRIVATE\n")
    return repo


def every_kind(path: str) -> list[Edit]:
    return [Edit("delete", path), Edit("write", path, "x\n"), replace(path, "nope\n", "x\n")]


def refused(repo: Path, path: str) -> None:
    before = snapshot(repo)
    for edit in every_kind(path):
        with pytest.raises(EditError) as info:
            apply_edits(repo, [edit])
        assert "PRIVATE" not in str(info.value)
    assert snapshot(repo) == before


@pytest.mark.parametrize(
    "path",
    [
        ".env",
        ".ENV",
        "sub/.env",
        ".e\u200cnv",
        ".orchestrator.yaml",
        "opencode.json",
        "local.db",
        "cache/x.txt",
    ],
)
def test_protected_and_ignored_files_are_refused(git_repo, path):
    refused(git_repo, path)


def test_ignored_files_stay_off_limits_when_gitignore_changes(git_repo):
    GitWorkspace(git_repo).create_branch("orchestrator/x")
    apply_edits(git_repo, [Edit("write", ".gitignore", "# nothing\n")])
    refused(git_repo, "local.db")


@pytest.mark.skipif(os.name == "nt", reason="links need extra rights on Windows")
def test_other_names_of_protected_files_are_refused(git_repo):
    (git_repo / "soft.txt").symlink_to(".env")
    (git_repo / "soft2.txt").symlink_to("local.db")
    os.link(git_repo / ".env", git_repo / "hard.txt")
    os.link(git_repo / "local.db", git_repo / "hard2.txt")
    for path in ("soft.txt", "soft2.txt", "hard.txt", "hard2.txt"):
        refused(git_repo, path)


def test_ordinary_files_and_new_ignored_ones_are_fine(git_repo):
    (git_repo / "force.db").write_text("a\n")
    (git_repo / ".gitignore").write_text("*.db\n")
    subprocess.run(["git", "add", "-f", "force.db"], cwd=git_repo, check=True)
    writes = [Edit("write", p, "y\n") for p in ("app.py", "force.db", "new.db", ".env.example", "a[1].py")]
    assert len(apply_edits(git_repo, writes)) == 5
    apply_edits(git_repo, [Edit("write", "a[1].py", "z\n")])
