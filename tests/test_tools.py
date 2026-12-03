import pytest

from workstation.tools import files, notes
from workstation.tools.sandbox import SandboxError, resolve_in_workspace


@pytest.mark.parametrize("bad", ["../secret.txt", "/etc/passwd", "docs/../../x", "notes/.git/config"])
def test_sandbox_blocks_escapes(workspace, bad):
    with pytest.raises(SandboxError):
        resolve_in_workspace(workspace, bad)


def test_sandbox_blocks_symlink_escape(workspace, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    (workspace / "link.txt").symlink_to(outside)
    with pytest.raises(SandboxError):
        files.read_file(workspace, "link.txt")


def test_search_files_finds_content_and_names(workspace):
    hits = files.search_files(workspace, "stipend")
    assert any(h["path"] == "docs/engineering_handbook.md" and h["line"] > 0 for h in hits)
    assert any(h["line"] == 0 for h in files.search_files(workspace, "resume"))


def test_list_files_glob(workspace):
    assert "docs/resume.md" in files.list_files(workspace, "docs/*.md")
    assert files.list_files(workspace, "*.json") == ["calendar/events.json", "mail/inbox.json"]


def test_read_and_write_roundtrip(workspace):
    assert "Created" in files.write_file(workspace, "output/hello.md", "hi")
    assert files.read_file(workspace, "output/hello.md") == "hi"
    assert "Updated" in files.write_file(workspace, "output/hello.md", "bye")


def test_write_size_limit(workspace):
    with pytest.raises(ValueError):
        files.write_file(workspace, "big.txt", "x" * 100, max_bytes=10)


def test_notes_create_append_search(workspace):
    assert notes.add_note(workspace, "Ideas", "Use LangGraph").startswith("Created")
    assert notes.add_note(workspace, "Ideas", "Add evals").startswith("Appended")
    assert {"file": "notes/ideas.md", "title": "Ideas"} in notes.list_notes(workspace)
    assert notes.search_notes(workspace, "evals")[0]["file"] == "notes/ideas.md"
