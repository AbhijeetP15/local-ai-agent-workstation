import pytest

from workstation.tools import files, git_tools, notes, shell
from workstation.tools.sandbox import SandboxError, resolve_in_workspace


@pytest.mark.parametrize("bad", ["../secret.txt", "/etc/passwd", "docs/../../x", "project/.git/config"])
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
    hits = files.search_files(workspace, "OutOfStockError")
    assert any(h["path"] == "project/src/inventory.py" and h["line"] > 0 for h in hits)
    assert any(h["line"] == 0 for h in files.search_files(workspace, "pricing"))


def test_list_files_glob(workspace):
    assert "docs/resume.md" in files.list_files(workspace, "docs/*.md")
    assert all(p.endswith(".py") for p in files.list_files(workspace, "*.py"))


def test_read_and_write_roundtrip(workspace):
    assert "Created" in files.write_file(workspace, "output/hello.md", "hi")
    assert files.read_file(workspace, "output/hello.md") == "hi"
    assert "Updated" in files.write_file(workspace, "output/hello.md", "bye")


def test_write_size_limit(workspace):
    with pytest.raises(ValueError):
        files.write_file(workspace, "big.txt", "x" * 100, max_bytes=10)


def test_git_tools(workspace):
    log = git_tools.git_log(workspace, "project")
    assert "Add pricing with bulk discounts" in log
    assert len(log.splitlines()) == 4
    assert "pricing.py" in git_tools.git_status(workspace, "project")
    assert "apply_coupon" in git_tools.git_diff(workspace, "project")


@pytest.mark.parametrize("file", ["src/pricing.py", "project/src/pricing.py", "pricing.py"])
def test_git_diff_accepts_common_path_styles(workspace, file):
    assert "apply_coupon" in git_tools.git_diff(workspace, "project", file)


def test_git_on_non_repo_errors(workspace):
    with pytest.raises(git_tools.GitError):
        git_tools.git_log(workspace, "docs")


def test_notes_create_append_search(workspace):
    assert notes.add_note(workspace, "Ideas", "Use LangGraph").startswith("Created")
    assert notes.add_note(workspace, "Ideas", "Add evals").startswith("Appended")
    assert {"file": "notes/ideas.md", "title": "Ideas"} in notes.list_notes(workspace)
    assert notes.search_notes(workspace, "evals")[0]["file"] == "notes/ideas.md"


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf project",
        "curl http://example.com",
        "ls | sh",
        "echo hi > x.txt",
        "git push",
        "python -c 'print(1)'",
        "cat /etc/passwd",
        "cat ../x",
    ],
)
def test_demo_shell_policy_blocks(workspace, command):
    with pytest.raises(shell.ShellPolicyError):
        shell.run_shell(workspace, command, demo_mode=True)


def test_shell_runs_allowed_commands(workspace):
    assert "exit code 0" in shell.run_shell(workspace, "ls docs", demo_mode=True)
    out = shell.run_shell(workspace, "python -m pytest project/tests -q", demo_mode=True)
    assert "3 passed" in out


def test_shell_never_uses_a_shell_even_outside_demo(workspace):
    with pytest.raises(shell.ShellPolicyError):
        shell.run_shell(workspace, "ls && rm -rf .", demo_mode=False)
