"""Tests for setup_agents.py (python -m pytest tests)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import setup_agents as sa  # noqa: E402


def snapshot(root: Path) -> dict:
    return {p.name: (p.is_symlink(), p.read_text()) for p in sorted(root.iterdir())}


def test_adds_section_and_links_once(tmp_path):
    (tmp_path / "AGENTS.md").write_text("# Our rules\n\nBe careful.\n")
    os.symlink("AGENTS.md", tmp_path / "CLAUDE.md")
    report = sa.apply(tmp_path)
    text = (tmp_path / "AGENTS.md").read_text()
    assert text.startswith("# Our rules\n\nBe careful.\n\n" + sa.START)
    assert text.rstrip().endswith(sa.END)
    assert "### Your name" in text and sa.section_state(text) == "current"
    for name in ("GEMINI.md", "GPT.md"):
        assert (tmp_path / name).is_symlink() and os.readlink(tmp_path / name) == "AGENTS.md"
    assert any("CLAUDE.md: already fine" in line for line in report)
    before = snapshot(tmp_path)
    second = sa.apply(tmp_path)  # running again changes nothing
    assert snapshot(tmp_path) == before
    assert all("already" in line for line in second)


def test_updates_outdated_section_in_place(tmp_path):
    old = f"top\n\n{sa.START}\nold text\n{sa.END}\n\nbottom\n"
    (tmp_path / "AGENTS.md").write_text(old)
    assert sa.section_state(old) == "outdated"
    sa.apply(tmp_path)
    text = (tmp_path / "AGENTS.md").read_text()
    assert text.startswith("top\n\n" + sa.START) and text.endswith(sa.END + "\n\nbottom\n")
    assert "old text" not in text and text.count(sa.START) == 1


def test_never_overwrites_own_content(tmp_path):
    (tmp_path / "AGENTS.md").write_text("rules\n")
    (tmp_path / "GEMINI.md").write_text("my own gemini notes\n")
    (tmp_path / "GPT.md").write_text("gpt notes\n\n@AGENTS.md\n")
    report = sa.apply(tmp_path)
    assert (tmp_path / "GEMINI.md").read_text() == "my own gemini notes\n"
    assert any(line.startswith("GEMINI.md: left alone") for line in report)
    assert sa.link_state(tmp_path, "GPT.md")[0] == "ok"  # imports AGENTS.md
    assert sa.link_state(tmp_path, "GEMINI.md")[0] == "differs"


def test_dry_run_writes_nothing(tmp_path):
    (tmp_path / "AGENTS.md").write_text("rules\n")
    before = snapshot(tmp_path)
    report = sa.apply(tmp_path, dry_run=True)
    assert snapshot(tmp_path) == before
    assert all("would" in line for line in report)


def test_creates_agents_md_and_falls_back_without_symlinks(tmp_path, monkeypatch):
    def no_symlinks(*_args, **_kwargs):
        raise OSError("symlinks not permitted")

    monkeypatch.setattr(os, "symlink", no_symlinks)
    sa.apply(tmp_path)
    assert sa.section_state((tmp_path / "AGENTS.md").read_text()) == "current"
    gemini = (tmp_path / "GEMINI.md").read_text()
    assert "`gemini`" in gemini and "@AGENTS.md" in gemini
    assert all(sa.link_state(tmp_path, n)[0] == "ok" for n in sa.LINKS)


def test_missing_workspace(tmp_path):
    with pytest.raises(FileNotFoundError):
        sa.apply(tmp_path / "nope")
