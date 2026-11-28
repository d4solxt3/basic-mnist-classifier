"""
setup_agents.py: tell all three models how the dashboard reads the workspace.

    python setup_agents.py ~/research             # make the changes
    python setup_agents.py ~/research --dry-run   # only show what would change

It does two things in the workspace:

1. Adds (or updates) a "Working with the dashboard" section in AGENTS.md,
   between marker comments. The text comes from agent_rules.md next to this
   script; edit that file and re-run to change it. The rest of AGENTS.md is
   left as it is.
2. Makes CLAUDE.md, GEMINI.md and GPT.md links to AGENTS.md, so each model
   reads the same rules: Claude Code reads CLAUDE.md, Gemini CLI reads
   GEMINI.md, and Codex reads AGENTS.md itself (GPT.md is there for any other
   GPT tool you point at it). Where symlinks aren't allowed (Windows without
   developer mode) it writes a one-line file that imports AGENTS.md instead.

It never overwrites a file that has its own content; it tells you instead.
Standard library only.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

RULES_FILE = "AGENTS.md"
START = "<!-- research-dashboard:start -->"
END = "<!-- research-dashboard:end -->"
NOTE = ("<!-- Managed by dashboard/setup_agents.py: edit dashboard/agent_rules.md "
        "and re-run it rather than editing here. -->")
SECTION_SOURCE = Path(__file__).resolve().with_name("agent_rules.md")
# instruction file -> (model, name it uses in the workspace)
LINKS = {"CLAUDE.md": ("Claude", "claude"), "GEMINI.md": ("Gemini", "gemini"), "GPT.md": ("GPT", "gpt")}
IMPORT_LINE = "@AGENTS.md"  # Claude Code and Gemini CLI both inline files referenced like this


def section_text() -> str:
    body = SECTION_SOURCE.read_text(encoding="utf-8").strip()
    return f"{START}\n{NOTE}\n\n{body}\n\n{END}"


def section_state(agents_text: str) -> str:
    """'current', 'outdated' or 'missing' for the dashboard section in AGENTS.md."""
    start, end = agents_text.find(START), agents_text.find(END)
    if start < 0 or end < start:
        return "missing"
    return "current" if agents_text[start:end + len(END)] == section_text() else "outdated"


def link_state(root: Path, name: str) -> tuple[str, str]:
    """('ok' | 'missing' | 'differs', description) for an instruction file."""
    main, path = root / RULES_FILE, root / name
    if path.is_symlink():
        target = os.readlink(path)
        if main.exists() and path.resolve() == main.resolve():
            return "ok", f"link to {target}"
        return "differs", f"link to {target}, not to {RULES_FILE}"
    if path.is_file():
        text = path.read_text(encoding="utf-8", errors="replace")
        if main.is_file() and text == main.read_text(encoding="utf-8", errors="replace"):
            return "ok", f"identical copy of {RULES_FILE}"
        if any(line.strip() == IMPORT_LINE for line in text.splitlines()):
            return "ok", f"imports {RULES_FILE}"
        return "differs", f"has its own content and doesn't import {RULES_FILE}"
    return "missing", "missing"


def _write(path: Path, text: str) -> None:
    path = path.resolve()  # follow symlinks: write the target, keep the link
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        if path.exists():
            os.chmod(tmp, path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _stub(model: str, name: str) -> str:
    return (f"# Instructions for {model}\n\n"
            f"Your name in this workspace is `{name}`. The shared rules are in {RULES_FILE}, "
            f"imported below. If your tool didn't load them, read {RULES_FILE} now.\n\n"
            f"{IMPORT_LINE}\n")


def apply(root: str | Path, dry_run: bool = False) -> list[str]:
    """Make the changes (or, with dry_run, describe them). Returns one line per file."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"workspace not found: {root}")
    report = []
    def verb(present: str, past: str) -> str:
        return f"would {present}" if dry_run else past

    main = root / RULES_FILE
    section = section_text()
    if not main.exists():
        new = f"# Shared rules for all agents\n\n{section}\n"
        report.append(f"{RULES_FILE}: {verb('create it with the dashboard section', 'created it with the dashboard section')}")
    else:
        old = main.read_text(encoding="utf-8")
        state = section_state(old)
        if state == "current":
            new = None
            report.append(f"{RULES_FILE}: dashboard section already up to date")
        elif state == "outdated":
            start, end = old.find(START), old.find(END) + len(END)
            new = old[:start] + section + old[end:]
            report.append(f"{RULES_FILE}: {verb('update the dashboard section', 'updated the dashboard section')}")
        else:
            new = old.rstrip("\n") + "\n\n" + section + "\n"
            report.append(f"{RULES_FILE}: {verb('add the dashboard section at the end', 'added the dashboard section at the end')}")
    if new is not None and not dry_run:
        _write(main, new)

    for name, (model, who) in LINKS.items():
        state, desc = link_state(root, name)
        if state == "ok":
            report.append(f"{name}: already fine ({desc})")
        elif state == "differs":
            report.append(f"{name}: left alone, it {desc}. Add a line `{IMPORT_LINE}` to it, "
                          f"or delete it and run this again.")
        elif dry_run:
            report.append(f"{name}: would link to {RULES_FILE}")
        else:
            try:
                os.symlink(RULES_FILE, root / name)
                report.append(f"{name}: linked to {RULES_FILE}")
            except (OSError, NotImplementedError):
                (root / name).write_text(_stub(model, who), encoding="utf-8")
                report.append(f"{name}: symlinks not allowed here, wrote a file that imports {RULES_FILE}")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("workspace", type=Path, help="path to the research workspace")
    ap.add_argument("--dry-run", action="store_true", help="show what would change without writing")
    args = ap.parse_args(argv)
    try:
        for line in apply(args.workspace, dry_run=args.dry_run):
            print(line)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
