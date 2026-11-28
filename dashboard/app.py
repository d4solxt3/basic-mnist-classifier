"""
app.py: Streamlit dashboard for a multi-model research workspace.

    streamlit run app.py                         # reads WORKSPACE below
    streamlit run app.py -- ~/research           # or pass a path
    RESEARCH_WORKSPACE=~/research streamlit run app.py

All file reading/writing lives in workspace.py; this file is only UI.
"""

from __future__ import annotations

import html
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
import zlib
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

import altair as alt
import pandas as pd
import streamlit as st

import setup_agents
from workspace import WIKILINK, Idea, Workspace, parse_time

# ══════════════════════════════════════════════════════════════════════════
# SETTINGS: edit freely
# ══════════════════════════════════════════════════════════════════════════
# Workspace to read: a full path (e.g. "~/alkade13" or "C:/Users/me/alkade13"), or just
# a folder name, which is looked for in WORKSPACE_SEARCH below. Also settable with
# `python launch.py /path` or the RESEARCH_WORKSPACE environment variable.
WORKSPACE = os.environ.get("RESEARCH_WORKSPACE", "alkade13")
WORKSPACE_SEARCH = [
    Path(__file__).resolve().parents[2],    # the folder that holds basic-mnist-classifier
    "~", "~/Desktop", "~/Documents", "~/Documents/GitHub", "~/GitHub", "~/projects", "~/Projects",
    "~/code", "~/src", "~/dev", "~/repos", "~/research",
    "~/OneDrive", "~/OneDrive/Desktop", "~/OneDrive/Documents",
]

# Live refresh
LIVE_BY_DEFAULT = True
REFRESH_SECONDS = 5
REFRESH_CHOICES = [2, 5, 10, 30, 60]

ME = "me"                                   # your name in notebook entries and new ideas

# Ideas
STATUSES = ["proposed", "testing", "supported", "refuted", "parked"]   # board columns, in order
AWAITING_APPROVAL = "proposed"              # ideas in this status land in "Needs me"
APPROVE_TO = "testing"                      # what "Approve" in the inbox sets
PARK_TO = "parked"                          # what "Park" in the inbox sets
LOG_STATUS_CHANGES = True                   # also append a "decision" entry to notebook.md

# Reviews
VERDICTS = ["holds", "needs-work", "broken"]
ALERT_VERDICTS = ["broken"]                 # these reviews land in "Needs me"...
QUIET_STATUSES = ["refuted", "parked"]      # ...unless their idea already has this status

# Jobs & GPU
STALL_MINUTES = 10                          # running job with a log quiet this long = stalled
FAILED_JOB_HOURS = 48                       # failed jobs stay in "Needs me" for this long
LOG_TAIL_LINES = 40
GPU_MEMORY_GB = 8                           # your card (used if nvidia-smi doesn't report it)
GPU_WARN_FRACTION = 0.90                    # warn above this share of GPU memory
NVIDIA_SMI = "nvidia-smi"

# Notebook
NOTEBOOK_KINDS = ["note", "plan", "observation", "result", "question", "decision"]
NOTEBOOK_PAGE_SIZE = 30

# Results & curves
PREFERRED_METRIC = "val_acc"                # default metric in charts (falls back to the first)
ACTIVE_RUN_MINUTES = 10                     # runs with no job file: curve written this recently = active
CURVE_MAX_POINTS = 1500                     # per run; longer curves are thinned for drawing
ACTIVITY_ITEMS = 40

# Colours (hex). The first three agent colours stay distinguishable for
# colour-blind viewers; "me" is neutral grey. Unlisted agents get a fallback.
AGENT_COLOURS = {"claude": "#257de0", "gpt": "#f47230", "gemini": "#00b894", "me": "#666666"}
FALLBACK_COLOURS = ["#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STATUS_COLOURS = {"proposed": "#6a4ce2", "testing": "#f2a600", "supported": "#0aac23",
                  "refuted": "#dc3c3d", "parked": "#8c8c8c"}
VERDICT_COLOURS = {"holds": "#0aac23", "needs-work": "#fbb315", "broken": "#dc3c3d"}
JOB_COLOURS = {"running": "#0aac23", "stalled": "#f18a59", "failed": "#dc3c3d",
               "done": "#8c8c8c", "queued": "#6a4ce2"}
JOB_ICONS = {"running": "🟢", "stalled": "🟠", "failed": "🔴", "done": "✅", "queued": "⏳"}
OTHER_COLOUR = "#8c8c8c"
# ══════════════════════════════════════════════════════════════════════════

PAGES: dict[str, Any] = {}  # filled in main(); used for in-app navigation
DEMO_PATH = Path(__file__).parent / "demo_workspace"
KIND_ICONS = {"idea": "💡", "review": "📝", "notebook": "📓", "proof": "∀", "run": "📈",
              "job": "⚙️", "rules": "📜", "file": "📄", "git": "🔀"}


# ══════════════════════════════════════════════════════════════════════════
# Small helpers
# ══════════════════════════════════════════════════════════════════════════
def wide(fn: Callable) -> dict:
    """Full-width kwarg for both old (use_container_width) and new (width=) Streamlit."""
    p = inspect.signature(fn).parameters.get("width")
    if p is not None and "Width" in str(p.annotation):
        return {"width": "stretch"}
    return {"use_container_width": True}


# Streamlit < 1.42 has no "tertiary" (borderless) buttons.
TERTIARY = "tertiary" if "tertiary" in str(inspect.signature(st.button).parameters["type"].annotation) else "secondary"


def current_ws() -> Workspace:
    return Workspace(st.session_state.ws_path)


def ink(hex_colour: str) -> str:
    """Readable text colour on top of a background colour."""
    h = hex_colour.lstrip("#")
    try:
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    except ValueError:
        return "#ffffff"
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#0b0b0b" if lum > 0.55 else "#ffffff"


def agent_colour(name: str) -> str:
    if name in AGENT_COLOURS:
        return AGENT_COLOURS[name]
    return FALLBACK_COLOURS[zlib.crc32(name.encode()) % len(FALLBACK_COLOURS)]


def badge(text: str, colour: str) -> str:
    return (f'<span style="background:{colour};color:{ink(colour)};padding:1px 8px;'
            f'border-radius:10px;font-size:0.8em;white-space:nowrap">{html.escape(text)}</span>')


def dot(text: str, colour: str) -> str:
    return f'<span style="color:{colour}">●</span>&nbsp;{html.escape(text)}'


def status_badge(s: str) -> str:
    return badge(s or "no status", STATUS_COLOURS.get(s, OTHER_COLOUR))


def verdict_badge(v: str) -> str:
    return badge(v or "no verdict", VERDICT_COLOURS.get(v, OTHER_COLOUR))


def job_badge(h: str) -> str:
    return badge(h, JOB_COLOURS.get(h, OTHER_COLOUR))


def muted(text: str) -> str:
    return f'<span style="opacity:0.65">{html.escape(text)}</span>'


def html_md(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def stats(items: list[tuple[str, Any, str]]) -> None:
    """A row of headline numbers that wraps on narrow (phone) screens.
    items: (label, value, note); note is shown small under the value, in red."""
    cells = []
    for label, value, note in items:
        extra = (f'<div style="font-size:0.8em;color:{JOB_COLOURS["failed"]}">{html.escape(note)}</div>'
                 if note else "")
        cells.append(f'<div style="min-width:88px"><div style="font-size:0.85em;opacity:0.7">{html.escape(label)}</div>'
                     f'<div style="font-size:1.9em;font-weight:600;line-height:1.2">{html.escape(str(value))}</div>{extra}</div>')
    html_md(f'<div style="display:flex;flex-wrap:wrap;gap:10px 36px;margin:0 0 14px">{"".join(cells)}</div>')


def ago(t: datetime | float | None) -> str:
    if t is None or (isinstance(t, float) and pd.isna(t)):
        return "never"
    if isinstance(t, (int, float)):
        t = datetime.fromtimestamp(t)
    if isinstance(t, pd.Timestamp):
        t = t.to_pydatetime()
    s = (datetime.now() - t).total_seconds()
    if s < 0:
        return "in the future"
    return "just now" if s < 10 else f"{duration(s)} ago"


def duration(s: float) -> str:
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m"
    if s < 86400:
        return f"{s // 3600}h {s % 3600 // 60}m"
    return f"{s // 86400}d {s % 86400 // 3600}h"


def fmt_time(t: datetime | None) -> str:
    if t is None or pd.isna(t):
        return "?"
    return t.strftime("%b %d %H:%M")


def link_for(w: Workspace, kind: str, ref: str) -> str | None:
    """Relative link that opens an item inside the dashboard: `./?open=idea:adam-eps`.
    It goes through the main URL because Streamlit 1.40 shows a bogus "Page not found"
    dialog when a page URL such as `ideas?idea=x` is loaded directly, and it has a single
    parameter because 1.40's graph renderer breaks on `&` in node links."""
    if kind in ("idea", "review", "run", "job", "proof"):
        return "./?open=" + quote(f"{kind}:{ref}", safe=":")
    if kind in ("notebook", "rules"):
        return f"./?open={kind}"
    return None


def open_target(w: Workspace, target: str) -> tuple[str, dict] | None:
    """Where a link made by link_for() goes: (page, query params)."""
    kind, _, ref = target.partition(":")
    if kind == "idea":
        return "ideas", {"idea": ref}
    if kind == "review":
        r = next((r for r in w.reviews if r.id == ref), None)
        tgt = w.review_target(r) if r else None
        return ("ideas", {"idea": tgt, "review": ref}) if tgt else ("ideas", {})
    if kind in ("run", "job", "proof"):
        page, key = {"run": ("results", "run"), "job": ("jobs", "job"), "proof": ("proofs", "file")}[kind]
        return page, {key: ref}
    if kind in ("notebook", "rules"):
        return kind, {}
    return None


def a_tag(url: str, label: str) -> str:
    """Same-tab link (Streamlit opens plain markdown links in a new tab)."""
    return f'<a href="{html.escape(url)}" target="_self">{html.escape(label)}</a>'


_CODE = re.compile(r"(?ms)^[ \t]*(```|~~~).*?^[ \t]*\1[^\n]*$|(`+)(?:(?!\2).)+?\2")
_TAG_START = re.compile(r"<(?!(?:https?|mailto):)(?=[A-Za-z/!?])")


def render_links(text: str, w: Workspace) -> str:
    """Markdown from workspace files, made safe for unsafe_allow_html=True:
    raw HTML outside code is escaped, and [[wikilinks]] become same-tab links."""

    def link(m: re.Match) -> str:
        target, label = m.group(1).strip(), (m.group(3) or m.group(1)).strip()
        hit = w.resolve(target)
        url = link_for(w, *hit) if hit else None
        if url:
            return a_tag(url, label)
        return f'<span style="opacity:0.6" title="no such page">{html.escape(label)}?</span>'

    def prose(chunk: str) -> str:
        chunk = re.sub(r"<!--.*?-->", "", chunk, flags=re.S)  # comments are invisible in markdown anyway
        return WIKILINK.sub(link, _TAG_START.sub("&lt;", chunk))

    text, out, pos = text or "", [], 0
    for m in _CODE.finditer(text):
        out += [prose(text[pos:m.start()]), m.group(0)]
        pos = m.end()
    out.append(prose(text[pos:]))
    return "".join(out)


def show_md(text: str, w: Workspace) -> None:
    st.markdown(render_links(text, w), unsafe_allow_html=True)


def plain_links(text: str) -> str:
    """[[target|label]] -> label (for one-line summaries)."""
    return WIKILINK.sub(lambda m: (m.group(3) or m.group(1)).strip(), text or "")


def flash(msg: str, icon: str = "✅") -> None:
    st.session_state.setdefault("_flash", []).append((msg, icon))


def show_flash() -> None:
    for msg, icon in st.session_state.pop("_flash", []):
        st.toast(msg, icon=icon)


def goto(page: str, **params: str) -> None:
    """Switch page and open something there (params become query params)."""
    st.session_state[f"_goto_{page}"] = params
    st.switch_page(PAGES[page])


def apply_goto(page: str) -> None:
    params = st.session_state.pop(f"_goto_{page}", None)
    if params:
        st.query_params.clear()
        for k, v in params.items():
            st.query_params[k] = v


def sync_choice(key: str, options: list, default: Any, wanted: Any = None, multi: bool = False) -> None:
    """Keep a keyed select widget's value valid when its options change, and apply
    a value requested by a link (query param) once."""
    ss = st.session_state
    if wanted and ss.get(f"_wanted_{key}") != wanted:
        ss[key] = wanted
    ss[f"_wanted_{key}"] = wanted
    if multi:
        ss[key] = [v for v in ss.get(key, default) if v in options]
    elif ss.get(key) not in options:
        ss[key] = default if default in options else (options[0] if options else None)


def change_status(w: Workspace, idea: Idea, new: str) -> None:
    w.set_idea_status(idea.id, new)
    if LOG_STATUS_CHANGES:
        w.add_notebook_entry(ME, "decision", f"Moved [[{idea.id}]] from {idea.status or '?'} to **{new}**.")
    flash(f"{idea.title} → {new}")


def live(body: Callable[[Workspace], None]) -> None:
    """Run `body` inside a fragment that re-runs itself while live refresh is on."""
    every = st.session_state.refresh if st.session_state.live else None

    @st.fragment(run_every=every)
    def _live() -> None:
        w = current_ws()
        if not w.exists():
            if is_bare_name(WORKSPACE) and w.root.name == WORKSPACE:
                places = ", ".join(f"`{Path(b).expanduser()}`" for b in WORKSPACE_SEARCH)
                st.error(f"Couldn't find a folder called `{WORKSPACE}`. Looked in: {places}.\n\n"
                         f"Put its full path in `WORKSPACE` at the top of `app.py`, for example "
                         f"`WORKSPACE = \"{Path.home() / WORKSPACE}\"`, or use **Change workspace** in the sidebar.")
            else:
                st.error(f"Workspace not found: `{w.root}`. Set the path in the sidebar, "
                         "or in `WORKSPACE` at the top of `app.py`.")
            if st.button("Open the demo workspace instead", key="open_demo"):
                if not DEMO_PATH.is_dir():
                    import random
                    import seed_demo
                    seed_demo.seed(DEMO_PATH.resolve(), random.Random(7))
                st.session_state.ws_path = str(DEMO_PATH.resolve())
                st.rerun(scope="app")
            return
        body(w)
        if w.warnings:
            with st.expander(f"⚠️ {len(w.warnings)} file(s) could not be read"):
                for msg in w.warnings:
                    st.text(msg)

    _live()


def metric_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith("metrics.")
            and pd.api.types.is_numeric_dtype(df[c])]
    pref = f"metrics.{PREFERRED_METRIC}"
    return sorted(cols, key=lambda c: (c != pref, c))


def agent_scale(names) -> alt.Scale:
    names = sorted({n for n in names if isinstance(n, str)})
    return alt.Scale(domain=names, range=[agent_colour(n) for n in names])


def run_meta(w: Workspace) -> dict[str, dict]:
    """run_id -> {agent, idea}, from results.jsonl and jobs/*.json."""
    meta: dict[str, dict] = {}
    for j in w.jobs:
        rid = j.run_id or j.id
        meta[rid] = {"agent": j.agent, "idea": j.idea}
    for r in w.results:
        rid = str(r.get("run_id", ""))
        meta[rid] = {"agent": str(r.get("agent", "")).lower(), "idea": str(r.get("idea", ""))}
    return meta


def active_runs(w: Workspace) -> list[str]:
    """Runs whose job is running; for runs without a job file, curves written
    in the last ACTIVE_RUN_MINUTES."""
    job_health = {(j.run_id or j.id): j.health(STALL_MINUTES * 60) for j in w.jobs}
    now = datetime.now().timestamp()
    out = []
    for rid in w.curve_run_ids():
        if rid in job_health:
            if job_health[rid] == "running":
                out.append(rid)
            continue
        try:
            if now - w.curve_path(rid).stat().st_mtime < ACTIVE_RUN_MINUTES * 60:
                out.append(rid)
        except OSError:
            pass
    return out


def plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


# ══════════════════════════════════════════════════════════════════════════
# Overview
# ══════════════════════════════════════════════════════════════════════════
def build_inbox(w: Workspace) -> list[dict]:
    items = []
    stall = STALL_MINUTES * 60
    now = datetime.now()
    for j in w.jobs:
        h = j.health(stall)
        if h == "stalled":
            items.append({"rank": 0, "kind": "job", "ref": j.id, "time": j.last_sign_of_life(),
                          "title": f"Job {j.id} looks stalled",
                          "detail": f"{j.agent or '?'} · log quiet for {duration(j.quiet_seconds())} · `{j.cmd[:80]}`"})
        elif h == "failed":
            ended = j.finished or datetime.fromtimestamp(j.mtime)
            if now - ended < timedelta(hours=FAILED_JOB_HOURS):
                items.append({"rank": 0, "kind": "job", "ref": j.id, "time": ended.timestamp(),
                              "title": f"Job {j.id} failed",
                              "detail": f"{j.agent or '?'} · {ago(ended)} · `{j.cmd[:80]}`"})
    for r in w.reviews:
        if r.verdict not in ALERT_VERDICTS:
            continue
        tgt = w.review_target(r)
        idea = w.idea_by_id.get(tgt) if tgt else None
        if idea and idea.status in QUIET_STATUSES:
            continue
        items.append({"rank": 1, "kind": "review", "ref": r.id, "idea": tgt, "time": r.mtime,
                      "title": f"{r.reviewer or '?'} says **{r.verdict}**: {idea.title if idea else r.target}",
                      "detail": next((ln for ln in r.body.splitlines() if ln.strip()), "")[:160]})
    for i in w.ideas:
        if i.status == AWAITING_APPROVAL:
            items.append({"rank": 2, "kind": "idea", "ref": i.id, "time": (i.created or datetime.fromtimestamp(i.mtime)).timestamp(),
                          "title": f"Approve? {i.title}",
                          "detail": f"proposed by {i.proposed_by or '?'} · {ago(i.created or i.mtime)}"
                                    + (f" · {' '.join('#' + t for t in i.tags)}" if i.tags else "")})
    _, aliases = w.rules()
    for alias, state, desc in aliases:
        if state == "differs" and w.path("AGENTS.md").exists():
            items.append({"rank": 1, "kind": "rules", "ref": alias, "time": 0,
                          "title": f"{alias} no longer points at AGENTS.md", "detail": desc})
    items.sort(key=lambda x: (x["rank"], -x["time"]))
    return items


def page_overview() -> None:
    show_flash()
    st.title("Overview")
    live(overview_body)


def overview_body(w: Workspace) -> None:
    ideas, jobs = w.ideas, w.jobs
    counts = Counter(i.status for i in ideas)
    health = Counter(j.health(STALL_MINUTES * 60) for j in jobs)
    inbox = build_inbox(w)
    res = w.results_frame
    day_ago = datetime.now() - timedelta(days=1)
    runs_24h = int((res["time"] >= day_ago).sum()) if not res.empty else 0
    holes = sum(p.total for p in w.proofs)
    usage = w.usage_frame
    today = pd.Timestamp(datetime.now().date())
    spend_today = float(usage.loc[usage["day"] == today, "cost_usd"].sum()) if not usage.empty else None

    stats([
        ("Needs me", len(inbox), ""),
        ("Ideas", len(ideas), ""),
        ("Runs, 24h", runs_24h, ""),
        ("Jobs running", health.get("running", 0), f"{health['stalled']} stalled" if health.get("stalled") else ""),
        ("sorry/admit", holes, ""),
        ("Spend today", f"${spend_today:,.2f}" if spend_today is not None else "–", ""),
    ])
    html_md(" ".join(f"{status_badge(s)}&nbsp;{counts.get(s, 0)}" for s in STATUSES)
            + f" &nbsp; {muted('refreshed ' + datetime.now().strftime('%H:%M:%S'))}")
    st.write("")

    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader(f"Needs me ({len(inbox)})")
        if not inbox:
            st.success("Nothing waiting on you.")
        for n, item in enumerate(inbox):
            inbox_item(w, item, n)
    with right:
        st.subheader("Recent activity")
        activity_list(w)


def inbox_item(w: Workspace, item: dict, n: int) -> None:
    # Only one level of st.columns here: Streamlit 1.40 refuses deeper nesting.
    with st.container(border=True):
        detail = plain_links(item["detail"]).replace("[", "(").replace("]", ")")
        st.markdown(f"{KIND_ICONS.get(item['kind'], '•')} {item['title']}"
                    + (f"  \n:gray[{detail}]" if detail else ""))
        key = f"inbox-{n}-{item['kind']}-{item['ref']}"
        if item["kind"] == "idea":
            b1, b2, b3, _ = st.columns([1, 1, 1, 1.5])
            idea = w.idea_by_id[item["ref"]]
            if b1.button("Approve", key=key + "-ok", type="primary", help=f"set status to {APPROVE_TO}",
                         **wide(st.button)):
                change_status(w, idea, APPROVE_TO)
                st.rerun()
            if b2.button("Park", key=key + "-park", help=f"set status to {PARK_TO}", **wide(st.button)):
                change_status(w, idea, PARK_TO)
                st.rerun()
            if b3.button("Open", key=key + "-open", **wide(st.button)):
                goto("ideas", idea=idea.id)
        elif item["kind"] == "review":
            if st.button("Open idea", key=key) and item.get("idea"):
                goto("ideas", idea=item["idea"], review=item["ref"])
        elif item["kind"] == "job":
            if st.button("Open log", key=key):
                goto("jobs", job=item["ref"])
        elif item["kind"] == "rules":
            if st.button("Rules", key=key):
                goto("rules")


def activity_list(w: Workspace) -> None:
    events = w.activity(ACTIVITY_ITEMS)
    if not events:
        st.info("No activity yet.")
        return
    lines = []
    for e in events:
        who_ = dot(e["who"], agent_colour(e["who"])) + " · " if e["who"] else ""
        what = render_links(html.escape(e["what"], quote=False), w)
        lines.append(f"{KIND_ICONS.get(e['source'], '•')} {muted(ago(e['time']))} · {who_}{what}")
    with st.container(height=560):
        html_md("  \n".join(lines))


# ══════════════════════════════════════════════════════════════════════════
# Ideas
# ══════════════════════════════════════════════════════════════════════════
def page_ideas() -> None:
    apply_goto("ideas")
    show_flash()
    selected = st.query_params.get("idea")
    if selected:
        live(lambda w: idea_detail(w, selected))
        return
    st.title("Ideas")
    with st.expander("➕ New idea"):
        new_idea_form()
    w0 = current_ws()
    ideas = w0.ideas if w0.exists() else []
    known = STATUSES + (["other"] if any(i.status not in STATUSES for i in ideas) else [])
    f = st.columns([2, 1.2, 1.2])
    q = f[0].text_input("Filter", key="ideas_q", placeholder="words in title, text or tags")
    by = f[1].multiselect("Proposed by", sorted({i.proposed_by for i in ideas if i.proposed_by}), key="ideas_by")
    tags = f[2].multiselect("Tags", sorted({t for i in ideas for t in i.tags}), key="ideas_tags")
    cols = st.pills("Columns", known, selection_mode="multi", default=known, key="ideas_cols")
    live(lambda w: idea_board(w, q, by, tags, cols or known))


def new_idea_form() -> None:
    with st.form("new_idea", clear_on_submit=True):
        title = st.text_input("Title", placeholder="One-sentence claim you could test")
        c1, c2 = st.columns(2)
        tags = c1.text_input("Tags", placeholder="comma, separated")
        status = c2.selectbox("Status", STATUSES, index=STATUSES.index(AWAITING_APPROVAL)
                              if AWAITING_APPROVAL in STATUSES else 0)
        body = st.text_area("Details (markdown, [[wikilinks]] work)", height=160)
        if st.form_submit_button("Create idea", type="primary"):
            if not title.strip():
                st.error("A title is required.")
                return
            path = current_ws().create_idea(title, body, tags.split(","), proposed_by=ME, status=status)
            flash(f"Created {path.name}")
            st.query_params["idea"] = path.stem
            st.rerun()


def idea_board(w: Workspace, q: str, by: list[str], tags: list[str], cols: list[str]) -> None:
    ideas = w.ideas
    if q:
        ql = q.lower()
        ideas = [i for i in ideas if ql in i.title.lower() or ql in i.body.lower()
                 or any(ql in t.lower() for t in i.tags)]
    if by:
        ideas = [i for i in ideas if i.proposed_by in by]
    if tags:
        ideas = [i for i in ideas if set(tags) & set(i.tags)]
    reviews_by_idea: dict[str, list] = {}
    for r in w.reviews:
        tgt = w.review_target(r)
        if tgt:
            reviews_by_idea.setdefault(tgt, []).append(r)
    res = w.results_frame
    runs_by_idea: Counter = Counter()
    if not res.empty:
        for v in res["idea"]:
            hit = w.resolve(v)
            if hit and hit[0] == "idea":
                runs_by_idea[hit[1]] += 1
    columns = st.columns(len(cols)) if cols else []
    for col, status in zip(columns, cols):
        if status == "other":
            items = [i for i in ideas if i.status not in STATUSES]
        else:
            items = [i for i in ideas if i.status == status]
        items.sort(key=lambda i: i.created or datetime.fromtimestamp(i.mtime), reverse=True)
        with col:
            html_md(f"{status_badge(status)} **{len(items)}**")
            for idea in items:
                idea_card(idea, reviews_by_idea.get(idea.id, []), runs_by_idea[idea.id])
    st.caption(f"{len(ideas)} of {len(w.ideas)} ideas · refreshed {datetime.now():%H:%M:%S}")


def idea_card(idea: Idea, reviews: list, n_runs: int) -> None:
    with st.container(border=True):
        st.markdown(f"**{idea.title}**")
        bits = [dot(idea.proposed_by or "?", agent_colour(idea.proposed_by)), html.escape(ago(idea.created or idea.mtime))]
        if n_runs:
            bits.append(f"{n_runs} run{'s' * (n_runs != 1)}")
        if reviews:
            bad = sum(r.verdict in ALERT_VERDICTS for r in reviews)
            bits.append(f"{len(reviews)} review{'s' * (len(reviews) != 1)}"
                        + (f' <span style="color:{VERDICT_COLOURS.get("broken", "#dc3c3d")}">({bad} {ALERT_VERDICTS[0]})</span>' if bad else ""))
        if idea.status not in STATUSES and idea.status:
            bits.append(status_badge(idea.status))
        html_md(f'<div style="font-size:0.85em">{" · ".join(bits)}</div>')
        if idea.tags:
            st.caption(" ".join(f"#{t}" for t in idea.tags))
        if st.button("Open", key=f"open-{idea.id}", type=TERTIARY, icon=":material/open_in_full:"):
            st.query_params["idea"] = idea.id
            st.rerun()


def idea_detail(w: Workspace, idea_id: str) -> None:
    if st.button("All ideas", icon=":material/arrow_back:", key="back"):
        st.query_params.clear()
        st.rerun()
    idea = w.idea_by_id.get(idea_id)
    if idea is None:
        st.warning(f"No idea called `{idea_id}` (it may have been renamed or deleted).")
        return
    st.title(idea.title)
    meta = [status_badge(idea.status), dot(idea.proposed_by or "?", agent_colour(idea.proposed_by))]
    if idea.created:
        meta.append(html.escape(f"created {fmt_time(idea.created)}"))
    meta += [html.escape("#" + t) for t in idea.tags]
    meta.append(muted(f"{w.rel(idea.path)} · edited {ago(idea.mtime)}"))
    html_md(" &nbsp; ".join(meta))

    st.write("")
    st.caption("Move to")
    options = STATUSES + ([idea.status] if idea.status and idea.status not in STATUSES else [])
    bcols = st.columns(len(options))
    for col, s in zip(bcols, options):
        current = s == idea.status
        if col.button(f"✓ {s}" if current else s, key=f"set-{s}", disabled=current,
                      type="primary" if current else "secondary", **wide(st.button)):
            change_status(w, idea, s)
            st.rerun()

    body_col, side = st.columns([3, 2], gap="large")
    with body_col:
        if idea.body.strip():
            show_md(idea.body, w)
        else:
            st.caption("No details written yet.")
    with side:
        runs = w.runs_for(idea.id)
        st.subheader(f"Runs ({len(runs)})")
        if runs.empty:
            st.caption("No runs in results.jsonl for this idea.")
        else:
            mcols = metric_columns(runs)[:3]
            view = runs.sort_values("time", ascending=False)[["run_id", "agent", "time"] + mcols]
            view = view.rename(columns={c: c.split(".", 1)[1] for c in mcols})
            st.dataframe(view, hide_index=True, height=min(38 + 35 * len(view), 280), **wide(st.dataframe),
                         column_config={"time": st.column_config.DatetimeColumn("time", format="MMM D HH:mm")})
            if st.button("Compare these runs", icon=":material/compare_arrows:", key="cmp"):
                goto("results", runs=",".join(view["run_id"].head(6)))

        reviews = w.reviews_for(idea.id)
        st.subheader(f"Reviews ({len(reviews)})")
        if not reviews:
            st.caption("No reviews yet.")
        focus = st.query_params.get("review")
        for r in sorted(reviews, key=lambda r: r.mtime, reverse=True):
            html_md(f"{verdict_badge(r.verdict)} &nbsp; {dot(r.reviewer or '?', agent_colour(r.reviewer))} "
                    f"&nbsp; {muted(ago(r.created or r.mtime))}")
            with st.expander(r.id, expanded=(r.id == focus or r.verdict in ALERT_VERDICTS)):
                show_md(r.body, w)

        back = w.backlinks("idea", idea.id)
        st.subheader(f"Linked from ({len(back)})")
        if not back:
            st.caption("Nothing links here with [[" + idea.id + "]] yet.")
        for b in back:
            url = link_for(w, b["kind"], b["ref"])
            html_md(f"{KIND_ICONS.get(b['kind'], '•')} {a_tag(url, b['title']) if url else html.escape(b['title'])}")

        out = [(t, w.resolve(t)) for t in idea.links]
        if out:
            st.subheader(f"Links to ({len(out)})")
            for t, hit in out:
                url = link_for(w, *hit) if hit else None
                label = w.idea_by_id[hit[1]].title if hit and hit[0] == "idea" else t
                html_md(f"{KIND_ICONS.get(hit[0], '•')} {a_tag(url, label)}" if url
                        else muted(f"{t} (no such page)"))


# ══════════════════════════════════════════════════════════════════════════
# Notebook
# ══════════════════════════════════════════════════════════════════════════
def page_notebook() -> None:
    show_flash()
    st.title("Notebook")
    with st.expander(f"✍️ Add an entry as **{ME}**"):
        with st.form("note", clear_on_submit=True):
            c1, c2 = st.columns(2)
            kind = c1.selectbox("Kind", NOTEBOOK_KINDS)
            custom = c2.text_input("…or another kind", placeholder="optional")
            text = st.text_area("Entry (markdown, [[wikilinks]] work)", height=140)
            if st.form_submit_button("Append to notebook.md", type="primary"):
                if text.strip():
                    current_ws().add_notebook_entry(ME, custom.strip() or kind, text)
                    flash("Added to notebook")
                    st.rerun()
                else:
                    st.error("Write something first.")
    w0 = current_ws()
    entries = w0.notebook if w0.exists() else []
    c1, c2 = st.columns(2)
    models = c1.pills("Model", sorted({e.model for e in entries}), selection_mode="multi", key="nb_models")
    kinds = c2.pills("Kind", sorted({e.kind for e in entries}), selection_mode="multi", key="nb_kinds")
    c3, c4 = st.columns([3, 1], vertical_alignment="bottom")
    q = c3.text_input("Contains", key="nb_q", placeholder="filter text")
    newest_first = c4.toggle("Newest first", value=True, key="nb_order")
    live(lambda w: notebook_feed(w, models, kinds, q, newest_first))


def notebook_feed(w: Workspace, models: list[str], kinds: list[str], q: str, newest_first: bool) -> None:
    entries = w.notebook
    if models:
        entries = [e for e in entries if e.model in models]
    if kinds:
        entries = [e for e in entries if e.kind in kinds]
    if q:
        entries = [e for e in entries if q.lower() in e.body.lower()]
    entries = sorted(entries, key=lambda e: (e.time or datetime.min, e.index), reverse=newest_first)
    limit = st.session_state.setdefault("nb_limit", NOTEBOOK_PAGE_SIZE)
    st.caption(f"{len(entries)} of {len(w.notebook)} entries · refreshed {datetime.now():%H:%M:%S}")
    for e in entries[:limit]:
        with st.container(border=True):
            html_md(f"{badge(e.model or '?', agent_colour(e.model))} &nbsp; **{html.escape(e.kind)}** &nbsp; "
                    f"{muted(e.time_raw + ' · ' + ago(e.time))}")
            show_md(e.body or "_(empty)_", w)
    if len(entries) > limit and st.button(f"Show {NOTEBOOK_PAGE_SIZE} more", key="nb_more"):
        st.session_state.nb_limit = limit + NOTEBOOK_PAGE_SIZE
        st.rerun(scope="fragment")


# ══════════════════════════════════════════════════════════════════════════
# Results
# ══════════════════════════════════════════════════════════════════════════
def page_results() -> None:
    apply_goto("results")
    show_flash()
    st.title("Results")
    w0 = current_ws()
    if not w0.exists():
        live(lambda w: None)
        return
    res = w0.results_frame
    focus = st.query_params.get("run")
    preset = [r for r in (st.query_params.get("runs") or "").split(",") if r]

    if focus:
        live(lambda w: run_card(w, focus))

    f1, f2 = st.columns(2)
    agents = f1.multiselect("Agents", sorted(a for a in res["agent"].unique() if a), key="res_agents")
    ideas = f2.multiselect("Ideas", sorted(i for i in res["idea"].unique() if i), key="res_ideas")

    t_runs, t_chart, t_cmp, t_curves = st.tabs(["Runs", "Metric charts", "Compare configs", "Training curves"])
    with t_runs:
        live(lambda w: results_table(w, agents, ideas))
    with t_chart:
        mcols = metric_columns(res)
        if not mcols:
            st.info("No numeric metrics in results.jsonl yet.")
        else:
            c1, c2 = st.columns(2)
            metric = c1.selectbox("Metric", mcols, format_func=lambda c: c.split(".", 1)[1], key="res_metric")
            xopts = ["time", "run order"] + [c for c in res.columns if c.startswith("config.")
                                             and pd.api.types.is_numeric_dtype(res[c])]
            xaxis = c2.selectbox("X axis", xopts, format_func=lambda c: c.replace("config.", "config: "), key="res_x")
            live(lambda w: results_charts(w, agents, ideas, metric, xaxis))
    with t_cmp:
        ordered = res.sort_values("time", ascending=False)["run_id"].tolist()
        sync_choice("cmp_runs", ordered, ordered[:2], wanted=preset or ([focus] if focus else None), multi=True)
        picked = st.multiselect("Runs to compare", ordered, key="cmp_runs")
        only_diff = st.toggle("Only fields that differ", value=True, key="cmp_diff")
        live(lambda w: config_diff(w, picked, only_diff))
    with t_curves:
        curve_controls(w0, focus, preset)


def run_card(w: Workspace, run_id: str) -> None:
    rows = [r for r in w.results if str(r.get("run_id")) == run_id]
    job = next((j for j in w.jobs if (j.run_id or j.id) == run_id), None)
    with st.container(border=True):
        st.markdown(f"### Run `{run_id}`")
        if rows:
            r = rows[-1]
            html_md(f"{dot(str(r.get('agent', '?')), agent_colour(str(r.get('agent', '')).lower()))} · "
                    f"{html.escape(str(r.get('idea', '')))} · commit `{html.escape(str(r.get('commit', '')))}` · "
                    f"{html.escape(fmt_time(parse_time(r.get('time'))))}")
            c1, c2 = st.columns(2)
            c1.caption("metrics")
            c1.json(r.get("metrics") or {})
            c2.caption("config")
            c2.json(r.get("config") or {}, expanded=False)
        elif job:
            st.caption(f"Not in results.jsonl yet; job {job.id} is {job.health(STALL_MINUTES * 60)}.")
        else:
            st.caption("Not found in results.jsonl.")
        if st.button("Close", key="close_run"):
            st.query_params.clear()
            st.rerun()


def filtered_results(w: Workspace, agents: list[str], ideas: list[str]) -> pd.DataFrame:
    df = w.results_frame
    if agents:
        df = df[df["agent"].isin(agents)]
    if ideas:
        df = df[df["idea"].isin(ideas)]
    return df


def results_table(w: Workspace, agents: list[str], ideas: list[str]) -> None:
    df = filtered_results(w, agents, ideas).sort_values("time", ascending=False)
    if df.empty:
        st.info("No runs match." if not w.results_frame.empty else "results.jsonl is empty or missing.")
        return
    last = df["time"].max()
    st.caption(f"{len(df)} runs · latest {ago(last)} · refreshed {datetime.now():%H:%M:%S}")
    view = df.copy()
    view["commit"] = view["commit"].str[:7]
    cfg = {c: st.column_config.NumberColumn(c.split(".", 1)[1], format="%.4g") for c in metric_columns(view)}
    cfg.update({c: c.replace("config.", "cfg.") for c in view.columns if c.startswith("config.")})
    cfg["time"] = st.column_config.DatetimeColumn("time", format="MMM D HH:mm")
    st.dataframe(view, hide_index=True, column_config=cfg, height=420, **wide(st.dataframe))


def results_charts(w: Workspace, agents: list[str], ideas: list[str], metric: str, xaxis: str) -> None:
    df = filtered_results(w, agents, ideas).sort_values("time")
    if metric not in df.columns or df.empty:
        st.info("No data for this metric.")
        return
    name = metric.split(".", 1)[1]
    d = pd.DataFrame({"run_id": df["run_id"], "agent": df["agent"].replace("", "?"), "idea": df["idea"],
                      "time": df["time"], "value": df[metric]})
    if xaxis == "time":
        d["x"], xenc = df["time"], alt.X("x:T", title="time")
    elif xaxis == "run order":
        d["x"], xenc = range(1, len(df) + 1), alt.X("x:Q", title="run #")
    else:
        d["x"], xenc = df[xaxis], alt.X("x:Q", title=xaxis.replace("config.", ""), scale=alt.Scale(zero=False))
    d = d.dropna(subset=["value", "x"])
    tooltip = [alt.Tooltip("run_id:N", title="run"), "agent:N", "idea:N",
               alt.Tooltip("value:Q", title=name, format=".4f"), alt.Tooltip("time:T", format="%b %d %H:%M")]
    scatter = alt.Chart(d).mark_circle(size=90, opacity=0.9, stroke="white", strokeWidth=1).encode(
        x=xenc, y=alt.Y("value:Q", title=name, scale=alt.Scale(zero=False)),
        color=alt.Color("agent:N", scale=agent_scale(d["agent"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=tooltip,
    ).properties(height=340, title=f"{name} per run").interactive()
    st.altair_chart(scatter, **wide(st.altair_chart))

    strip = alt.Chart(d).mark_tick(thickness=3, size=18).encode(
        x=alt.X("value:Q", title=name, scale=alt.Scale(zero=False)),
        y=alt.Y("idea:N", title=None, sort="-x"),
        color=alt.Color("agent:N", scale=agent_scale(d["agent"]), legend=None),
        tooltip=tooltip,
    ).properties(height=alt.Step(28), title=f"{name} by idea")
    st.altair_chart(strip, **wide(st.altair_chart))


def config_diff(w: Workspace, picked: list[str], only_diff: bool) -> None:
    df = w.results_frame
    if len(picked) < 2:
        st.info("Pick at least two runs.")
        return
    sub = df[df["run_id"].isin(picked)].drop_duplicates("run_id", keep="last").set_index("run_id")
    sub = sub.reindex([p for p in picked if p in sub.index])
    fields = ["agent", "idea", "commit"] + [c for c in df.columns if c.startswith("config.")]
    rows = {}
    for f in fields:
        vals = [sub.at[r, f] if f in sub.columns else None for r in sub.index]
        txt = ["" if v is None or (isinstance(v, float) and pd.isna(v)) else
               json.dumps(v) if isinstance(v, (dict, list)) else
               f"{v:g}" if isinstance(v, float) else str(v) for v in vals]
        differs = len(set(txt)) > 1
        if differs or not only_diff:
            rows[("≠ " if differs else "   ") + f.replace("config.", "")] = txt
    table = pd.DataFrame(rows, index=list(sub.index)).T
    st.markdown("**Config**")
    if table.empty:
        st.success("Identical configs (agent, idea and commit included).")
    else:
        st.dataframe(table, **wide(st.dataframe))
    mcols = metric_columns(df)
    if mcols:
        m = sub[mcols].T
        m.index = [c.split(".", 1)[1] for c in m.index]
        st.markdown("**Metrics**")
        st.dataframe(m.style.format("{:.4g}", na_rep=""), **wide(st.dataframe))


def curve_controls(w0: Workspace, focus: str | None, preset: list[str]) -> None:
    ids = w0.curve_run_ids()
    if not ids:
        st.info("No per-step curves yet (runs/<id>/metrics.jsonl).")
        return
    meta = run_meta(w0)
    label = lambda r: f"{r} · {meta.get(r, {}).get('agent', '?')} · {meta.get(r, {}).get('idea', '')}"  # noqa: E731
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    explicit = [r for r in (preset or ([focus] if focus else [])) if r in ids]
    if explicit and st.session_state.get("_curve_explicit") != explicit:
        st.session_state.curve_follow = False  # opened from a link: show those runs
    st.session_state._curve_explicit = explicit
    st.session_state.setdefault("curve_follow", True)
    follow = c1.toggle("Follow active runs", key="curve_follow",
                       help=f"Show runs whose curve file changed in the last {ACTIVE_RUN_MINUTES} min, "
                            "updating as runs start and finish.")
    sync_choice("curve_runs", ids, active_runs(w0) or ids[-3:], wanted=explicit or None, multi=True)
    picked = c2.multiselect("Runs", list(reversed(ids)), format_func=label, disabled=follow,
                            key="curve_runs", max_selections=12)
    metrics: list[str] = []
    for rid in ids[-5:]:
        sample = w0.curve(rid)
        metrics += [c for c in sample.columns if c != "step" and c not in metrics
                    and pd.api.types.is_numeric_dtype(sample[c])]
    metrics = metrics or ["step"]
    c3, c4, c5, c6 = st.columns([2, 2, 1.4, 1], vertical_alignment="bottom")
    metric = c3.selectbox("Metric", metrics, index=metrics.index(PREFERRED_METRIC) if PREFERRED_METRIC in metrics else 0,
                          key="curve_metric")
    smooth = c4.slider("Smoothing", 0.0, 0.95, 0.0, 0.05, key="curve_smooth")
    colour_by = c5.segmented_control("Colour by", ["agent", "run"], default="run", key="curve_colour") or "run"
    logy = c6.toggle("Log y", key="curve_log")
    live(lambda w: curves(w, active_runs(w) if follow else picked, metric, smooth, colour_by, logy))


def curves(w: Workspace, run_ids: list[str], metric: str, smooth: float, colour_by: str, logy: bool) -> None:
    if not run_ids:
        st.info("No active runs right now. Turn off “Follow active runs” to pick runs.")
        return
    meta = run_meta(w)
    frames = []
    for rid in run_ids:
        df = w.curve(rid)
        if metric not in df.columns or df.empty:
            continue
        d = df[["step", metric]].dropna().sort_values("step")
        if smooth > 0:
            d[metric] = d[metric].ewm(alpha=1 - smooth).mean()
        if len(d) > CURVE_MAX_POINTS:
            k = -(-len(d) // CURVE_MAX_POINTS)
            d = pd.concat([d.iloc[::k], d.iloc[[-1]]]).drop_duplicates("step")
        d = d.assign(run=rid, agent=meta.get(rid, {}).get("agent") or "?")
        frames.append(d)
    if not frames:
        st.info(f"None of the selected runs log `{metric}`.")
        return
    data = pd.concat(frames, ignore_index=True).rename(columns={metric: "value"})
    if colour_by == "agent":
        colour = alt.Color("agent:N", scale=agent_scale(data["agent"]), legend=alt.Legend(orient="bottom", title=None))
    else:
        order = list(dict.fromkeys(data["run"]))
        palette = list(AGENT_COLOURS.values())[:3] + FALLBACK_COLOURS
        colour = alt.Color("run:N", scale=alt.Scale(domain=order, range=[palette[i % len(palette)] for i in range(len(order))]),
                           legend=alt.Legend(orient="bottom", title=None))
    y = alt.Y("value:Q", title=metric, scale=alt.Scale(type="log" if logy else "linear", zero=False))
    base = alt.Chart(data).encode(x=alt.X("step:Q", title="step"), y=y, color=colour)
    nearest = alt.selection_point(nearest=True, on="mouseover", fields=["step"], empty=False)
    lines = base.mark_line(strokeWidth=2).encode(detail="run:N")
    hover = alt.Chart(data).mark_point(opacity=0).encode(x="step:Q").add_params(nearest)
    points = base.mark_point(filled=True, size=60).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("run:N"), alt.Tooltip("agent:N"), alt.Tooltip("step:Q"),
                 alt.Tooltip("value:Q", title=metric, format=".4f")])
    rule = alt.Chart(data).mark_rule(color="#9c9c9c").encode(x="step:Q").transform_filter(nearest)
    chart = alt.layer(lines, hover, points, rule).properties(height=380)
    st.altair_chart(chart, **wide(st.altair_chart))
    latest = data.sort_values("step").groupby("run").tail(1)
    act = set(active_runs(w))
    st.caption(" · ".join(f"{'● ' if r in act else ''}{r}: step {int(s)}, {metric} {v:.4f}"
                          for r, s, v in zip(latest["run"], latest["step"], latest["value"]))
               + f" · refreshed {datetime.now():%H:%M:%S}")


# ══════════════════════════════════════════════════════════════════════════
# Jobs & GPU
# ══════════════════════════════════════════════════════════════════════════
HEALTH_ORDER = {"stalled": 0, "failed": 1, "running": 2, "queued": 3, "done": 4}


def page_jobs() -> None:
    apply_goto("jobs")
    show_flash()
    st.title("Jobs")
    live(jobs_table)
    st.subheader("GPU")
    live(lambda w: gpu_panel(w))
    st.subheader("Log")
    w0 = current_ws()
    jobs = sorted(w0.jobs, key=lambda j: j.started or datetime.fromtimestamp(j.mtime), reverse=True) if w0.exists() else []
    options = ["(latest active)"] + [j.id for j in jobs]
    sync_choice("job_sel", options, options[0], wanted=st.query_params.get("job"))
    c1, c2 = st.columns([3, 1])
    sel = c1.selectbox("Job", options, key="job_sel")
    line_choices = sorted({40, 100, 300, 1000, LOG_TAIL_LINES})
    n = c2.selectbox("Lines", line_choices, index=line_choices.index(LOG_TAIL_LINES), key="log_lines")
    live(lambda w: job_log(w, None if sel == options[0] else sel, n))


def jobs_table(w: Workspace) -> None:
    jobs = w.jobs
    if not jobs:
        st.info("No jobs/*.json files.")
        return
    stall = STALL_MINUTES * 60
    h = Counter(j.health(stall) for j in jobs)
    stats([(name.capitalize(), h.get(name, 0), "") for name in ("running", "stalled", "failed", "queued")])
    rows = []
    for j in jobs:
        hl = j.health(stall)
        end = j.finished.timestamp() if j.finished else (datetime.now().timestamp() if hl in ("running", "stalled") else None)
        rows.append({
            "status": f"{JOB_ICONS.get(hl, '⚪')} {hl}", "id": j.id, "agent": j.agent, "cmd": j.cmd,
            "started": fmt_time(j.started) if j.started else "",
            "runtime": duration(end - j.started.timestamp()) if (j.started and end) else "",
            "log quiet": "" if hl not in ("running", "stalled") else
                         duration(j.quiet_seconds()) if j.log_mtime else "no log yet",
            "run": j.run_id, "idea": j.idea, "_order": (HEALTH_ORDER.get(hl, 5), -(j.started.timestamp() if j.started else j.mtime)),
        })
    df = pd.DataFrame(rows).sort_values("_order").drop(columns="_order")
    st.dataframe(df, hide_index=True, **wide(st.dataframe),
                 column_config={"cmd": st.column_config.TextColumn("cmd", width="large")})
    st.caption(f"refreshed {datetime.now():%H:%M:%S} · stalled = running and log silent for > {STALL_MINUTES} min")


def job_log(w: Workspace, job_id: str | None, n: int) -> None:
    jobs = w.jobs
    if not jobs:
        return
    stall = STALL_MINUTES * 60
    if job_id is None:
        pool = [j for j in jobs if j.health(stall) in ("running", "stalled")] or jobs
        job = max(pool, key=lambda j: j.last_sign_of_life())
    else:
        job = next((j for j in jobs if j.id == job_id), None)
        if job is None:
            st.warning(f"No job `{job_id}`.")
            return
    hl = job.health(stall)
    html_md(f"{job_badge(hl)} &nbsp; **{html.escape(job.id)}** &nbsp; {dot(job.agent or '?', agent_colour(job.agent))}"
            + (f" &nbsp; {muted('started ' + fmt_time(job.started))}" if job.started else ""))
    st.code(job.cmd or "(no cmd)", language="bash")
    if job.log_path is None:
        st.caption("This job has no log path.")
        return
    if job.log_mtime is None:
        st.caption(f"Log `{w.rel(job.log_path)}` does not exist yet.")
        return
    msg = f"`{w.rel(job.log_path)}` · {job.log_size:,} bytes · last write {ago(job.log_mtime)}"
    if hl == "stalled":
        st.warning(f"Log has been quiet for {duration(job.quiet_seconds())}. {msg}", icon="🟠")
    else:
        st.caption(msg)
    st.code(w.log_tail(job, n) or "(empty)", language=None)


@st.cache_data(ttl=2, show_spinner=False)
def nvidia_smi(cmd: str) -> tuple[list[dict], list[dict], str | None]:
    exe = shutil.which(cmd)
    if not exe:
        return [], [], f"`{cmd}` not found: no NVIDIA driver on this machine, or it isn't on PATH."
    fields = ["index", "name", "memory.used", "memory.total", "utilization.gpu", "temperature.gpu",
              "power.draw", "power.limit"]
    try:
        out = subprocess.run([exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        procs = subprocess.run([exe, "--query-compute-apps=pid,process_name,used_memory",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return [], [], f"nvidia-smi failed: {exc}"
    if out.returncode != 0:
        return [], [], f"nvidia-smi failed: {out.stderr.strip() or out.stdout.strip()}"

    def num(s: str) -> float | None:
        try:
            return float(s)
        except ValueError:
            return None  # "[N/A]" etc.

    gpus = []
    for line in out.stdout.strip().splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) >= len(fields):
            gpus.append({"index": p[0], "name": p[1], "mem_used": num(p[2]), "mem_total": num(p[3]),
                         "util": num(p[4]), "temp": num(p[5]), "power": num(p[6]), "power_limit": num(p[7])})
    plist = []
    for line in procs.stdout.strip().splitlines() if procs.returncode == 0 else []:
        p = [x.strip() for x in line.split(",")]
        if len(p) >= 3:
            plist.append({"pid": p[0], "process": p[1], "MiB": num(p[2])})
    return gpus, plist, None


def gpu_panel(w: Workspace) -> None:
    gpus, procs, err = nvidia_smi(NVIDIA_SMI)
    if err:
        st.info(err)
        return
    if not gpus:
        st.info("nvidia-smi reported no GPUs.")
        return
    for g in gpus:
        total = g["mem_total"] or GPU_MEMORY_GB * 1024
        used = g["mem_used"] or 0
        frac = min(used / total, 1.0) if total else 0
        with st.container(border=True):
            st.markdown(f"**GPU {g['index']}** · {g['name']}")
            st.progress(frac, text=f"memory {used / 1024:.1f} / {total / 1024:.1f} GB ({frac:.0%})")
            if g["util"] is not None:
                st.progress(min(g["util"] / 100, 1.0), text=f"utilisation {g['util']:.0f}%")
            bits = []
            if g["temp"] is not None:
                bits.append(f"{g['temp']:.0f} °C")
            if g["power"] is not None:
                bits.append(f"{g['power']:.0f} W" + (f" / {g['power_limit']:.0f} W" if g["power_limit"] else ""))
            if bits:
                st.caption(" · ".join(bits))
            if frac >= GPU_WARN_FRACTION:
                st.warning(f"Over {GPU_WARN_FRACTION:.0%} of GPU memory is in use. New jobs may run out of memory.")
    if procs:
        pid_to_job = {str(j.meta.get("pid")): j.id for j in w.jobs if j.meta.get("pid")}
        df = pd.DataFrame(procs)
        df["job"] = df["pid"].map(pid_to_job).fillna("")
        st.dataframe(df, hide_index=True, **wide(st.dataframe))
    else:
        st.caption("No compute processes on the GPU.")


# ══════════════════════════════════════════════════════════════════════════
# Proofs
# ══════════════════════════════════════════════════════════════════════════
def page_proofs() -> None:
    apply_goto("proofs")
    show_flash()
    st.title("Proofs")
    live(proofs_table)
    w0 = current_ws()
    files = w0.proofs if w0.exists() else []
    if not files:
        return
    ids = [p.id for p in sorted(files, key=lambda p: (-p.total, p.id))]
    sync_choice("proof_sel", ids, ids[0], wanted=st.query_params.get("file"))
    sel = st.selectbox("File", ids, key="proof_sel")
    live(lambda w: proof_view(w, sel))


def proofs_table(w: Workspace) -> None:
    files = w.proofs
    if not files:
        st.info("No .lean or .tex files in proofs/.")
        return
    totals = Counter()
    for p in files:
        totals.update(p.counts)
    stats([("Files", len(files), ""), ("sorry", totals.get("sorry", 0), ""),
           ("admit", totals.get("admit", 0), ""), ("Complete files", sum(p.total == 0 for p in files), "")])
    rows = [{"file": p.id, "kind": p.kind, **p.counts, "lines": p.lines, "edited": ago(p.mtime),
             "status": "✅ complete" if p.total == 0 else f"🟠 {p.total} open"}
            for p in sorted(files, key=lambda p: (-p.total, p.id))]
    st.dataframe(pd.DataFrame(rows), hide_index=True, **wide(st.dataframe))
    st.caption("Counts ignore comments. " + f"refreshed {datetime.now():%H:%M:%S}")


def proof_view(w: Workspace, file_id: str) -> None:
    pf = next((p for p in w.proofs if p.id == file_id), None)
    if pf is None:
        st.warning(f"{file_id} no longer exists.")
        return
    if pf.holes:
        st.markdown("**Open steps:** " + " · ".join(f"line {ln}: `{word}`" for ln, word, _ in pf.holes))
    else:
        st.success("No sorry or admit in this file.")
    st.caption(f"{w.rel(pf.path)} · {pf.lines} lines · edited {ago(pf.mtime)}")
    lang = {"lean": "haskell", "tex": "latex"}.get(pf.kind)  # haskell highlighting suits Lean reasonably well
    st.code(pf.path.read_text(encoding="utf-8", errors="replace"), language=lang, line_numbers=True)


# ══════════════════════════════════════════════════════════════════════════
# Graph
# ══════════════════════════════════════════════════════════════════════════
def page_graph() -> None:
    show_flash()
    st.title("Graph")
    c1, c2, c3, c4 = st.columns(4)
    show_reviews = c1.toggle("Reviews", value=True, key="g_reviews")
    show_runs = c2.toggle("Runs", value=True, key="g_runs")
    max_runs = c3.number_input("Runs per idea", 1, 50, 4, key="g_maxruns", disabled=not show_runs)
    direction = c4.segmented_control("Layout", ["LR", "TB"], default="LR", key="g_dir") or "LR"
    statuses = st.pills("Statuses", STATUSES, selection_mode="multi", default=STATUSES, key="g_status") or STATUSES
    live(lambda w: graph(w, show_reviews, show_runs, int(max_runs), direction, statuses))


def _q(s: str) -> str:
    return '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_dot(w: Workspace, show_reviews: bool, show_runs: bool, max_runs: int, direction: str,
              statuses: list[str]) -> tuple[str, int]:
    ideas = [i for i in w.ideas if i.status in statuses or i.status not in STATUSES]
    keep = {i.id for i in ideas}
    out = [f"digraph G {{ graph [rankdir={direction}, bgcolor=transparent, nodesep=0.25, ranksep=0.5, "
           'fontname="Helvetica"]; node [fontname="Helvetica", fontsize=11, style="filled,rounded", '
           'shape=box, penwidth=0]; edge [color="#9c9c9c", arrowsize=0.6];']
    for i in ideas:
        col = STATUS_COLOURS.get(i.status, OTHER_COLOUR)
        label = "\n".join(textwrap.wrap(i.title, 28)[:4])
        out.append(f'{_q("idea:" + i.id)} [label={_q(label)}, fillcolor={_q(col)}, fontcolor={_q(ink(col))}, '
                   f'URL={_q(link_for(w, "idea", i.id))}, target="_top", tooltip={_q(i.status + " · " + i.title)}];')
    for i in ideas:
        for t in i.links:
            hit = w.resolve(t)
            if hit and hit[0] == "idea" and hit[1] in keep and hit[1] != i.id:
                out.append(f'{_q("idea:" + i.id)} -> {_q("idea:" + hit[1])} [style=dashed];')
            elif hit and hit[0] == "proof":
                out.append(f'{_q("proof:" + hit[1])} [label={_q("∀ " + hit[1])}, shape=component, '
                           f'fillcolor="#e7e7e7", fontcolor="#191919", URL={_q(link_for(w, *hit))}, target="_top"];')
                out.append(f'{_q("idea:" + i.id)} -> {_q("proof:" + hit[1])} [style=dotted];')
    if show_reviews:
        for r in w.reviews:
            tgt = w.review_target(r)
            if tgt not in keep:
                continue
            col = VERDICT_COLOURS.get(r.verdict, OTHER_COLOUR)
            out.append(f'{_q("review:" + r.id)} [label={_q(f"{r.reviewer}: {r.verdict}")}, shape=note, '
                       f'style=filled, fillcolor={_q(col)}, fontcolor={_q(ink(col))}, fontsize=9, '
                       f'URL={_q(link_for(w, "review", r.id))}, target="_top"];')
            out.append(f'{_q("review:" + r.id)} -> {_q("idea:" + tgt)} [color={_q(col)}];')
    n_runs = 0
    if show_runs and not w.results_frame.empty:
        df = w.results_frame.sort_values("time", ascending=False)
        mcol = (metric_columns(df) or [None])[0]
        per: Counter = Counter()
        for _, row in df.iterrows():
            hit = w.resolve(row["idea"])
            if not hit or hit[0] != "idea" or hit[1] not in keep or per[hit[1]] >= max_runs:
                continue
            per[hit[1]] += 1
            n_runs += 1
            col = agent_colour(row["agent"])
            val = f"\n{mcol.split('.', 1)[1]} {row[mcol]:.4g}" if mcol and pd.notna(row[mcol]) else ""
            out.append(f'{_q("run:" + row["run_id"])} [label={_q(row["run_id"] + val)}, shape=ellipse, '
                       f'style=filled, fillcolor={_q(col)}, fontcolor={_q(ink(col))}, fontsize=9, '
                       f'URL={_q(link_for(w, "run", row["run_id"]))}, target="_top", tooltip={_q(row["agent"])}];')
            out.append(f'{_q("run:" + row["run_id"])} -> {_q("idea:" + hit[1])} [color={_q(col)}];')
    out.append("}")
    return "\n".join(out), n_runs


def graph(w: Workspace, show_reviews: bool, show_runs: bool, max_runs: int, direction: str, statuses: list[str]) -> None:
    dot_src, n_runs = build_dot(w, show_reviews, show_runs, max_runs, direction, statuses)
    # Old Streamlit (< 1.46) draws nothing with use_container_width=True here, so only
    # stretch the graph where the newer width= API exists.
    opts = wide(st.graphviz_chart)
    st.graphviz_chart(dot_src, **(opts if "width" in opts else {}))
    legend = [status_badge(s) for s in statuses]
    if show_reviews:
        legend += [f"📝 {verdict_badge(v)}" for v in VERDICTS]
    if show_runs:
        agents = sorted({a for a in w.results_frame["agent"] if a}) if not w.results_frame.empty else []
        legend += [f"⬭ {dot(a, agent_colour(a))}" for a in agents]
    html_md(" &nbsp; ".join(legend))
    st.caption("Boxes are ideas (colour = status), notes are reviews, ovals are runs (colour = agent). "
               "Dashed arrows are [[wikilinks]]. Click a node to open it. "
               f"refreshed {datetime.now():%H:%M:%S}")
    with st.expander("DOT source"):
        st.code(dot_src, language="dot")


# ══════════════════════════════════════════════════════════════════════════
# Search
# ══════════════════════════════════════════════════════════════════════════
SEARCH_KINDS = ["idea", "review", "notebook", "run", "job", "proof", "rules"]


def page_search() -> None:
    show_flash()
    st.title("Search")
    q = st.text_input("Search everything", key="search_q", placeholder="e.g. ECE, OOM, sorry, lottery")
    c1, c2 = st.columns([1, 4], vertical_alignment="center")
    regex = c1.toggle("Regex", key="search_regex")
    kinds = c2.pills("In", SEARCH_KINDS, selection_mode="multi", key="search_kinds")
    if q.strip():
        live(lambda w: search_results(w, q, regex, kinds or SEARCH_KINDS))


def highlight(text: str, spans: list[tuple[int, int]], width: int = 220) -> str:
    start = max(0, spans[0][0] - 60) if spans else 0
    end = min(len(text), start + width)
    out, pos = [], start
    for a, b in spans:
        if a < start or b > end:
            continue
        out.append(html.escape(text[pos:a]))
        out.append(f"<mark>{html.escape(text[a:b])}</mark>")
        pos = b
    out.append(html.escape(text[pos:end]))
    return ("… " if start else "") + "".join(out) + (" …" if end < len(text) else "")


def search_results(w: Workspace, q: str, regex: bool, kinds: list[str]) -> None:
    try:
        hits = [h for h in w.search(q, regex=regex) if h.kind in kinds]
    except ValueError as exc:
        st.error(str(exc))
        return
    if not hits:
        st.info("No matches.")
        return
    groups: dict[tuple[str, str], list] = {}
    for h in hits:
        groups.setdefault((h.kind, h.ref), []).append(h)
    st.caption(f"{plural(len(hits), 'matching line')} in {plural(len(groups), 'item')} · "
               + " · ".join(f"{k} {v}" for k, v in Counter(h.kind for h in hits).most_common()))
    for (kind, ref), hs in groups.items():
        with st.container(border=True):
            title = hs[0].title
            url = link_for(w, kind, ref)
            when = f" · {ago(hs[0].time)}" if hs[0].time else ""
            html_md(f"{KIND_ICONS.get(kind, '•')} <b>{a_tag(url, title) if url else html.escape(title)}</b> "
                    f"{muted(kind + when)}")
            html_md("<br>".join(f'<span style="opacity:0.6">{h.line}:</span> {highlight(h.text, h.spans)}'
                                for h in hs))


# ══════════════════════════════════════════════════════════════════════════
# Spend
# ══════════════════════════════════════════════════════════════════════════
def page_spend() -> None:
    show_flash()
    st.title("Spend")
    c1, c2 = st.columns(2)
    window = c1.segmented_control("Range", ["7 days", "14 days", "30 days", "All"], default="14 days",
                                  key="spend_range") or "14 days"
    measure = c2.segmented_control("Measure", ["Cost (USD)", "Tokens"], default="Cost (USD)",
                                   key="spend_measure") or "Cost (USD)"
    live(lambda w: spend(w, window, measure))


def spend(w: Workspace, window: str, measure: str) -> None:
    df = w.usage_frame
    if df.empty:
        st.info("No usage.jsonl (it's optional). Lines look like "
                '`{"time": "2026-11-28T10:00:00", "model": "claude", "tokens": 12000, "cost_usd": 0.18}`.')
        return
    col = "cost_usd" if measure.startswith("Cost") else "tokens"
    undated = int(df["day"].isna().sum())
    dated = df.dropna(subset=["day"])
    today = pd.Timestamp(datetime.now().date())
    if window != "All":
        days = int(window.split()[0])
        dated = dated[dated["day"] > today - timedelta(days=days)]
    fmt = (lambda v: f"${v:,.2f}") if col == "cost_usd" else (lambda v: f"{v:,.0f}")
    total = dated[col].sum()
    n_days = max(dated["day"].nunique(), 1)
    by_model = dated.groupby("model")[col].sum().sort_values(ascending=False)
    stats([(f"Total, {window.lower()}", fmt(total), ""),
           ("Today", fmt(dated.loc[dated["day"] == today, col].sum()), ""),
           ("Per active day", fmt(total / n_days), ""),
           ("Biggest", f"{by_model.index[0]} {fmt(by_model.iloc[0])}" if len(by_model) else "–", "")])
    daily = dated.groupby(["day", "model"], as_index=False)[col].sum()
    title = "USD" if col == "cost_usd" else "tokens"
    chart = alt.Chart(daily).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, stroke="white", strokeWidth=1).encode(
        x=alt.X("yearmonthdate(day):O", title=None, axis=alt.Axis(format="%b %d", labelAngle=-45)),
        y=alt.Y(f"sum({col}):Q", title=title, stack="zero"),
        color=alt.Color("model:N", scale=agent_scale(daily["model"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("yearmonthdate(day):T", title="day", format="%a %b %d"), "model:N",
                 alt.Tooltip(f"{col}:Q", title=title, format=",.2f" if col == "cost_usd" else ",.0f")],
    ).properties(height=320)
    st.altair_chart(chart, **wide(st.altair_chart))
    pivot = daily.pivot_table(index="day", columns="model", values=col, aggfunc="sum", fill_value=0)
    pivot["total"] = pivot.sum(axis=1)
    pivot = pivot.sort_index(ascending=False)
    pivot.index = pivot.index.strftime("%a %b %d")
    st.dataframe(pivot.style.format("{:,.2f}" if col == "cost_usd" else "{:,.0f}"), **wide(st.dataframe))
    if undated:
        st.caption(f"{undated} usage record(s) have no timestamp and are left out of the daily view.")


# ══════════════════════════════════════════════════════════════════════════
# Rules
# ══════════════════════════════════════════════════════════════════════════
def page_rules() -> None:
    show_flash()
    st.title("Rules")
    live(rules_body)


def rules_body(w: Workspace) -> None:
    text, aliases = w.rules()
    section = setup_agents.section_state(text)
    st.markdown("**What each model reads**")
    for alias, state, desc in aliases:
        if state == "ok":
            st.success(f"`{alias}`: {desc}", icon="🔗")
        elif state == "missing":
            st.info(f"`{alias}`: missing", icon="➖")
        else:
            st.warning(f"`{alias}`: {desc}", icon="⚠️")
    if section == "current":
        st.success("AGENTS.md has the current “Working with the dashboard” section.", icon="✅")
    else:
        st.warning("AGENTS.md is missing the “Working with the dashboard” section." if section == "missing"
                   else "The dashboard section in AGENTS.md is older than agent_rules.md.", icon="⚠️")
    if section != "current" or any(state == "missing" for _, state, _ in aliases):
        if st.button("Update agent instructions", type="primary", key="setup_agents"):
            for line in setup_agents.apply(w.root):
                flash(line, icon="📜")
            st.rerun()
        st.caption("Writes the section from dashboard/agent_rules.md into AGENTS.md (between marker comments) "
                   "and links any missing CLAUDE.md / GEMINI.md / GPT.md to it. Files with their own "
                   "content are left alone.")
    if not text:
        st.info("No AGENTS.md in this workspace.")
        return
    st.caption(f"AGENTS.md · edited {ago(w.path('AGENTS.md').stat().st_mtime)}")
    with st.container(border=True):
        show_md(text, w)


# ══════════════════════════════════════════════════════════════════════════
# App shell
# ══════════════════════════════════════════════════════════════════════════
def is_bare_name(spec: str) -> bool:
    return len(Path(spec).parts) == 1 and not spec.startswith(("~", "."))


def find_workspace(spec: str) -> Path:
    """A full path is used as is; a bare folder name is looked for in WORKSPACE_SEARCH."""
    if not is_bare_name(spec):
        return Path(spec).expanduser()
    for base in WORKSPACE_SEARCH:
        candidate = Path(base).expanduser() / spec
        if candidate.is_dir():
            return candidate
    return Path.home() / spec  # not found: the page says where it looked


def default_workspace() -> str:
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    return str(find_workspace(args[0] if args else WORKSPACE))


def sidebar() -> None:
    with st.sidebar:
        st.toggle("Live refresh", key="live")
        choices = sorted(set(REFRESH_CHOICES) | {REFRESH_SECONDS})
        st.select_slider("Refresh every", choices, key="refresh", format_func=lambda s: f"{s}s",
                         disabled=not st.session_state.live)
        st.caption(f"Workspace: `{st.session_state.ws_path}`")
        with st.expander("Change workspace"):
            new = st.text_input("Path", value=st.session_state.ws_path, key="ws_input")
            if st.button("Open", key="ws_open"):
                st.session_state.ws_path = str(Path(new).expanduser())
                st.rerun()


def main() -> None:
    st.set_page_config(page_title="Research dashboard", page_icon="🧪", layout="wide")
    ss = st.session_state
    ss.setdefault("live", LIVE_BY_DEFAULT)
    ss.setdefault("refresh", REFRESH_SECONDS)
    ss.setdefault("ws_path", default_workspace())
    PAGES.update({
        "overview": st.Page(page_overview, title="Overview", icon=":material/dashboard:", default=True),
        "ideas": st.Page(page_ideas, title="Ideas", icon=":material/lightbulb:", url_path="ideas"),
        "notebook": st.Page(page_notebook, title="Notebook", icon=":material/menu_book:", url_path="notebook"),
        "results": st.Page(page_results, title="Results", icon=":material/monitoring:", url_path="results"),
        "jobs": st.Page(page_jobs, title="Jobs & GPU", icon=":material/memory:", url_path="jobs"),
        "proofs": st.Page(page_proofs, title="Proofs", icon=":material/function:", url_path="proofs"),
        "graph": st.Page(page_graph, title="Graph", icon=":material/hub:", url_path="graph"),
        "search": st.Page(page_search, title="Search", icon=":material/search:", url_path="search"),
        "spend": st.Page(page_spend, title="Spend", icon=":material/payments:", url_path="spend"),
        "rules": st.Page(page_rules, title="Rules", icon=":material/gavel:", url_path="rules"),
    })
    nav = st.navigation(list(PAGES.values()))
    target = st.query_params.get("open")
    route = open_target(current_ws(), target) if target else None
    if route:  # a link made by link_for(): open that page with those params
        goto(route[0], **route[1])
    sidebar()
    nav.run()


main()
