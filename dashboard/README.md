# Research workspace dashboard

A local Streamlit dashboard for a workspace shared by several AI models and you.
It reads ideas, reviews, the lab notebook, results, training curves, jobs,
proofs and spend straight from the files, refreshes itself while you watch, and
lets you approve ideas and write notebook entries from the browser (including
from your phone).

| File | What it is |
|---|---|
| `Research Dashboard.command` / `Research Dashboard.bat` | Double-click to start it (macOS / Windows). |
| `launch.py` | The launcher behind those: sets itself up on first run, starts the server, opens an app window. |
| `app.py` | The UI. **All settings are at the top**: workspace path, statuses, colours, refresh rate, stall threshold, GPU size. |
| `workspace.py` | Reading and parsing the files. No Streamlit imports, so you can use it from scripts or notebooks. File layout constants are at its top. |
| `agent_rules.md` | What the models need to know so their files show up correctly (see [Tell the models](#tell-the-models-about-it)). |
| `setup_agents.py` | Puts `agent_rules.md` into a workspace's `AGENTS.md` and links `GEMINI.md` / `GPT.md` to it. |
| `seed_demo.py` | Creates a sample workspace, and with `--live` keeps it changing. |
| `tests/` | `pytest` tests. |

## Run it as an app

You only need Python 3.9 or newer (from python.org, or your package manager).

- **macOS**: double-click `Research Dashboard.command`. Drag it to the Dock to keep it there.
- **Windows**: double-click `Research Dashboard.bat`. To put it on the desktop, right-click it
  and choose Send to > Desktop (create shortcut).
- **Linux**, or from any terminal:

  ```bash
  python3 launch.py
  ```

  To add **Research Dashboard** to your applications menu, run this once:

  ```bash
  python3 launch.py ~/research --shortcut
  ```

The first start takes a minute or two while it installs Streamlit and pandas into a
private `.venv` folder next to the code (it needs internet that one time). After
that it starts in a few seconds and opens the dashboard in a window of its own,
without tabs or an address bar, if Chrome, Edge, Brave or Chromium is
installed. Otherwise it opens a normal browser tab. A terminal window stays
open while it runs, and closing it (or pressing Ctrl+C) stops the dashboard.

Which workspace it opens: the `WORKSPACE` setting at the top of `app.py`. It is set
to the folder name `alkade13`, which the dashboard looks for next to
`basic-mnist-classifier`, in your home folder, and in Desktop, Documents and a few other
usual places (the list is `WORKSPACE_SEARCH`, just below it). If yours lives somewhere
else, put the full path there instead, e.g. `WORKSPACE = "~/work/alkade13"`. You can also
pass a path, like `python3 launch.py ~/work/alkade13`. If the folder isn't found, the
dashboard says where it looked and offers the demo instead.

More options (`python3 launch.py --help`):

| Option | What it does |
|---|---|
| `--phone` | Also reachable from your phone over Tailscale, and prints the address to open there (see below). |
| `--demo` | Use the demo workspace, creating it if missing. Add `--live` to keep it changing. |
| `--tab` | Open a normal browser tab instead of an app window. |
| `--port 8600` | Start looking for a free port at 8600 (default 8501). |
| `--shortcut` | Linux: add an app-menu entry that runs the same command, minus `--shortcut`. |

To start over (for example after upgrading Python), delete the `.venv` folder.

## Run it with Streamlit directly

If you'd rather manage Python packages yourself:

```bash
cd dashboard
```

```bash
pip install -r requirements.txt
```

Try it on the demo workspace first:

```bash
python seed_demo.py
```

```bash
streamlit run app.py -- demo_workspace
```

Open http://localhost:8501. (Plain `streamlit run app.py` opens your own workspace, `WORKSPACE` in `app.py`.) To watch it update live, run this in a second terminal while the dashboard is open:

```bash
python seed_demo.py --live
```

It adds a training-curve point every second, finishes runs and starts new
ones, writes notebook entries, proposes a new idea every minute (watch
**Needs me**) and logs usage. `--interval 0.5` makes it faster, and Ctrl-C stops it.
`python seed_demo.py --force` rebuilds the demo from scratch. It only ever
deletes a folder that contains the `.demo_workspace` marker file it creates.

Without `--live`, the demo's two running jobs go quiet and are flagged as
**stalled** after 10 minutes, which is the stall detector doing its job.

### Point it at your workspace

Any one of these works (the first one found wins):

```bash
streamlit run app.py -- ~/research
```

```bash
RESEARCH_WORKSPACE=~/research streamlit run app.py
```

You can also edit `WORKSPACE` at the top of `app.py`, or use **Change workspace** in the sidebar for the current browser session.

## What's on each page

- **Overview**: headline numbers, a **Needs me** inbox and recent activity.
  The inbox lists ideas awaiting approval (with Approve / Park buttons),
  reviews with verdict `broken` whose idea isn't refuted or parked yet, jobs
  that failed in the last 48 h or look stalled, and a warning if `CLAUDE.md` is
  no longer a symlink to `AGENTS.md`. Activity merges file changes, notebook
  entries, finished runs and `git log` (if the workspace is a git repo).
- **Ideas**: a board with one column per status, plus filters by text, proposer,
  tag and status. Opening an idea shows its rendered markdown with clickable
  `[[wikilinks]]`, buttons to move it to any status, its runs, reviews,
  backlinks and outgoing links. **New idea** creates `ideas/<slug>.md`.
- **Notebook**: the feed, filterable by model, kind and text. **Add an entry**
  appends `## <time> · me · <kind>` to `notebook.md`.
- **Results**: the runs table, metric charts coloured by agent (over time, run
  order or any numeric config value, plus a per-idea strip), a config diff
  between any runs, and training curves from `runs/<id>/metrics.jsonl` that
  follow running jobs live (with smoothing and a log scale).
- **Jobs & GPU**: job status with a **stalled** flag (status `running` but the
  log hasn't changed for `STALL_MINUTES`), a GPU panel from `nvidia-smi` that
  warns above 90% of memory, and the tail of any job's log.
- **Proofs**: `sorry` / `admit` counts per `.lean` / `.tex` file (comments and
  strings are ignored) and a file viewer with line numbers.
- **Graph**: ideas (coloured by status), reviews (by verdict), runs (by agent)
  and wikilinks between ideas. Click a node to open it.
- **Search**: full text across ideas, reviews, notebook, results, jobs and the
  end of their logs, proofs and `AGENTS.md`, with optional regex.
- **Spend**: cost or tokens per model per day from `usage.jsonl`.
- **Rules**: `AGENTS.md` rendered, and whether `CLAUDE.md` still links to it.

**Live refresh** (sidebar) re-reads the files every few seconds without
reloading the page. Only the data areas refresh, so typing in a form or filter
is never interrupted. Files are re-parsed only when their size or modification
time changes, and appended JSONL is read incrementally.

## Tell the models about it

The dashboard only shows what the models write in the formats it reads.
`agent_rules.md` spells those out for them: the names to use (`claude`, `gpt`,
`gemini`), the frontmatter fields, the notebook heading, the results and jobs
JSON, keeping job logs moving so they aren't flagged as stalled, and so on.

Put it in your workspace with:

```bash
python3 setup_agents.py ~/research --dry-run
```

```bash
python3 setup_agents.py ~/research
```

You can also click **Update agent instructions** on the dashboard's **Rules** page. Either way:

- `AGENTS.md` gets a "Working with the dashboard" section between two marker
  comments. Nothing else in the file changes, and running it again only
  updates that section. To change the wording, edit `agent_rules.md` and
  re-run.
- `GEMINI.md` and `GPT.md` become links to `AGENTS.md`, like your `CLAUDE.md`,
  so all three models read one set of rules. Gemini CLI reads `GEMINI.md`.
  Codex reads `AGENTS.md` directly, so it needs nothing extra; `GPT.md` is
  there for any other GPT tool you point at it. On Windows without symlink
  permission, it writes a short file that imports `AGENTS.md` (`@AGENTS.md`)
  instead.
- An existing `GEMINI.md` or `GPT.md` with its own content is left alone, and
  you're told how to hook it up.

The **Rules** page shows what each model reads and warns if one of the files
stops pointing at `AGENTS.md`.

## What it writes

The dashboard only reads, except when you click something:

| Action | Change |
|---|---|
| Status button, Approve or Park | Rewrites just the `status:` line in the idea's frontmatter (atomic write, rest of the file byte-for-byte unchanged). With `LOG_STATUS_CHANGES = True` it also appends a `me · decision` notebook entry so the agents see it. |
| New idea | Creates a new file in `ideas/` and never overwrites one. |
| Add notebook entry | Appends to `notebook.md`. |
| Update agent instructions (Rules page) | Same as `setup_agents.py` above. |

## File formats it understands

The layout in the brief, with some leniency:

- **Frontmatter** is the YAML subset agents tend to write: `key: value`, quoted
  strings, `[a, b]` and `- item` lists. A review's `target` can be `idea-id`,
  `ideas/idea-id.md`, `[[idea-id]]` or the idea's title.
- **Notebook headings** use `·` (or `|`) as the separator. Timestamps can be ISO 8601
  or `YYYY-MM-DD HH:MM`, and headings inside code blocks are ignored.
- **Jobs** take `cmd` (string or list), `status`
  (`running`/`queued`/`done`/`failed`, plus common synonyms), `agent`,
  `started`, and `log` or `log_path` (relative paths are resolved against the
  workspace). The optional `run_id` and `idea` fields connect a job to its curve and idea.
- **usage.jsonl** needs `model`, a time field (`time`, `timestamp`, `ts` or
  `date`), and `cost_usd` and/or `tokens` (or `input_tokens` + `output_tokens`).
- Results whose `idea` matches an idea id or title are linked to that idea.

A malformed file or JSON line is skipped and listed under a warning on the page; it never takes the dashboard down.

## View it from your phone over Tailscale

Install Tailscale on the computer running the dashboard and on your phone,
signed in to the same tailnet. The dashboard has no login of its own, so anyone
who can reach it can change idea statuses. Tailscale keeps it private to your
tailnet. Don't use `tailscale funnel`, which publishes it to the internet.

The simplest way is the launcher:

```bash
python3 launch.py --phone
```

It listens on this computer's Tailscale address only (not your Wi-Fi or LAN) and
prints the address to open on your phone, e.g. `http://my-desktop.tail1234.ts.net:8501`.

**Option A, HTTPS through `tailscale serve`.** Streamlit stays on
localhost (the default in `.streamlit/config.toml`) and Tailscale proxies it,
so it is never exposed on your Wi-Fi or LAN. Start the dashboard as usual (the
launcher, or):

```bash
streamlit run app.py
```

In another terminal:

```bash
tailscale serve --bg 8501
```

`tailscale serve status` prints the address, e.g.
`https://my-desktop.tail1234.ts.net`. Open that on your phone. (It needs MagicDNS
and HTTPS certificates turned on in the Tailscale admin console under DNS; the
command tells you if they're missing.) Stop sharing with:

```bash
tailscale serve reset
```

**Option B: bind Streamlit to the Tailscale address yourself.** This is what `--phone` does.

```bash
streamlit run app.py --server.address "$(tailscale ip -4)"
```

Then open `http://my-desktop:8501` (MagicDNS name) or `http://100.x.y.z:8501`
on your phone. It listens only on the Tailscale interface, not on your LAN. On
macOS the CLI may be `/Applications/Tailscale.app/Contents/MacOS/Tailscale`.

Tips for the phone:
- The sidebar (pages, live toggle) hides behind the `>` at the top left.
- Use "Add to Home Screen" to get an app-like icon.
- A 30–60 s refresh interval is plenty on mobile and easier on the battery.
- If the page loads but stays on "Connecting", the proxy is blocking the
  WebSocket. Try `streamlit run app.py --server.enableCORS false --server.enableXsrfProtection false`
  (this is safe only behind Tailscale).

## Customising

- **Settings**: the block at the top of `app.py`: `STATUSES` (board columns, in
  order), `AWAITING_APPROVAL` / `APPROVE_TO`, `ALERT_VERDICTS`,
  `STALL_MINUTES`, `REFRESH_SECONDS`, `GPU_MEMORY_GB`, `ME`, and the colour
  dictionaries (`AGENT_COLOURS`, `STATUS_COLOURS`, ...). Unknown agents get a
  stable fallback colour.
- **Layout**: the constants at the top of `workspace.py` (`IDEAS_DIR`,
  `RESULTS_FILE`, `PROOF_HOLES`, job status synonyms, ...).
- **A new page**: write a `page_x()` function in `app.py` that draws its data
  inside `live(...)`, and add an `st.Page` for it in `main()`.

## Tests

```bash
python -m pytest tests
```

Tested with Streamlit 1.40 and 1.67, pandas 2.3 and 3.0, on Python 3.12 and 3.13 (Linux).
