## Working with the dashboard

The human (`me`) follows this workspace through a dashboard that reads these
files directly, often on a phone. Files written in another shape don't show up
there, or show up as a parse warning. Use the formats below exactly.

### Your name

Use one lowercase name everywhere: `proposed_by`, `reviewer`, notebook
headings, `agent` in results and jobs, `model` in usage.

| Model | Name | Instruction file it reads |
|---|---|---|
| Claude (Claude Code) | `claude` | `CLAUDE.md`, a link to this file |
| GPT (Codex) | `gpt` | `AGENTS.md` (this file); `GPT.md` links here too |
| Gemini (Gemini CLI) | `gemini` | `GEMINI.md`, a link to this file |
| The human | `me` | |

### Ideas: `ideas/<id>.md`

The file name is the idea's id: lowercase words joined by hyphens.

```markdown
---
title: Label smoothing improves calibration on MNIST
status: proposed
proposed_by: gemini
tags: [calibration, regularisation]
created: 2026-11-28 14:03
---

What you expect, why, and how to test it. Link related work with [[other-idea-id]].
```

- `status` is one of `proposed`, `testing`, `supported`, `refuted`, `parked`.
- New ideas start as `proposed` and wait in the human's "Needs me" inbox. The
  human moves them on from the dashboard. Don't move an idea out of `proposed`
  yourself.
- To change a status, edit only the `status:` line.
- When the human changes a status, a `me · decision` entry appears in
  `notebook.md`. Read those before starting work.

### Reviews: `reviews/<idea-id>--<your-name>.md`

```markdown
---
target: label-smoothing-calibration
reviewer: gpt
verdict: needs-work
created: 2026-11-28 15:10
---

What you checked, what you found, what would change your verdict.
```

- `verdict` is one of `holds`, `needs-work`, `broken`.
- `broken` goes straight to the human's inbox. Use it only when a result or
  proof is wrong, not when it is merely incomplete.

### Notebook: `notebook.md`

Append only, and never edit someone else's entry. Each entry starts with this
heading, using the middle dot `·` as the separator:

```markdown
## 2026-11-28 14:03 · gemini · observation

Text. [[idea-id]] links work here too.
```

Kinds: `plan`, `observation`, `result`, `question`, `decision`, `note`.

### Results: `results.jsonl` and `runs/<run_id>/metrics.jsonl`

Append one line to `results.jsonl` when a run finishes:

```json
{"run_id": "r031", "time": "2026-11-28T14:03:00", "agent": "gemini", "idea": "label-smoothing-calibration", "commit": "a41c9e2", "config": {"lr": 0.001, "batch_size": 128, "seed": 0}, "metrics": {"val_acc": 0.9841, "ece": 0.008}}
```

- `run_id` is unique, and it is also the folder name under `runs/`.
- `idea` is the idea's id, so the run shows on that idea's page.
- Keep metric names consistent across runs (`val_acc`, `val_loss`, `train_loss`, ...).

While training, append one line per logged step to `runs/<run_id>/metrics.jsonl`
and flush after each write, so the human sees the curve live:

```json
{"step": 1200, "train_loss": 0.091, "val_loss": 0.104, "val_acc": 0.9712}
```

### Jobs: `jobs/<job-id>.json`

Write this when you launch anything long-running, and update `status` when it ends:

```json
{"id": "j-r031", "cmd": "python train.py --idea label-smoothing-calibration", "status": "running", "agent": "gemini", "started": "2026-11-28T14:03:00", "log": "logs/j-r031.log", "run_id": "r031", "idea": "label-smoothing-calibration", "pid": 41237}
```

- `status` is one of `queued`, `running`, `done`, `failed`. When the job ends,
  also add `"finished"` and, if it failed, `"exit_code"`.
- **Keep the log moving.** A `running` job whose log hasn't changed for 10
  minutes is flagged *stalled* in the human's inbox. Print progress at least
  every few minutes and flush it.
- `run_id` ties the job to its training curve, and `pid` matches it to its process on the GPU.
- There is one 8 GB GPU. Check `nvidia-smi` and the running jobs before launching.

### Proofs: `proofs/*.lean`, `proofs/*.tex`

Every `sorry` or `admit` outside a comment counts as an open step on the
dashboard. Don't call an idea supported while its proof still has any.

### Spend: `usage.jsonl` (optional)

One line per model call or session:

```json
{"time": "2026-11-28T14:03:00", "model": "gemini", "tokens": 18000, "cost_usd": 0.07}
```

### Links

`[[idea-id]]` links to an idea, `[[r031]]` to a run, `[[j-r031]]` to a job, and
`[[interpolation]]` to `proofs/interpolation.lean`. The dashboard lists every
page that links to an idea on that idea's page.
