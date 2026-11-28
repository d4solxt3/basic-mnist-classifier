"""
seed_demo.py: create a sample research workspace for the dashboard.

    python seed_demo.py                 # create ./demo_workspace next to this file
    python seed_demo.py --force         # wipe and recreate it
    python seed_demo.py --live          # create if missing, then keep appending
                                        # metrics, logs, notebook entries, runs,
                                        # ideas and usage until Ctrl-C
    python seed_demo.py --path /tmp/ws --live --interval 0.5

Standard library only. It deletes a directory only if it contains the
.demo_workspace marker file that this script writes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

MARKER = ".demo_workspace"
DEFAULT_PATH = Path(__file__).resolve().parent / "demo_workspace"
AGENTS = ["claude", "gpt", "gemini"]
STEPS_PER_EPOCH = 600
LOG_EVERY = 50
TS = "%Y-%m-%d %H:%M"

# ──────────────────────────────────────────────────────────────────────────
# Content
# ──────────────────────────────────────────────────────────────────────────
IDEAS = [
    # id, title, status, proposed_by, tags, days_ago, body
    ("label-smoothing-calibration", "Label smoothing improves calibration on MNIST", "supported",
     "claude", ["calibration", "regularisation"], 13,
     "Hypothesis: label smoothing (eps=0.1) lowers expected calibration error (ECE) "
     "without costing accuracy on the 2-layer MLP.\n\n"
     "## Plan\n- Sweep eps in {0, 0.05, 0.1, 0.2}, 3 seeds each\n"
     "- Measure ECE with 15 bins (see [[ece-metric-bug]], fixed after r006)\n\n"
     "## Outcome\nECE drops from 0.021 to 0.008 at eps=0.1 with no accuracy change. "
     "The LR schedule interacts with this; see [[cosine-vs-step-lr]]."),
    ("cosine-vs-step-lr", "Cosine LR schedule beats step decay at 10 epochs", "testing",
     "gpt", ["optimisation", "lr-schedule"], 11,
     "Cosine annealing should beat step decay (x0.1 at epochs 5 and 8) for the same budget.\n\n"
     "Controls: same peak LR, warmup 200 steps, batch 100.\n\n"
     "Needs more seeds: the review asked for 5 (see reviews)."),
    ("width-vs-depth", "Width beats depth at a fixed 100k-parameter budget", "testing",
     "gemini", ["architecture"], 10,
     "At ~100k parameters, compare 1x500 vs 2x250 vs 4x128 hidden layers.\n\n"
     "Prediction: the single wide layer wins by about 0.3% val acc."),
    ("mixup-small-mlp", "Mixup helps small MLPs generalise", "refuted",
     "claude", ["augmentation"], 9,
     "Mixup (alpha=0.2) on the 500-unit MLP.\n\n"
     "Result: consistently **worse**, by 0.4%. Small models underfit with mixup. "
     "Compare with [[label-smoothing-calibration]], which is a gentler regulariser."),
    ("lottery-ticket-90", "A 90%-sparse lottery ticket matches dense accuracy", "proposed",
     "gemini", ["pruning"], 3,
     "Iterative magnitude pruning, 20% per round, rewinding to step 500. "
     "Claim: at 90% sparsity we keep val acc within 0.2% of dense.\n\n"
     "Cost: about 10 rounds x 10 epochs, roughly 25 GPU-minutes on the 8 GB card."),
    ("batchnorm-free", "Removing BatchNorm costs under 0.2% with good init", "proposed",
     "gpt", ["architecture", "init"], 2,
     "With Fixup-style init we can drop BatchNorm from the CNN variant. "
     "That would simplify [[width-vs-depth]] comparisons."),
    ("grokking-mod-arith", "Grokking on modular addition needs weight decay of at least 1", "parked",
     "claude", ["generalisation"], 12,
     "Parked: off-topic for the MNIST track. Revisit after the calibration work."),
    ("adam-eps", "Adam epsilon of 1e-6 stabilises fp16 training", "testing",
     "me", ["optimisation", "fp16"], 6,
     "Loss spikes in fp16 runs look like Adam's denominator underflowing. "
     "Try eps=1e-6 instead of 1e-8."),
    ("data-pruning-el2n", "EL2N data pruning keeps 99% accuracy with half of MNIST", "proposed",
     "claude", ["data"], 1,
     "Score examples by EL2N after 2 epochs, keep the hardest 50%. "
     "Pairs well with [[lottery-ticket-90]]: prune the data and the weights."),
    ("ece-metric-bug", "Our ECE metric under-counts the top confidence bin", "supported",
     "gpt", ["evaluation", "bug"], 12,
     "`np.digitize` puts confidence == 1.0 into an extra bin that we drop. "
     "Fixed in commit a41c9e2. Results before r006 in [[label-smoothing-calibration]] "
     "are re-computed."),
    ("relu-interpolation", "Width-n ReLU nets interpolate any n points", "testing",
     "claude", ["theory"], 5,
     "Formalising the classic result in Lean: [[interpolation]].\n\n"
     "Status: the main theorem compiles, but two lemmas are still `sorry`."),
]

REVIEWS = [
    # id, target, reviewer, verdict, days_ago, body
    ("label-smoothing-calibration--gpt", "label-smoothing-calibration", "gpt", "holds", 8,
     "Re-ran r004 and r005 from their commits and got identical ECE. The effect is robust "
     "across 3 seeds. Minor: report the 95% CI."),
    ("cosine-vs-step-lr--gemini", "cosine-vs-step-lr", "gemini", "needs-work", 6,
     "Only one seed per arm, and the gap (0.08%) is within seed noise. "
     "Please run 5 seeds before moving this to supported."),
    ("width-vs-depth--claude", "width-vs-depth", "claude", "broken", 2,
     "The 4x128 model has **118k** parameters, not 100k: the count ignores the biases. "
     "The comparison is confounded, so redo it with matched counts."),
    ("mixup-small-mlp--gemini", "mixup-small-mlp", "gemini", "holds", 7,
     "Agree with the refutation. Checked alpha in {0.1, 0.4} too: same direction."),
    ("ece-metric-bug--claude", "[[ece-metric-bug]]", "claude", "holds", 11,
     "Confirmed with a unit test. The fix is correct."),
    ("relu-interpolation--gpt", "relu-interpolation", "gpt", "broken", 1,
     "`lemma distinct_breakpoints` is false when two inputs coincide. "
     "Add the hypothesis `Function.Injective x` or dedupe the points first. "
     "See [[interpolation]]."),
    ("adam-eps--claude", "adam-eps", "claude", "needs-work", 3,
     "Plausible, but the spikes also coincide with the LR warmup ending. "
     "Run eps=1e-8 with longer warmup as a control."),
]

NOTEBOOK = [
    # days_ago, hours, model, kind, text
    (13.0, 9, "claude", "plan", "Starting the calibration track. First up: [[label-smoothing-calibration]]."),
    (12.5, 14, "gpt", "observation", "ECE numbers look too good. Checking the binning code."),
    (12.4, 16, "gpt", "result", "Found it: [[ece-metric-bug]]. The top bin was being dropped."),
    (11.0, 10, "me", "decision", "Approved [[cosine-vs-step-lr]] and [[width-vs-depth]] for testing. "
     "Keep runs under 10 minutes each on the 8 GB card."),
    (9.2, 11, "claude", "result", "Mixup is worse on small MLPs. Marking [[mixup-small-mlp]] refuted."),
    (8.0, 15, "gemini", "question", "Should parameter budgets include biases? It matters for [[width-vs-depth]]."),
    (7.1, 9, "me", "note", "Yes, count everything (`sum(p.numel() for p in model.parameters())`)."),
    (6.0, 13, "me", "plan", "Trying a smaller Adam eps for the fp16 loss spikes: [[adam-eps]]."),
    (5.0, 10, "claude", "plan", "Formalising the interpolation theorem in Lean, file [[interpolation]]."),
    (4.0, 17, "gpt", "observation", "Cosine vs step: a 0.08% gap with one seed. Not convincing yet."),
    (3.0, 11, "gemini", "plan", "Proposing [[lottery-ticket-90]]. It should fit in 25 GPU-minutes."),
    (2.2, 9, "claude", "observation", "Job j-r027 has been quiet for a while; it might be the dataloader."),
    (2.0, 16, "gpt", "plan", "Proposing [[batchnorm-free]]. It would make the arch comparisons cleaner."),
    (1.0, 12, "claude", "plan", "Proposing [[data-pruning-el2n]]. Cheap to try."),
    (0.3, 10, "gpt", "result", "r028 hit CUDA OOM at batch 512 on the 8 GB card. Retrying at 256."),
    (0.1, 14, "gemini", "question", "Is anyone using the GPU right now? I want to queue j-r029."),
]

RULES = """# Shared rules for all agents

These rules apply to every model working in this workspace. `CLAUDE.md` is a
symlink to this file, so edit it here.

## Ideas
- One file per idea in `ideas/`, with frontmatter: `title`, `status`, `proposed_by`, `tags`, `created`.
- New ideas start as `status: proposed`. **Only the human (`me`) moves an idea to `testing`.**
- Statuses: proposed → testing → supported | refuted, or parked at any point.
- Link related work with `[[idea-id]]` wikilinks.

## Reviews
- Review someone else's idea in `reviews/<idea>--<you>.md` with `target`, `reviewer`, `verdict`.
- Verdicts: `holds`, `needs-work`, `broken`. Use `broken` only when a result is wrong.

## Experiments
- Every run appends one line to `results.jsonl` and writes per-step curves to `runs/<id>/metrics.jsonl`.
- Long-running work gets a `jobs/<id>.json` with a log file. Update `status` when it ends.
- GPU: one 8 GB card. Check `nvidia-smi` before launching; keep batch ≤ 256 for the CNN.

## Notebook
- Append to `notebook.md` as `## YYYY-MM-DD HH:MM · <model> · <kind>`.
- Kinds: plan, observation, result, question, decision, note.

## Proofs
- Lean files go in `proofs/`. Don't merge a proof with `sorry` into a `supported` idea.
"""

LEAN_INTERP = """import Mathlib

/-!
# Interpolation by width-n ReLU networks

Any `n` points with distinct inputs can be interpolated by a
one-hidden-layer ReLU network of width `n`.
-/

open Real

/-- A one-hidden-layer ReLU network. -/
def relu_net (n : ℕ) (a b c : Fin n → ℝ) (x : ℝ) : ℝ :=
  ∑ i, c i * max 0 (a i * x + b i)

-- TODO(gpt review): needs `Function.Injective x`; the old proof used `sorry` here
lemma distinct_breakpoints {n : ℕ} (x : Fin n → ℝ) (hx : Function.Injective x) :
    ∃ σ : Equiv.Perm (Fin n), StrictMono (x ∘ σ) := by
  sorry

lemma triangular_system {n : ℕ} (x y : Fin n → ℝ) (hx : StrictMono x) :
    ∃ c : Fin n → ℝ, ∀ j, ∑ i, c i * max 0 (x j - x i) = y j := by
  induction n with
  | zero => exact ⟨fun i => i.elim0, fun j => j.elim0⟩
  | succ k ih =>
    admit

theorem relu_interpolates {n : ℕ} (x y : Fin n → ℝ) (hx : Function.Injective x) :
    ∃ a b c, ∀ j, relu_net n a b c (x j) = y j := by
  obtain ⟨σ, hσ⟩ := distinct_breakpoints x hx
  obtain ⟨c, hc⟩ := triangular_system (x ∘ σ) (y ∘ σ) hσ
  sorry
"""

LEAN_SGD = """import Mathlib

/-! Convergence of gradient descent on a smooth, strongly convex quadratic. -/

/-- One step of gradient descent with step size `η`. -/
def gd_step (η a x : ℝ) : ℝ := x - η * (a * x)

theorem gd_contracts (η a x : ℝ) (ha : 0 < a) (hη : 0 < η) (h : η * a < 1) :
    |gd_step η a x| ≤ |1 - η * a| * |x| := by
  unfold gd_step
  rw [show x - η * (a * x) = (1 - η * a) * x by ring, abs_mul]
"""

TEX_BOUND = r"""\documentclass{article}
\usepackage{amsmath,amsthm}
\newcommand{\sorry}{\textbf{[sorry]}}
\newtheorem{theorem}{Theorem}
\begin{document}

\section*{Calibration bound for label smoothing}

\begin{theorem}
For a classifier trained with label smoothing $\varepsilon$ over $K$ classes,
the maximum predicted confidence is at most $1 - \varepsilon (K-1)/K$.
\end{theorem}

\begin{proof}
At the optimum of the smoothed cross-entropy the softmax output equals the
smoothed target, so the top-class probability is $1 - \varepsilon + \varepsilon/K$.
Bounding ECE from this needs a uniform-convergence argument: \sorry
\end{proof}

% Older draft: tried a direct sorry-free argument via Pinsker; abandoned.

\end{document}
"""

POOL_IDEAS = [
    ("warmup-length", "Longer LR warmup removes fp16 loss spikes", "gpt", ["optimisation", "fp16"],
     "Control for [[adam-eps]]: maybe warmup, not eps, is the fix."),
    ("dropout-calibration", "Dropout hurts calibration more than it helps accuracy", "gemini",
     ["calibration"], "Opposite direction from [[label-smoothing-calibration]]?"),
    ("knowledge-distillation", "Distilling the CNN into the MLP gains 0.5%", "claude",
     ["distillation"], "Teacher: the 3-layer CNN. Student: the 500-unit MLP."),
    ("ema-weights", "EMA of weights gives free accuracy at 10 epochs", "gpt", ["optimisation"],
     "Decay 0.999, evaluate the EMA copy. Costs nothing."),
    ("input-noise", "Gaussian input noise beats mixup for small MLPs", "gemini", ["augmentation"],
     "Follow-up to [[mixup-small-mlp]]."),
    ("sparse-init", "Sparse init speeds up lottery-ticket search", "claude", ["pruning", "init"],
     "Builds on [[lottery-ticket-90]]."),
]

LIVE_NOTES = [
    ("observation", "Loss curve for {run} looks smooth so far."),
    ("observation", "GPU memory at about {mem:.1f} GB during {run}."),
    ("question", "Should {idea} get more seeds before review?"),
    ("plan", "Queueing another seed for [[{idea}]] after {run} finishes."),
    ("note", "Checked the data pipeline: no leakage between train and val."),
]


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────
def write(path: Path, text: str, when: datetime | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    if when is not None:
        ts = when.timestamp()
        os.utime(path, (ts, ts))


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")


def frontmatter(**fields) -> str:
    lines = ["---"]
    for k, v in fields.items():
        if isinstance(v, list):
            v = "[" + ", ".join(v) + "]"
        lines.append(f"{k}: {v}")
    lines.append("---")
    return "\n".join(lines) + "\n\n"


def curve_point(step: int, total: int, quality: float, rng: random.Random, lr0: float,
                speed: float = 1.0) -> dict:
    """Synthetic but plausible training curve. quality ~ final val accuracy,
    speed > 1 converges faster."""
    p = step / max(total, 1)
    err_floor = 1 - quality
    tau = total / speed
    train_loss = 0.02 + 2.2 * math.exp(-step / (tau * 0.12)) + rng.gauss(0, 0.012)
    val_loss = 0.06 + 2.0 * math.exp(-step / (tau * 0.15)) + 0.02 * p + rng.gauss(0, 0.01)
    val_acc = 1 - (err_floor + 0.85 * math.exp(-step / (tau * 0.10))) + rng.gauss(0, 0.0015)
    lr = lr0 * 0.5 * (1 + math.cos(math.pi * p))
    return {"step": step, "train_loss": round(max(train_loss, 0.005), 4),
            "val_loss": round(max(val_loss, 0.01), 4),
            "val_acc": round(min(max(val_acc, 0.0), 0.9999), 4), "lr": round(lr, 6)}


def run_config(rng: random.Random, idea: str) -> dict:
    cfg = {"lr": rng.choice([1e-3, 3e-3, 1e-3, 5e-4]), "batch_size": rng.choice([100, 128, 256]),
           "hidden": 500, "depth": 1, "epochs": 10, "optimizer": "adam", "schedule": "cosine",
           "label_smoothing": 0.0, "seed": rng.randint(0, 4)}
    if idea == "label-smoothing-calibration":
        cfg["label_smoothing"] = rng.choice([0.0, 0.05, 0.1, 0.2])
    elif idea == "cosine-vs-step-lr":
        cfg["schedule"] = rng.choice(["cosine", "step"])
    elif idea == "width-vs-depth":
        cfg["hidden"], cfg["depth"] = rng.choice([(500, 1), (250, 2), (128, 4)])
    elif idea == "mixup-small-mlp":
        cfg["mixup_alpha"] = rng.choice([0.0, 0.2, 0.4])
    elif idea == "adam-eps":
        cfg["eps"] = rng.choice([1e-8, 1e-6])
        cfg["precision"] = "fp16"
    return cfg


def run_quality(rng: random.Random, cfg: dict) -> float:
    q = 0.978 + rng.gauss(0, 0.0015)
    q += 0.002 if cfg.get("schedule") == "cosine" else 0
    q -= 0.004 * (cfg.get("mixup_alpha", 0) > 0)
    q += 0.002 * (cfg.get("depth") == 1)
    return min(q, 0.995)


def final_metrics(curve: list[dict], cfg: dict, rng: random.Random, wall: float) -> dict:
    last = curve[-1]
    ece = 0.021 - 0.06 * cfg.get("label_smoothing", 0) + abs(rng.gauss(0, 0.002))
    return {"val_acc": last["val_acc"], "val_loss": last["val_loss"],
            "train_loss": last["train_loss"], "ece": round(max(ece, 0.004), 4),
            "wall_s": round(wall, 1)}


def git(root: Path, *args: str, author: str | None = None, when: datetime | None = None) -> bool:
    env = dict(os.environ)
    if when is not None:
        stamp = when.strftime("%Y-%m-%dT%H:%M:%S")
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = stamp
    name = author or "me"
    cmd = ["git", "-C", str(root), "-c", f"user.name={name}", "-c", f"user.email={name}@demo.local",
           "-c", "commit.gpgsign=false", *args]
    try:
        return subprocess.run(cmd, env=env, capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def job_json(job_id, cmd, status, agent, started, log, run_id, idea, finished=None, **extra) -> dict:
    d = {"id": job_id, "cmd": cmd, "status": status, "agent": agent,
         "started": started.isoformat(timespec="seconds"), "log": log,
         "run_id": run_id, "idea": idea}
    if finished:
        d["finished"] = finished.isoformat(timespec="seconds")
    d.update(extra)
    return d


# ──────────────────────────────────────────────────────────────────────────
# Seeding
# ──────────────────────────────────────────────────────────────────────────
def seed(root: Path, rng: random.Random) -> None:
    now = datetime.now().replace(microsecond=0)
    root.mkdir(parents=True, exist_ok=True)
    write(root / MARKER, "Created by seed_demo.py. Safe to delete.\n")
    commits: list[tuple[datetime, str, str, list[str]]] = []  # when, author, msg, paths

    # rules (+ CLAUDE.md symlink)
    write(root / "AGENTS.md", RULES, now - timedelta(days=14))
    try:
        os.symlink("AGENTS.md", root / "CLAUDE.md")
    except (OSError, NotImplementedError):
        shutil.copy(root / "AGENTS.md", root / "CLAUDE.md")  # Windows without symlink rights
    commits.append((now - timedelta(days=14), "me", "Add shared agent rules", ["AGENTS.md", "CLAUDE.md"]))

    # ideas
    for iid, title, status, by, tags, days, body in IDEAS:
        created = now - timedelta(days=days, hours=rng.randint(0, 8))
        text = frontmatter(title=title, status=status, proposed_by=by, tags=tags,
                           created=created.strftime(TS)) + body + "\n"
        write(root / "ideas" / f"{iid}.md", text, created + timedelta(hours=rng.randint(1, 20)))
        commits.append((created, by, f"Propose idea: {title}", [f"ideas/{iid}.md"]))

    # reviews
    for rid, target, reviewer, verdict, days, body in REVIEWS:
        created = now - timedelta(days=days, hours=rng.randint(0, 6))
        text = frontmatter(target=target, reviewer=reviewer, verdict=verdict,
                           created=created.strftime(TS)) + body + "\n"
        write(root / "reviews" / f"{rid}.md", text, created)
        commits.append((created, reviewer, f"Review {target.strip('[]')}: {verdict}", [f"reviews/{rid}.md"]))

    # notebook
    parts = ["# Lab notebook\n\nShared by all agents. Newest entries at the bottom.\n"]
    for days, hour, model, kind, text in NOTEBOOK:
        t = (now - timedelta(days=days)).replace(hour=hour, minute=rng.randint(0, 59))
        if t > now:
            t = now - timedelta(minutes=rng.randint(5, 50))
        parts.append(f"\n## {t.strftime(TS)} · {model} · {kind}\n\n{text}\n")
    write(root / "notebook.md", "".join(parts))

    # completed runs r001..r024
    plan = (["label-smoothing-calibration"] * 6 + ["cosine-vs-step-lr"] * 5 + ["width-vs-depth"] * 5
            + ["mixup-small-mlp"] * 4 + ["adam-eps"] * 3 + ["ece-metric-bug"])
    owner = {i[0]: i[3] for i in IDEAS}
    t = now - timedelta(days=12.5)
    for n, idea in enumerate(plan, start=1):
        run_id = f"r{n:03d}"
        t += timedelta(hours=rng.uniform(6, 14))
        agent = owner[idea] if owner[idea] in AGENTS and rng.random() < 0.7 else rng.choice(AGENTS)
        cfg = run_config(rng, idea)
        total = cfg["epochs"] * STEPS_PER_EPOCH
        q, speed = run_quality(rng, cfg), rng.uniform(0.6, 1.6)
        curve = [curve_point(s, total, q, rng, cfg["lr"], speed) for s in range(0, total + 1, LOG_EVERY)]
        mdir = root / "runs" / run_id
        write(mdir / "metrics.jsonl", "".join(json.dumps(c) + "\n" for c in curve), t)
        wall = rng.uniform(240, 560)
        append_jsonl(root / "results.jsonl", {
            "run_id": run_id, "time": t.isoformat(timespec="seconds"), "agent": agent, "idea": idea,
            "commit": "%07x" % rng.getrandbits(28), "config": cfg,
            "metrics": final_metrics(curve, cfg, rng, wall)})
    write_jobs(root, rng, now)

    # proofs
    write(root / "proofs" / "interpolation.lean", LEAN_INTERP, now - timedelta(days=1, hours=3))
    write(root / "proofs" / "sgd_convergence.lean", LEAN_SGD, now - timedelta(days=4))
    write(root / "proofs" / "calibration_bound.tex", TEX_BOUND, now - timedelta(days=6))
    commits.append((now - timedelta(days=5), "claude", "Start Lean formalisation of ReLU interpolation",
                    ["proofs/interpolation.lean", "proofs/sgd_convergence.lean"]))
    commits.append((now - timedelta(days=6), "gpt", "Draft calibration bound", ["proofs/calibration_bound.tex"]))

    # usage: 14 days x 3 models, a few calls a day
    day0 = now.replace(hour=0, minute=0, second=0) - timedelta(days=13)
    price = {"claude": 9e-6, "gpt": 7e-6, "gemini": 4e-6}
    for d in range(14):
        for model in AGENTS:
            for _ in range(rng.randint(2, 6)):
                ts = day0 + timedelta(days=d, hours=rng.uniform(8, 23))
                if ts > now:
                    continue
                tok = rng.randint(8_000, 120_000)
                append_jsonl(root / "usage.jsonl", {"time": ts.isoformat(timespec="seconds"), "model": model,
                                                    "tokens": tok, "cost_usd": round(tok * price[model], 4)})

    # git history (optional: skipped quietly if git is missing)
    if shutil.which("git") and git(root, "init", "-q"):
        write(root / ".gitignore", "logs/\n.demo_workspace\n")
        for when, author, msg, paths in sorted(commits):
            git(root, "add", "--", *paths)
            git(root, "commit", "-q", "-m", msg, author=author, when=when)
        git(root, "add", "-A")
        git(root, "commit", "-q", "-m", "Sync notebook, results and runs", author="claude",
            when=now - timedelta(hours=2))


def write_jobs(root: Path, rng: random.Random, now: datetime) -> None:
    jobs = root / "jobs"
    logs = root / "logs"
    # two finished
    for run_id, agent, idea in (("r023", "claude", "adam-eps"), ("r024", "gpt", "ece-metric-bug")):
        st = now - timedelta(hours=rng.uniform(5, 9))
        write(logs / f"j-{run_id}.log", f"[{st:%H:%M:%S}] starting {run_id}\n...\ndone. val_acc=0.98\n",
              st + timedelta(minutes=8))
        write(jobs / f"j-{run_id}.json", json.dumps(job_json(
            f"j-{run_id}", f"python train.py --idea {idea} --run {run_id}", "done", agent, st,
            f"logs/j-{run_id}.log", run_id, idea, finished=st + timedelta(minutes=8)), indent=2),
            st + timedelta(minutes=8))

    # two running, part-way through (these advance in --live mode)
    for run_id, agent, idea, frac in (("r025", "gpt", "cosine-vs-step-lr", 0.45),
                                      ("r026", "claude", "width-vs-depth", 0.2)):
        start_running_job(root, rng, run_id, agent, idea, now, frac=frac)

    # one stalled: status running, but the log stopped 47 minutes ago
    run_id, st = "r027", now - timedelta(hours=1, minutes=10)
    cfg = run_config(rng, "width-vs-depth")
    total = cfg["epochs"] * STEPS_PER_EPOCH
    curve = [curve_point(s, total, 0.98, rng, cfg["lr"], 0.8) for s in range(0, int(total * 0.3), LOG_EVERY)]
    quiet = now - timedelta(minutes=47)
    write(root / "runs" / run_id / "metrics.jsonl", "".join(json.dumps(c) + "\n" for c in curve), quiet)
    log = "".join(f"[{(st + timedelta(seconds=i * 20)):%H:%M:%S}] step {c['step']} loss {c['train_loss']:.4f} "
                  f"acc {c['val_acc']:.4f}\n" for i, c in enumerate(curve))
    log += f"[{quiet:%H:%M:%S}] DataLoader worker 3: waiting for batch...\n"
    write(logs / "j-r027.log", log, quiet)
    write(jobs / "j-r027.json", json.dumps(job_json(
        "j-r027", "python train.py --idea width-vs-depth --hidden 128 --depth 4", "running", "gemini", st,
        "logs/j-r027.log", run_id, "width-vs-depth", config=cfg), indent=2), st)

    # one failed (OOM on the 8 GB card)
    st = now - timedelta(hours=3)
    write(logs / "j-r028.log",
          f"[{st:%H:%M:%S}] starting r028 batch_size=512\n"
          f"[{st:%H:%M:%S}] epoch 1 step 50 loss 1.9021\n"
          "Traceback (most recent call last):\n  File \"train.py\", line 88, in <module>\n"
          "    outputs = model(images)\n"
          "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total "
          "capacity of 7.75 GiB of which 1.12 GiB is free.\n", st + timedelta(minutes=2))
    write(jobs / "j-r028.json", json.dumps(job_json(
        "j-r028", "python train.py --idea lottery-ticket-90 --batch-size 512", "failed", "claude", st,
        "logs/j-r028.log", "r028", "lottery-ticket-90", finished=st + timedelta(minutes=2),
        exit_code=1), indent=2), st + timedelta(minutes=2))

    # one queued
    write(jobs / "j-r029.json", json.dumps({
        "id": "j-r029", "cmd": "python train.py --idea cosine-vs-step-lr --schedule step --seed 4",
        "status": "queued", "agent": "gemini", "started": None, "log": "logs/j-r029.log",
        "run_id": "r029", "idea": "cosine-vs-step-lr"}, indent=2), now - timedelta(minutes=12))


def start_running_job(root: Path, rng: random.Random, run_id: str, agent: str, idea: str,
                      now: datetime, frac: float = 0.0, epochs: int | None = None) -> None:
    cfg = run_config(rng, idea)
    if epochs:
        cfg["epochs"] = epochs
    total = cfg["epochs"] * STEPS_PER_EPOCH
    st = now - timedelta(seconds=int(frac * 900))
    q, speed = run_quality(rng, cfg), rng.uniform(0.6, 1.6)
    upto = int(total * frac)
    curve = [curve_point(s, total, q, rng, cfg["lr"], speed) for s in range(0, upto + 1, LOG_EVERY)]
    write(root / "runs" / run_id / "metrics.jsonl", "".join(json.dumps(c) + "\n" for c in curve))
    log = f"[{st:%H:%M:%S}] starting {run_id} on cuda:0 ({json.dumps(cfg)})\n"
    log += "".join(f"[{st:%H:%M:%S}] step {c['step']} loss {c['train_loss']:.4f} acc {c['val_acc']:.4f}\n"
                   for c in curve[1:])
    write(root / "logs" / f"j-{run_id}.log", log)
    flags = " ".join(f"--{k.replace('_', '-')} {v}" for k, v in cfg.items() if k not in ("hidden", "depth"))
    write(root / "jobs" / f"j-{run_id}.json", json.dumps(job_json(
        f"j-{run_id}", f"python train.py --idea {idea} {flags}", "running", agent, st,
        f"logs/j-{run_id}.log", run_id, idea, config=cfg, quality=q, speed=speed), indent=2))


# ──────────────────────────────────────────────────────────────────────────
# Live mode
# ──────────────────────────────────────────────────────────────────────────
def live(root: Path, rng: random.Random, interval: float) -> None:
    print(f"Live mode: appending to {root} every {interval}s. Ctrl-C to stop.")
    pool = [p for p in POOL_IDEAS if not (root / "ideas" / f"{p[0]}.md").exists()]
    tick = 0
    while True:
        tick += 1
        now = datetime.now().replace(microsecond=0)
        jobs = []
        for p in sorted((root / "jobs").glob("*.json")):
            try:
                jobs.append(json.loads(p.read_text(encoding="utf-8")))
            except (json.JSONDecodeError, OSError):
                pass
        # advance running jobs whose log is fresh (the stalled one stays stalled)
        active = []
        for job in jobs:
            if job.get("status") != "running":
                continue
            log = root / job["log"]
            if not log.exists() or time.time() - log.stat().st_mtime > 300:
                continue
            active.append(job)
            advance(root, rng, job, now)
        # keep two jobs running
        if len(active) < 2:
            testing = [p.stem for p in (root / "ideas").glob("*.md")
                       if "status: testing" in p.read_text(encoding="utf-8")] or ["cosine-vs-step-lr"]
            run_id = next_run_id(root)
            idea, agent = rng.choice(testing), rng.choice(AGENTS)
            start_running_job(root, rng, run_id, agent, idea, now, frac=0.0, epochs=3)
            print(f"  started j-{run_id} ({agent} on {idea})")
        if tick % 25 == 0:
            kind, tmpl = rng.choice(LIVE_NOTES)
            job = rng.choice(active) if active else {"run_id": "r001", "idea": "adam-eps"}
            text = tmpl.format(run=job["run_id"], idea=job["idea"], mem=rng.uniform(3, 7.5))
            append_note(root, rng.choice(AGENTS), kind, text, now)
        if tick % 15 == 0:
            model = rng.choice(AGENTS)
            tok = rng.randint(5_000, 60_000)
            append_jsonl(root / "usage.jsonl", {"time": now.isoformat(timespec="seconds"), "model": model,
                                                "tokens": tok, "cost_usd": round(tok * 7e-6, 4)})
        if tick % 60 == 0 and pool:
            iid, title, by, tags, body = pool.pop(0)
            write(root / "ideas" / f"{iid}.md",
                  frontmatter(title=title, status="proposed", proposed_by=by, tags=tags,
                              created=now.strftime(TS)) + body + "\n")
            append_note(root, by, "plan", f"Proposing [[{iid}]].", now)
            print(f"  {by} proposed {iid}")
        time.sleep(interval)


def advance(root: Path, rng: random.Random, job: dict, now: datetime) -> None:
    run_id, cfg = job["run_id"], job.get("config") or {}
    total = int(cfg.get("epochs", 3)) * STEPS_PER_EPOCH
    mpath = root / "runs" / run_id / "metrics.jsonl"
    last = -LOG_EVERY
    if mpath.exists():
        lines = mpath.read_text(encoding="utf-8").strip().splitlines()
        if lines:
            last = json.loads(lines[-1])["step"]
    step = last + LOG_EVERY
    q = float(job.get("quality", 0.98))
    if step <= total:
        pt = curve_point(step, total, q, rng, float(cfg.get("lr", 1e-3)), float(job.get("speed", 1.0)))
        append_jsonl(mpath, pt)
        with open(root / job["log"], "a", encoding="utf-8") as fh:
            fh.write(f"[{now:%H:%M:%S}] step {step} loss {pt['train_loss']:.4f} acc {pt['val_acc']:.4f}\n")
        return
    # finished: record the result, close the job, write a notebook entry
    curve = [json.loads(ln) for ln in mpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    started = datetime.fromisoformat(job["started"])
    metrics = final_metrics(curve, cfg, rng, (now - started).total_seconds())
    append_jsonl(root / "results.jsonl", {
        "run_id": run_id, "time": now.isoformat(timespec="seconds"), "agent": job["agent"],
        "idea": job["idea"], "commit": "%07x" % rng.getrandbits(28), "config": cfg, "metrics": metrics})
    job.update(status="done", finished=now.isoformat(timespec="seconds"))
    (root / "jobs" / f"{job['id']}.json").write_text(json.dumps(job, indent=2), encoding="utf-8")
    with open(root / job["log"], "a", encoding="utf-8") as fh:
        fh.write(f"[{now:%H:%M:%S}] done. val_acc={metrics['val_acc']}\n")
    append_note(root, job["agent"], "result",
                f"Run {run_id} on [[{job['idea']}]] finished: val_acc {metrics['val_acc']:.4f}, "
                f"ECE {metrics['ece']:.4f}.", now)
    print(f"  finished {run_id}: val_acc={metrics['val_acc']}")


def append_note(root: Path, model: str, kind: str, text: str, now: datetime) -> None:
    with open(root / "notebook.md", "a", encoding="utf-8") as fh:
        fh.write(f"\n## {now.strftime(TS)} · {model} · {kind}\n\n{text}\n")


def next_run_id(root: Path) -> str:
    nums = [int(p.name[1:]) for p in (root / "runs").glob("r*") if p.name[1:].isdigit()]
    nums += [int(p.stem[3:]) for p in (root / "jobs").glob("j-r*.json") if p.stem[3:].isdigit()]
    return f"r{max(nums, default=0) + 1:03d}"


# ──────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", type=Path, default=DEFAULT_PATH, help=f"where to create it (default: {DEFAULT_PATH})")
    ap.add_argument("--force", action="store_true", help="delete and recreate an existing demo workspace")
    ap.add_argument("--live", action="store_true", help="keep appending data until Ctrl-C")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between live updates (default 1)")
    ap.add_argument("--seed", type=int, default=7, help="random seed for the initial content")
    args = ap.parse_args(argv)
    root = args.path.expanduser().resolve()
    rng = random.Random(args.seed)

    if root.exists() and any(root.iterdir()):
        if args.force:
            if not (root / MARKER).exists():
                print(f"Refusing to delete {root}: it has no {MARKER} marker, so it may not be a demo.",
                      file=sys.stderr)
                return 1
            shutil.rmtree(root)
        elif not args.live:
            print(f"{root} already exists. Use --force to recreate it or --live to animate it.")
            return 1
    if not root.exists() or not any(root.iterdir()):
        seed(root, rng)
        print(f"Created demo workspace at {root}")
    if args.live:
        try:
            live(root, random.Random(), args.interval)
        except KeyboardInterrupt:
            print("\nStopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
