# autoresearch-hyperbolic

This fork runs autonomous hyperbolic model research with local code control and remote SSH training.

Important: unlike upstream autoresearch, this fork does **not** restrict experimentation to `train.py` only. The mutable research surface is the whole hyperbolic algorithm stack: `train.py`, `hyperbolic/`, and the remote execution layer when needed.

Research priority:
1. Evolve the hyperbolic algorithm itself first.
2. Prefer cleaner, more elegant, more efficient geometry-aware designs over brute-force complexity.
3. Only change the remote execution layer when it directly improves research throughput or enables a hyperbolic experiment that would otherwise be blocked.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date. The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**:
   - `README.md` for repository context.
   - `prepare.py` for fixed constants, tokenizer, dataloader source, and evaluation. Do not modify it.
   - `train.py` for high-level training control, hyperparameters, and DDP flow.
   - `hyperbolic/` for the HELM-D style Lorentz modules you are allowed to modify.
   - `scripts/remote_run.py` for the remote execution backend.
4. **Verify local data exists**: `~/.cache/autoresearch/` must contain tokenizer files so local inspection and rank-0 evaluation can run.
5. **Verify remote host access**:
   - `REMOTE_HOST`
   - `REMOTE_ROOT_DIR`
   - `REMOTE_VENV_ACTIVATE`
   - `REMOTE_GPUS`
   Optional:
   - `REMOTE_SSH_OPTS`
   - `REMOTE_CUDA_VISIBLE_DEVICES`
6. **Verify remote data exists**: the remote node must already have the autoresearch cache prepared. If not, tell the human to SSH in once and run `uv run prepare.py`.
7. **Initialize results.tsv**: create `results.tsv` with just the header row.
8. **Confirm and go**: once the above is true, begin the loop.

## Experimentation

Each experiment still uses the fixed 5-minute wall-clock training budget defined in `prepare.py`, but the actual training runs remotely over SSH through the local wrapper:

```bash
uv run python scripts/remote_run.py
```

Redirect the full output when running experiments:

```bash
uv run python scripts/remote_run.py > run.log 2>&1
```

**What you CAN do:**
- Modify `train.py`.
- Modify files under `hyperbolic/`.
- Modify `scripts/remote_run.py` when execution changes are necessary.
- Update docs or prompts when they are directly required for the remote hyperbolic workflow.

**What you CANNOT do:**
- Modify `prepare.py`.
- Change the meaning of `val_bpb`.
- Switch datasets or tokenizers away from the autoresearch baseline unless the human explicitly asks.

**The goal is still simple: get the lowest val_bpb.** The difference is only the model family and execution backend: HELM-D style hyperbolic decoder, DDP-aware training, remote SSH execution. In this fork, "model change" includes geometry, manifold ops, attention, normalization, feed-forward blocks, and optimizer behavior.

**Primary success criterion:** better hyperbolic algorithms.

That means:
- Lower `val_bpb` is the hard metric.
- Among similarly performing changes, prefer the more elegant and more computationally efficient hyperbolic design.
- Prefer improving Lorentz geometry, attention, normalization, residual structure, feed-forward structure, curvature handling, or hyperbolic optimization before touching orchestration code.
- Do not add ugly engineering complexity unless it clearly unlocks a meaningful model improvement.

## Output format

The remote wrapper must preserve the summary fields in the local `run.log`, so these commands remain valid:

```bash
grep "^val_bpb:\|^peak_vram_mb:" run.log
```

Expected summary block:

```text
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            6
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated).

Header:

```text
commit	val_bpb	memory_gb	status	description
```

Columns:
1. short git commit hash
2. val_bpb (use `0.000000` for crashes)
3. peak memory in GB rounded to `.1f` (use `0.0` for crashes)
4. status: `keep`, `discard`, or `crash`
5. short description

## The experiment loop

LOOP FOREVER:

1. Inspect git state and current best commit.
2. Change `train.py`, `hyperbolic/`, or, if truly needed, the remote execution layer with one concrete experimental idea.
3. Commit the change.
4. Run the remote experiment via `uv run python scripts/remote_run.py > run.log 2>&1`.
5. Read results with `grep "^val_bpb:\|^peak_vram_mb:" run.log`.
6. If the grep output is empty, treat it as a crash and inspect `tail -n 50 run.log`.
7. Record the result in `results.tsv` without committing that file.
8. If val_bpb improved, keep the commit and continue from there.
9. If val_bpb is tied or close, prefer the cleaner and more efficient hyperbolic algorithm.
10. If val_bpb is clearly worse, reset back to the previous best commit.

**Timeout**: if a remote run exceeds 15 minutes, kill it and treat it as a crash.

**Crashes**: use judgment. Fix obvious bugs quickly. If the idea is fundamentally broken, log the crash and move on.

**Never stop on your own**: once the loop begins, continue until the human interrupts you.
