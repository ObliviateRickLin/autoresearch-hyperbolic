# autoresearch

![teaser](progress.png)

This fork adds a HELM-D style hyperbolic decoder, `torchrun`/DDP multi-GPU support, and a generic remote SSH execution wrapper while keeping the original autoresearch data pipeline and `val_bpb` metric.

The research emphasis in this fork is the hyperbolic algorithm itself: cleaner Lorentz geometry, more elegant attention and normalization, and better efficiency for a given 5-minute budget. The execution layer exists to support that goal, not to replace it.

*One day, frontier AI research used to be done by meat computers in between eating, sleeping, having other fun, and synchronizing once in a while using sound wave interconnect in the ritual of "group meeting". That era is long gone. Research is now entirely the domain of autonomous swarms of AI agents running across compute cluster megastructures in the skies. The agents claim that we are now in the 10,205th generation of the code base, in any case no one could tell if that's right or wrong as the "code" is now a self-modifying binary that has grown beyond human comprehension. This repo is the story of how it all began. -@karpathy, March 2026*.

The idea: give an AI agent a small but real LLM training setup and let it experiment autonomously overnight. It modifies the code, trains for 5 minutes, checks if the result improved, keeps or discards, and repeats. You wake up in the morning to a log of experiments and (hopefully) a better model. Upstream autoresearch keeps the mutable surface extremely small; this fork keeps the same autonomous-research loop but expands the mutable surface to the full hyperbolic algorithm stack. The agent is allowed to evolve `train.py`, the Lorentz geometry modules under `hyperbolic/`, and the generic remote execution wrapper. The fixed benchmark remains the autoresearch data pipeline and `val_bpb` metric.

## How it works

The repo is still deliberately small, but the mutable surface is larger than upstream:

- **`prepare.py`** - fixed constants, one-time data prep, runtime dataloader source, and evaluation. This remains read-only.
- **`train.py`** - top-level training control, hyperparameters, DDP flow, and summary output.
- **`hyperbolic/`** - HELM-D style Lorentz manifold, attention, normalization, feed-forward, and optimizer components. This is in scope for evolution.
- **`scripts/remote_run.py`** - generic local-to-remote SSH execution wrapper. This is in scope when execution changes are part of the experiment.
- **`program.md`** - baseline instructions for the coding agent.

By design, training runs for a **fixed 5-minute time budget** (wall clock, excluding startup/compilation), regardless of the details of your compute. The metric is **val_bpb** (validation bits per byte) — lower is better, and vocab-size-independent so architectural changes are fairly compared.

## Quick start

**Requirements:** NVIDIA GPU(s), Python 3.10+, [uv](https://docs.astral.sh/uv/), and `geoopt`. Remote SSH runs also require `ssh`, `scp`, and `tmux` on the remote node.

```bash

# 1. Install uv project manager (if you don't already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Install dependencies
uv sync

# 3. Download data and train tokenizer (one-time, ~2 min)
uv run prepare.py

# 4. Manually run a single training experiment (~5 min)
uv run train.py

# 5. Or launch a remote experiment over SSH
uv run python scripts/remote_run.py
```

If the above commands all work ok, your setup is working and you can go into autonomous research mode.

## Running the agent

Simply spin up your Claude/Codex or whatever you want in this repo (and disable all permissions), then you can prompt something like:

```
Hi have a look at program.md and let's kick off a new experiment! let's do the setup first.
```

The `program.md` file is essentially a super lightweight "skill".

## Project structure

```
prepare.py      — constants, data prep + runtime utilities (do not modify)
train.py        — hyperbolic model wiring, optimizer, DDP training loop
hyperbolic/     — mutable Lorentz / HELM-D style algorithm stack
scripts/        — remote SSH execution wrapper
program.md      — agent instructions
pyproject.toml  — dependencies
```

## Design choices

- **Expanded but bounded mutation surface.** Upstream autoresearch only mutates `train.py`. This fork intentionally expands that to `train.py`, `hyperbolic/`, and the remote execution wrapper so the agent can evolve the full hyperbolic algorithm rather than only top-level wiring.
- **Hyperbolic-first research bias.** The preferred changes are to geometry, manifold operations, attention, normalization, feed-forward structure, curvature handling, and hyperbolic optimization. Remote execution changes are secondary.
- **Fixed time budget.** Training always runs for exactly 5 minutes, regardless of your specific platform. This means you can expect approx 12 experiments/hour and approx 100 experiments while you sleep. There are two upsides of this design decision. First, this makes experiments directly comparable regardless of what the agent changes (model size, batch size, architecture, etc). Second, this means that autoresearch will find the most optimal model for your platform in that time budget. The downside is that your runs (and results) become not comparable to other people running on other compute platforms.
- **Fixed benchmark, mutable algorithm.** The dataset, tokenizer, and `val_bpb` metric remain the autoresearch baseline, but the agent is allowed to change geometry, attention, normalization, optimizer behavior, and, when needed, remote execution details.

## Platform support

This fork targets NVIDIA GPUs and supports both single-GPU and `torchrun` multi-GPU execution. The intended production path is local agent control plus remote SSH training on one multi-GPU node.

Seeing as there seems to be a lot of interest in tinkering with autoresearch on much smaller compute platforms than an H100, a few extra words. If you're going to try running autoresearch on smaller computers (Macbooks etc.), I'd recommend one of the forks below. On top of this, here are some recommendations for how to tune the defaults for much smaller models for aspiring forks:

1. To get half-decent results I'd use a dataset with a lot less entropy, e.g. this [TinyStories dataset](https://huggingface.co/datasets/karpathy/tinystories-gpt4-clean). These are GPT-4 generated short stories. Because the data is a lot narrower in scope, you will see reasonable results with a lot smaller models (if you try to sample from them after training).
2. You might experiment with decreasing `vocab_size`, e.g. from 8192 down to 4096, 2048, 1024, or even - simply byte-level tokenizer with 256 possibly bytes after utf-8 encoding.
3. In `prepare.py`, you'll want to lower `MAX_SEQ_LEN` a lot, depending on the computer even down to 256 etc. As you lower `MAX_SEQ_LEN`, you may want to experiment with increasing `DEVICE_BATCH_SIZE` in `train.py` slightly to compensate. The number of tokens per fwd/bwd pass is the product of these two.
4. Also in `prepare.py`, you'll want to decrease `EVAL_TOKENS` so that your validation loss is evaluated on a lot less data.
5. In `train.py`, the primary single knob that controls model complexity is the `DEPTH` (default 8, here). A lot of variables are just functions of this, so e.g. lower it down to e.g. 4.
6. You'll want to most likely use `WINDOW_PATTERN` of just "L", because "SSSL" uses alternating banded attention pattern that may be very inefficient for you. Try it.
7. You'll want to lower `TOTAL_BATCH_SIZE` a lot, but keep it powers of 2, e.g. down to `2**14` (~16K) or so even, hard to tell.

I think these would be the reasonable hyperparameters to play with. Ask your favorite coding agent for help and copy paste them this guide, as well as the full source code.

## Notable forks

- [miolini/autoresearch-macos](https://github.com/miolini/autoresearch-macos) (MacOS)
- [trevin-creator/autoresearch-mlx](https://github.com/trevin-creator/autoresearch-mlx) (MacOS)
- [jsegov/autoresearch-win-rtx](https://github.com/jsegov/autoresearch-win-rtx) (Windows)

## License

MIT
