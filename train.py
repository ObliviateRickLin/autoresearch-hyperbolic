"""
Autoresearch pretraining script.
Supports single-GPU and torchrun/DDP multi-GPU execution.
Usage:
  uv run train.py
  torchrun --standalone --nproc_per_node=4 train.py
"""

import contextlib
import gc
import math
import os
import time
from dataclasses import asdict

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from hyperbolic import HyperbolicGPTConfig, LTransformerDecoder, build_dual_optimizer
from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, _document_batches, evaluate_bpb

# ---------------------------------------------------------------------------
# Hyperparameters (edit these directly, no CLI flags needed)
# ---------------------------------------------------------------------------

# Model architecture
ASPECT_RATIO = 65       # base width = DEPTH * ASPECT_RATIO
HEAD_DIM = 65           # must stay odd for HELM-style rotary attention
DEPTH = 6               # number of transformer layers
CURVATURE = 1.0

# Optimization
TOTAL_BATCH_SIZE = 2**17  # global tokens per optimizer step across all GPUs
DEVICE_BATCH_SIZE = 4     # per-rank batch size; lower default leaves headroom on shared GPUs
LR = 2e-4
HYP_LR = 2e-4
WEIGHT_DECAY = 0.01
HYP_WEIGHT_DECAY = 0.0
WARMUP_RATIO = 0.03
MIN_LR_RATIO = 0.1
STABILIZE_EVERY = 10
STARTUP_STEPS = 10

# DDP
FIND_UNUSED_PARAMETERS = False

# Reporting
H100_BF16_PEAK_FLOPS = 989.5e12


def setup_distributed():
    if not torch.cuda.is_available():
        raise RuntimeError("autoresearch-hyperbolic requires at least one NVIDIA GPU.")
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    torch.cuda.set_device(local_rank)
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    device = torch.device("cuda", local_rank)
    return distributed, rank, local_rank, world_size, device


def cleanup_distributed(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def rank0_print(rank: int, *args, **kwargs) -> None:
    if rank == 0:
        print(*args, **kwargs)


def distributed_document_batches(split: str, rank: int, world_size: int):
    base_iter = _document_batches(split)
    batch_idx = 0
    while True:
        doc_batch, epoch = next(base_iter)
        if batch_idx % world_size == rank:
            yield doc_batch, epoch
        batch_idx += 1


def make_distributed_train_dataloader(tokenizer, batch_size: int, seq_len: int, rank: int, world_size: int, device):
    row_capacity = seq_len + 1
    batches = distributed_document_batches("train", rank, world_size)
    bos_token = tokenizer.get_bos_token_id()
    doc_buffer = []
    epoch = 1

    def refill_buffer():
        nonlocal epoch
        doc_batch, epoch = next(batches)
        token_lists = tokenizer.encode(doc_batch, prepend=bos_token)
        doc_buffer.extend(token_lists)

    row_buffer = torch.empty((batch_size, row_capacity), dtype=torch.long)
    cpu_buffer = torch.empty(2 * batch_size * seq_len, dtype=torch.long, pin_memory=True)
    gpu_buffer = torch.empty(2 * batch_size * seq_len, dtype=torch.long, device=device)
    cpu_inputs = cpu_buffer[: batch_size * seq_len].view(batch_size, seq_len)
    cpu_targets = cpu_buffer[batch_size * seq_len :].view(batch_size, seq_len)
    inputs = gpu_buffer[: batch_size * seq_len].view(batch_size, seq_len)
    targets = gpu_buffer[batch_size * seq_len :].view(batch_size, seq_len)

    while True:
        for row_idx in range(batch_size):
            pos = 0
            while pos < row_capacity:
                while len(doc_buffer) < 1000:
                    refill_buffer()
                remaining = row_capacity - pos
                best_idx = -1
                best_len = 0
                for i, doc in enumerate(doc_buffer):
                    doc_len = len(doc)
                    if doc_len <= remaining and doc_len > best_len:
                        best_idx = i
                        best_len = doc_len
                if best_idx >= 0:
                    doc = doc_buffer.pop(best_idx)
                    row_buffer[row_idx, pos : pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
                else:
                    shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
                    doc = doc_buffer.pop(shortest_idx)
                    row_buffer[row_idx, pos : pos + remaining] = torch.tensor(doc[:remaining], dtype=torch.long)
                    pos += remaining
        cpu_inputs.copy_(row_buffer[:, :-1])
        cpu_targets.copy_(row_buffer[:, 1:])
        gpu_buffer.copy_(cpu_buffer, non_blocking=True)
        yield inputs, targets, epoch


def move_manifolds_to_device(model: LTransformerDecoder, device: torch.device) -> None:
    for name in ("manifold_in", "manifold_hidden", "manifold_out"):
        manifold = getattr(model, name, None)
        if manifold is None or not hasattr(manifold, "k"):
            continue
        manifold.k = manifold.k.to(device=device)
        manifold.c = manifold.k


def build_model_config(depth: int, vocab_size: int) -> HyperbolicGPTConfig:
    base_width = depth * ASPECT_RATIO
    n_head = max(1, round(base_width / HEAD_DIM))
    n_embd = n_head * HEAD_DIM
    return HyperbolicGPTConfig(
        sequence_len=MAX_SEQ_LEN,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=n_head,
        n_embd=n_embd,
        curvature=CURVATURE,
    )


def get_lr_multiplier(progress: float) -> float:
    progress = min(max(progress, 0.0), 1.0)
    if WARMUP_RATIO > 0.0 and progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO
    decay_progress = 0.0 if progress <= WARMUP_RATIO else (progress - WARMUP_RATIO) / max(1.0 - WARMUP_RATIO, 1e-8)
    cosine_decay = 0.5 * (1 + math.cos(math.pi * decay_progress))
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * cosine_decay


def set_optimizer_lrs(optimizer, progress: float) -> float:
    lrm = get_lr_multiplier(progress)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
    return lrm


def reduce_mean(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    if distributed:
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    return value


def reduce_max(value: torch.Tensor, distributed: bool) -> torch.Tensor:
    if distributed:
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
    return value


def main() -> None:
    distributed, rank, local_rank, world_size, device = setup_distributed()
    t_start = time.time()
    torch.manual_seed(42 + rank)
    torch.cuda.manual_seed(42 + rank)
    torch.cuda.manual_seed_all(42 + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    try:
        tokenizer = Tokenizer.from_directory()
        vocab_size = tokenizer.get_vocab_size()
        config = build_model_config(DEPTH, vocab_size)
        base_model = LTransformerDecoder(config)
        base_model.to(device)
        move_manifolds_to_device(base_model, device)

        param_counts = {
            "total": sum(p.numel() for p in base_model.parameters()),
            "manifold": sum(p.numel() for p in base_model.parameters() if hasattr(p, "manifold")),
        }
        optimizer = build_dual_optimizer(
            base_model,
            lr=LR,
            weight_decay=WEIGHT_DECAY,
            hyp_lr=HYP_LR,
            hyp_weight_decay=HYP_WEIGHT_DECAY,
            stabilize=STABILIZE_EVERY,
        )
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]

        model = base_model
        if distributed:
            model = DDP(
                base_model,
                device_ids=[local_rank],
                broadcast_buffers=False,
                find_unused_parameters=FIND_UNUSED_PARAMETERS,
            )

        num_flops_per_token = base_model.estimate_flops()
        tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN * world_size
        assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0, "TOTAL_BATCH_SIZE must divide evenly across ranks."
        grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd
        train_loader = make_distributed_train_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, rank, world_size, device)
        x, y, epoch = next(train_loader)
        optimizer.zero_grad(set_to_none=True)

        rank0_print(rank, f"Using DDP: {distributed}")
        rank0_print(rank, f"World size: {world_size}")
        rank0_print(rank, f"Time budget: {TIME_BUDGET}s")
        rank0_print(rank, f"Model config: {asdict(config)}")
        rank0_print(rank, f"Parameter counts: {param_counts}")
        rank0_print(rank, f"Grad accum steps: {grad_accum_steps}")

        t_start_training = time.time()
        smooth_train_loss = 0.0
        total_training_time = 0.0
        step = 0

        while True:
            torch.cuda.synchronize(device)
            t0 = time.time()
            micro_loss_sum = torch.zeros((), device=device)

            for micro_step in range(grad_accum_steps):
                sync_context = model.no_sync() if distributed and micro_step < grad_accum_steps - 1 else contextlib.nullcontext()
                with sync_context:
                    with autocast_ctx:
                        loss = model(x, y)
                    micro_loss_sum += loss.detach()
                    (loss / grad_accum_steps).backward()
                x, y, epoch = next(train_loader)

            progress = min(total_training_time / TIME_BUDGET, 1.0)
            lrm = set_optimizer_lrs(optimizer, progress)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            mean_loss = reduce_mean(micro_loss_sum / grad_accum_steps, distributed)
            fail_flag = torch.tensor(float((not torch.isfinite(mean_loss)) or mean_loss.item() > 100.0), device=device)
            fail_flag = reduce_max(fail_flag, distributed)
            if fail_flag.item() > 0:
                if rank == 0:
                    print("FAIL")
                raise SystemExit(1)

            torch.cuda.synchronize(device)
            dt_tensor = torch.tensor(time.time() - t0, device=device)
            dt = reduce_max(dt_tensor, distributed).item()
            if step >= STARTUP_STEPS:
                total_training_time += dt

            mean_loss_f = mean_loss.item()
            ema_beta = 0.9
            smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * mean_loss_f
            debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
            pct_done = 100 * progress
            tok_per_sec = int(TOTAL_BATCH_SIZE / max(dt, 1e-6))
            mfu = 100 * num_flops_per_token * TOTAL_BATCH_SIZE / max(dt, 1e-6) / (H100_BF16_PEAK_FLOPS * world_size)
            remaining = max(0.0, TIME_BUDGET - total_training_time)

            if rank == 0:
                print(
                    f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} "
                    f"| lrm: {lrm:.3f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} "
                    f"| mfu: {mfu:.1f}% | epoch: {epoch} | remaining: {remaining:.0f}s    ",
                    end="",
                    flush=True,
                )

            if step == 0:
                gc.collect()
                gc.freeze()
                gc.disable()
            elif (step + 1) % 5000 == 0:
                gc.collect()

            step += 1
            if step > STARTUP_STEPS and total_training_time >= TIME_BUDGET:
                break

        if rank == 0:
            print()

        if distributed:
            dist.barrier()
        val_bpb = torch.tensor(float("nan"), device=device)
        if rank == 0:
            base_model.eval()
            with autocast_ctx:
                val_bpb.fill_(evaluate_bpb(base_model, tokenizer, DEVICE_BATCH_SIZE))
        if distributed:
            dist.broadcast(val_bpb, src=0)
            dist.barrier()

        t_end = time.time()
        total_tokens = step * TOTAL_BATCH_SIZE
        peak_vram_mb = torch.tensor(torch.cuda.max_memory_allocated(device) / 1024 / 1024, device=device)
        peak_vram_mb = reduce_max(peak_vram_mb, distributed)
        steady_state_mfu = (
            100
            * num_flops_per_token
            * TOTAL_BATCH_SIZE
            * max(step - STARTUP_STEPS, 0)
            / max(total_training_time, 1e-6)
            / (H100_BF16_PEAK_FLOPS * world_size)
        )

        if rank == 0:
            print("---")
            print(f"val_bpb:          {val_bpb.item():.6f}")
            print(f"training_seconds: {total_training_time:.1f}")
            print(f"total_seconds:    {t_end - t_start:.1f}")
            print(f"peak_vram_mb:     {peak_vram_mb.item():.1f}")
            print(f"mfu_percent:      {steady_state_mfu:.2f}")
            print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
            print(f"num_steps:        {step}")
            print(f"num_params_M:     {param_counts['total'] / 1e6:.1f}")
            print(f"depth:            {DEPTH}")

    finally:
        cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
