import argparse
import os
import time
import math
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm

from nanogpt.gpt2 import GPT2, GPTConfig
from nanogpt.dataloader import DataLoader
from nanogpt.bpe import BPE

Model = GPT2 | DDP


@dataclass
class DistributedContext:
    ddp: bool
    rank: int
    local_rank: int
    world_size: int
    master_process: bool
    device: torch.device


@dataclass
class TrainConfig:
    seed: int = 42
    max_lr: float = 6e-4
    min_lr: float = max_lr * 0.1
    warmup_steps: int = 50
    max_steps: int = 200

    use_complie: bool = False

    vocab_size: int = 50304
    total_batch_size: int = 2**19
    micro_batch_size: int = 2  # micro batch size / B
    block_size: int = 2048  # sequence length / T
    val_loss_steps: int = 256

    train_data_path: str = "data/train.txt"
    val_data_path: str = "data/valid.txt"

    model_dir: str = "artifacts/checkpoints"
    log_dir: str = "artifacts/logs"
    tokenizer_dir: str = "artifacts/tokenizer"

    model_name: str = "gpt2-wxs-bpe"


def init_distributed_mode() -> DistributedContext:
    ddp = int(os.environ.get("RANK", -1)) != -1
    if ddp:
        dist.init_process_group(backend="nccl")
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        master_process = ddp_rank == 0
        device = torch.device("cuda", ddp_local_rank)
        torch.cuda.set_device(ddp_local_rank)
    else:
        ddp_rank = 0
        ddp_local_rank = 0
        ddp_world_size = 1
        master_process = True
        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
    return DistributedContext(
        ddp,
        ddp_rank,
        ddp_local_rank,
        ddp_world_size,
        master_process,
        device,
    )


def get_lr(it: int, cfg: TrainConfig) -> float:
    if it < cfg.warmup_steps:
        return cfg.max_lr * (it + 1) / cfg.warmup_steps
    if it >= cfg.max_steps:
        return cfg.min_lr
    decay_ratio = (it - cfg.warmup_steps) / (cfg.max_steps - cfg.warmup_steps)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return (cfg.max_lr - cfg.min_lr) * coeff + cfg.min_lr


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)


def build_tokenizer(cfg: TrainConfig):
    tokenizer = BPE()
    tokenizer.load(load_dir=cfg.tokenizer_dir)
    return tokenizer


def build_dataloaders(
    cfg: TrainConfig,
    ddp: DistributedContext,
    tokenizer: BPE,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        tokenizer=tokenizer,
        data_path=cfg.train_data_path,
        B=cfg.micro_batch_size,
        T=cfg.block_size,
        process_rank=ddp.rank,
        num_processes=ddp.world_size,
    )
    val_loader = DataLoader(
        tokenizer=tokenizer,
        data_path=cfg.val_data_path,
        B=cfg.micro_batch_size,
        T=cfg.block_size,
        process_rank=ddp.rank,
        num_processes=ddp.world_size,
    )
    return train_loader, val_loader


def build_model(cfg: TrainConfig, ddp: DistributedContext) -> tuple[Model, GPT2]:
    model = GPT2(GPTConfig(vocab_size=cfg.vocab_size, block_size=cfg.block_size))
    model.to(ddp.device)
    if cfg.use_complie:
        model = torch.compile(model)
    if ddp.ddp:
        model = DDP(model, device_ids=[ddp.local_rank])
    raw_model = model.module if ddp.ddp else model
    return model, raw_model


def build_optimizer(
    raw_model: GPT2, cfg: TrainConfig, device: torch.device
) -> torch.optim.Optimizer:
    optimizer = raw_model.configure_optimizers(
        weight_decay=0.1, learning_rate=cfg.max_lr, device_type=device.type
    )
    return optimizer


def setup_logging(cfg: TrainConfig) -> str:
    os.makedirs(cfg.log_dir, exist_ok=True)
    log_file = os.path.join(cfg.log_dir, f"{cfg.model_name}.log")
    with open(log_file, "w", encoding="utf-8"):
        pass
    return log_file


def train_step(
    model: Model,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: TrainConfig,
    ddp: DistributedContext,
    log_file: str,
):
    model.train()
    grad_accum_steps = cfg.total_batch_size // (
        cfg.micro_batch_size * cfg.block_size * ddp.world_size
    )
    t1 = time.time()

    optimizer.zero_grad()
    loss_accum = 0.0

    micro_iter = range(grad_accum_steps)
    if ddp.master_process:
        micro_iter = tqdm(
            micro_iter,
            unit="micro_step",
            desc=f"Step {step + 1}/{cfg.max_steps}",
            leave=False,
            ncols=160,
        )
    for micro_step in micro_iter:
        x, y = train_loader.next_batch()
        x, y = x.to(ddp.device), y.to(ddp.device)

        sync_context = (
            model.no_sync()
            if ddp.ddp and micro_step < grad_accum_steps - 1
            else nullcontext()
        )
        with sync_context:
            with torch.autocast(device_type=ddp.device.type, dtype=torch.bfloat16):
                logit, loss = model(x, y)
            loss = loss / grad_accum_steps
            loss_accum += loss.detach()
            loss.backward()
    if ddp.ddp:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    lr = get_lr(step, cfg)
    for item in optimizer.param_groups:
        item["lr"] = lr
    optimizer.step()

    t2 = time.time()
    dt = (t2 - t1) * 1000

    # if ddp.device.type == "cuda":
    #     torch.cuda.synchronize()

    if ddp.master_process:
        tqdm.write(
            f"step: {step + 1:2d}, loss: {loss_accum.item():.6f}, lr: {lr:.10f}, norm: {norm:.4f} dt: {dt:.2f}ms"
        )
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{step} train {loss_accum.item():.6f}\n")


@torch.no_grad()
def estimate_val_loss(
    model: Model,
    val_loader: DataLoader,
    step: int,
    cfg: TrainConfig,
    ddp: DistributedContext,
    log_file: str,
):
    model.eval()
    val_loader.reset()
    val_loss_accum = 0.0
    with torch.no_grad():
        for _ in range(cfg.val_loss_steps):
            x, y = val_loader.next_batch()
            x, y = x.to(ddp.device), y.to(ddp.device)

            sync_context = (
                model.no_sync()
                if ddp.ddp and _ < cfg.val_loss_steps - 1
                else nullcontext()
            )
            with sync_context:
                with torch.autocast(device_type=ddp.device.type, dtype=torch.bfloat16):
                    logit, loss = model(x, y)
                loss = loss / cfg.val_loss_steps
                val_loss_accum += loss.detach()
    if ddp.ddp:
        dist.all_reduce(val_loss_accum, op=dist.ReduceOp.AVG)
    if ddp.master_process:
        tqdm.write(f"validation loss: {val_loss_accum.item():.4f}")
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"{step} val {val_loss_accum.item():.4f}\n")


def main():
    parse = argparse.ArgumentParser(description="Train GPT2.")
    parse.add_argument("--seed", type=int, default=42)
    parse.add_argument("--max_lr", type=float, default=6e-4)
    parse.add_argument("--min_lr", type=float, default=None)
    parse.add_argument("--warmup_steps", type=int, default=50)
    parse.add_argument("--max_steps", type=int, default=200)
    parse.add_argument("--use_complie", action="store_true")
    parse.add_argument("--vocab_size", type=int, default=16384)
    parse.add_argument("--total_batch_size", type=int, default=2**19)
    parse.add_argument("--micro_batch_size", type=int, default=2)
    parse.add_argument("--block_size", type=int, default=2048)
    parse.add_argument("--val_loss_steps", type=int, default=256)
    parse.add_argument("--train_data_path", type=str, default="data/train.txt")
    parse.add_argument("--val_data_path", type=str, default="data/valid.txt")
    parse.add_argument("--model_dir", type=str, default="artifacts/checkpoints")
    parse.add_argument("--log_dir", type=str, default="artifacts/logs")
    parse.add_argument("--tokenizer_dir", type=str, default="artifacts/tokenizer")
    parse.add_argument("--model_name", type=str, default="gpt2-wxs-bpe")
    args = parse.parse_args()

    kwargs = {k: v for k, v in vars(args).items() if v is not None}
    cfg = TrainConfig(**kwargs)
    ddp = init_distributed_mode()

    set_seed(cfg.seed)
    log_file = setup_logging(cfg)

    tokenizer = build_tokenizer(cfg)
    model, raw_model = build_model(cfg, ddp)
    optimizer = build_optimizer(raw_model, cfg, ddp.device)
    train_loader, val_loader = build_dataloaders(cfg, ddp, tokenizer)

    assert (
        cfg.total_batch_size % (cfg.micro_batch_size * cfg.block_size * ddp.world_size)
        == 0
    )

    for step in range(cfg.max_steps):
        # Verify
        if (step > 0 and step % 20 == 0) or step == cfg.max_steps - 1:
            estimate_val_loss(model, val_loader, step, cfg, ddp, log_file)

        # Train
        train_step(model, train_loader, optimizer, step, cfg, ddp, log_file)

    if ddp.ddp:
        dist.destroy_process_group()

    if not ddp.ddp or ddp.rank == 0:
        os.makedirs(cfg.model_dir, exist_ok=True)
        torch.save(
            raw_model.state_dict(), os.path.join(cfg.model_dir, cfg.model_name + ".pt")
        )


if __name__ == "__main__":
    main()
