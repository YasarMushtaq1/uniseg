"""Training loop for UniSeg, usable on a single device or under DistributedDataParallel."""

import contextlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import torch
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from ..data import SliceDataset
from ..modeling import UniSeg, build_model
from ..utils.checkpoint import load_training_state, save_training_state
from ..utils.seed import seed_worker, set_seed
from .losses import DiceBCELoss


@dataclass
class TrainConfig:
    """All training hyperparameters. Every field is also a ``--kebab-case`` CLI flag and a config key."""

    data_root: str = "data/npy/CT_Abd"
    task_name: str = "UniSeg-ViT-B"
    model_type: str = "vit_b"
    backbone_checkpoint: str = "work_dir/SAM/sam_vit_b_01ec64.pth"
    work_dir: str = "work_dir"
    num_epochs: int = 1000
    batch_size: int = 2
    num_workers: int = 0
    lr: float = 1e-4
    weight_decay: float = 0.01
    box_jitter: int = 20
    grad_accum_steps: int = 1
    use_amp: bool = False
    use_wandb: bool = False
    resume: Optional[str] = None
    seed: int = 2023
    deterministic: bool = False  # deterministic cuDNN kernels (slower, bit-repeatable on GPU)
    step_checkpoint_every: int = 0  # 0 disables intra-epoch checkpoints


class Trainer:
    """Fine-tunes UniSeg on a :class:`SliceDataset`, writing checkpoints, a loss log and a loss plot."""

    def __init__(
        self,
        config: TrainConfig,
        device: torch.device,
        rank: int = 0,
        world_size: int = 1,
        local_rank: Optional[int] = None,
    ):
        self.cfg = config
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.distributed = world_size > 1
        self.is_main = rank == 0

        set_seed(config.seed + rank, deterministic=config.deterministic)

        run_id = datetime.now().strftime("%Y%m%d-%H%M")
        self.output_dir = Path(config.work_dir) / f"{config.task_name}-{run_id}"

        backbone = build_model(config.model_type, checkpoint=config.backbone_checkpoint)
        model: nn.Module = UniSeg(backbone).to(device)
        self.trainable = UniSeg.trainable_parameters(model)
        if self.distributed:
            model = nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank] if local_rank is not None else None,
                gradient_as_bucket_view=True,
                find_unused_parameters=True,
            )
        self.model = model

        self.optimizer = torch.optim.AdamW(self.trainable, lr=config.lr, weight_decay=config.weight_decay)
        self.criterion = DiceBCELoss()
        self.use_amp = config.use_amp and device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)

        dataset = SliceDataset(config.data_root, box_jitter=config.box_jitter)
        self.sampler = DistributedSampler(dataset) if self.distributed else None
        self.loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=self.sampler is None,
            sampler=self.sampler,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(config.seed + rank),
        )

        self.start_epoch = 0
        self.best_loss = float("inf")
        self.history: List[float] = []
        if config.resume:
            state = load_training_state(config.resume, self._unwrapped, self.optimizer, device)
            self.start_epoch = state["epoch"] + 1
            self.best_loss = state.get("best_loss", self.best_loss)
            self.history = state.get("history", [])

        self.wandb = None
        if config.use_wandb and self.is_main:
            import wandb

            wandb.init(project=config.task_name, config=asdict(config))
            self.wandb = wandb

    # ------------------------------------------------------------------ helpers
    @property
    def _unwrapped(self) -> nn.Module:
        return (
            self.model.module if isinstance(self.model, nn.parallel.DistributedDataParallel) else self.model
        )

    def _log(self, message: str) -> None:
        if self.is_main:
            print(message, flush=True)

    def _save(self, name: str, epoch: int) -> None:
        if self.is_main:
            save_training_state(
                self.output_dir / name,
                self._unwrapped,
                self.optimizer,
                epoch,
                best_loss=self.best_loss,
                history=self.history,
            )

    # ------------------------------------------------------------------ training
    def train_one_epoch(self, epoch: int) -> float:
        """Run one pass over the data and return the mean loss."""
        self.model.train()
        if self.sampler is not None:
            self.sampler.set_epoch(epoch)

        accum = max(1, self.cfg.grad_accum_steps)
        running, num_steps = 0.0, 0
        self.optimizer.zero_grad(set_to_none=True)
        progress = tqdm(self.loader, desc=f"epoch {epoch}", disable=not self.is_main)

        for step, (images, masks, boxes, _) in enumerate(progress):
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)
            boxes = boxes.to(self.device)

            is_update_step = (step + 1) % accum == 0 or (step + 1) == len(self.loader)
            sync = contextlib.nullcontext()
            if self.distributed and not is_update_step:
                sync = self.model.no_sync()

            with sync:
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.use_amp):
                    logits = self.model(images, boxes)
                    loss = self.criterion(logits, masks)
                self.scaler.scale(loss / accum).backward()

            if is_update_step:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            running += loss.item()
            num_steps += 1
            progress.set_postfix(loss=f"{loss.item():.4f}")

            every = self.cfg.step_checkpoint_every
            if every and step > 0 and step % every == 0:
                self._save("uniseg_latest_step.pth", epoch)

        return running / max(num_steps, 1)

    def fit(self) -> None:
        """Train from ``start_epoch`` to ``num_epochs``, checkpointing after every epoch."""
        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "config.json").write_text(json.dumps(asdict(self.cfg), indent=2))
        n_total = sum(p.numel() for p in self._unwrapped.parameters())
        n_train = sum(p.numel() for p in self.trainable)
        self._log(f"Samples: {len(self.loader.dataset)} | params: {n_total:,} ({n_train:,} trainable)")
        self._log(f"Writing checkpoints to {self.output_dir}")

        for epoch in range(self.start_epoch, self.cfg.num_epochs):
            epoch_loss = self.train_one_epoch(epoch)
            if self.distributed:
                loss_tensor = torch.tensor(epoch_loss, device=self.device)
                torch.distributed.all_reduce(loss_tensor, op=torch.distributed.ReduceOp.AVG)
                epoch_loss = loss_tensor.item()

            self.history.append(epoch_loss)
            self._log(f"[{datetime.now():%Y-%m-%d %H:%M}] epoch {epoch}  loss {epoch_loss:.4f}")
            if self.wandb is not None:
                self.wandb.log({"epoch_loss": epoch_loss, "epoch": epoch})

            if epoch_loss < self.best_loss:
                self.best_loss = epoch_loss
                self._save("uniseg_best.pth", epoch)
            self._save("uniseg_latest.pth", epoch)
            if self.is_main:
                self._plot_history()
                self._write_log()
            if self.distributed:
                torch.distributed.barrier()

    def _write_log(self) -> None:
        lines = ["epoch,loss"] + [f"{i},{loss:.6f}" for i, loss in enumerate(self.history)]
        (self.output_dir / "train_log.csv").write_text("\n".join(lines) + "\n")

    def _plot_history(self) -> None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        ax.plot(self.history)
        ax.set(title="Dice + BCE loss", xlabel="Epoch", ylabel="Loss")
        fig.savefig(self.output_dir / "train_loss.png")
        plt.close(fig)
