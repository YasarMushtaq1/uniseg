"""Fine-tune UniSeg on preprocessed slices.

From a config file (command-line flags override it):
    python scripts/train.py --config configs/train_spleen.yaml

Single device:
    python scripts/train.py --data-root data/npy/CT_Abd

Multi-GPU (one node, 4 GPUs):
    torchrun --nproc_per_node 4 scripts/train.py --data-root data/npy/CT_Abd
"""

import argparse
import os
from dataclasses import fields
from typing import Optional, Tuple

import torch
import torch.distributed as dist

from uniseg.engine import TrainConfig, Trainer
from uniseg.inference import default_device
from uniseg.utils.config import load_config


def parse_args() -> Tuple[TrainConfig, Optional[str]]:
    """Build a TrainConfig from defaults, then ``--config``, then explicit command-line flags."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None, help="YAML or JSON file with TrainConfig fields")
    known, _ = pre.parse_known_args()
    file_values = load_config(known.config) if known.config else {}
    valid = {field.name for field in fields(TrainConfig)}
    unknown = set(file_values) - valid
    if unknown:
        raise SystemExit(f"Unknown keys in {known.config}: {sorted(unknown)}")

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, parents=[pre]
    )
    for field in fields(TrainConfig):
        default = file_values.get(field.name, field.default)
        flag = "--" + field.name.replace("_", "-")
        if field.type is bool:
            parser.add_argument(flag, action="store_true", default=default)
        else:
            caster = field.type if field.type in (int, float) else str
            parser.add_argument(flag, type=caster, default=default)
    parser.add_argument("--device", default=None, help="e.g. cuda:0, mps, cpu (single-process runs only)")
    args = vars(parser.parse_args())
    device = args.pop("device")
    args.pop("config")
    return TrainConfig(**args), device


def main() -> None:
    config, device_arg = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if world_size > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        trainer = Trainer(
            config,
            device=torch.device("cuda", local_rank),
            rank=dist.get_rank(),
            world_size=world_size,
            local_rank=local_rank,
        )
        try:
            trainer.fit()
        finally:
            dist.destroy_process_group()
    else:
        device = torch.device(device_arg) if device_arg else default_device()
        Trainer(config, device=device).fit()


if __name__ == "__main__":
    main()
