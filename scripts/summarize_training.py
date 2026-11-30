"""Recover the training log and loss curve from a training checkpoint.

Training checkpoints (``uniseg_latest.pth`` / ``uniseg_best.pth``) store the per-epoch loss
history, so the log and plot can be rebuilt even if the run folder was lost.

    python scripts/summarize_training.py work_dir/<run>/uniseg_latest.pth --output results
"""

import argparse
import json
from pathlib import Path

import torch


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--output", type=Path, default=Path("results"))
    args = p.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if "history" not in state:
        raise SystemExit(
            f"{args.checkpoint} has no loss history. It is an inference-only weight file; "
            "use the training checkpoint (uniseg_latest.pth) instead."
        )
    history = [float(x) for x in state["history"]]
    (args.output / "logs").mkdir(parents=True, exist_ok=True)
    (args.output / "plots").mkdir(parents=True, exist_ok=True)

    lines = ["epoch,loss"] + [f"{i},{loss:.6f}" for i, loss in enumerate(history)]
    (args.output / "logs" / "train_log.csv").write_text("\n".join(lines) + "\n")
    info = {
        "source_checkpoint": args.checkpoint.name,
        "epochs_completed": state.get("epoch", len(history) - 1) + 1,
        "best_loss": state.get("best_loss"),
        "final_loss": history[-1] if history else None,
    }
    (args.output / "logs" / "train_summary.json").write_text(json.dumps(info, indent=2) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(range(len(history)), history)
    ax.set(title="Training loss (Dice + BCE)", xlabel="Epoch", ylabel="Loss")
    fig.tight_layout()
    fig.savefig(args.output / "plots" / "train_loss.png", dpi=150)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
