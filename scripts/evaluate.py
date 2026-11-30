"""Evaluate a UniSeg checkpoint on preprocessed test cases and save metrics, plots and a log.

    python scripts/evaluate.py --config configs/eval_spleen.yaml
    python scripts/evaluate.py --checkpoint work_dir/UniSeg/uniseg_vit_b.pth --data data/npy/Spleen_test

Writes to ``--output`` (default ``results/``):
    metrics_per_case.csv   Dice and NSD for every (case, label)
    metrics_summary.csv    mean ± std per label and overall
    metrics_summary.md     the same table in Markdown, for the README
    plots/metrics_boxplot.png
    plots/examples.png     a few predictions overlaid on the input slice
    logs/evaluate.log      run settings and timings
"""

import argparse
import csv
import hashlib
import json
import logging
import platform
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

from uniseg import UniSegPredictor, __version__
from uniseg.evaluation import LabelResult, evaluate_case, load_case, segment_volume, summarize
from uniseg.utils.config import load_config
from uniseg.utils.seed import set_seed

DEFAULTS = {
    "checkpoint": "work_dir/UniSeg/uniseg_vit_b.pth",
    "data": "data/npy/Spleen_test",
    "gts": None,
    "output": "results",
    "model_type": "vit_b",
    "device": None,
    "tolerance_mm": 2.0,
    "box_jitter": 0,
    "max_cases": None,
    "seed": 2023,
    "group_by": "label",
}


def parse_args() -> argparse.Namespace:
    """Defaults, then ``--config``, then explicit command-line flags."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, _ = pre.parse_known_args()
    values = dict(DEFAULTS)
    if known.config:
        values.update(load_config(known.config))

    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, parents=[pre]
    )
    p.add_argument("--checkpoint", default=values["checkpoint"])
    p.add_argument("--data", default=values["data"], help="folder of .npz test cases")
    p.add_argument("--gts", default=values["gts"], help="separate folder of ground-truth .npz (optional)")
    p.add_argument("--output", default=values["output"])
    p.add_argument("--model-type", default=values["model_type"])
    p.add_argument("--device", default=values["device"])
    p.add_argument("--tolerance-mm", type=float, default=values["tolerance_mm"], help="NSD tolerance")
    p.add_argument(
        "--box-jitter", type=int, default=values["box_jitter"], help="max px added to each box side"
    )
    p.add_argument("--max-cases", type=int, default=values["max_cases"])
    p.add_argument("--seed", type=int, default=values["seed"])
    p.add_argument(
        "--group-by", choices=["label", "case"], default=values["group_by"], help="summary grouping"
    )
    return p.parse_args()


def make_segmenter(predictor: UniSegPredictor):
    """Wrap the predictor as ``segment(slice, box) -> mask`` on 2D slices.

    The image embedding is cached, so several labels on the same slice reuse one encoder pass.
    """
    last_key = [None]

    def segment(image2d: np.ndarray, box: np.ndarray) -> np.ndarray:
        key = hashlib.blake2b(np.ascontiguousarray(image2d).tobytes(), digest_size=16).hexdigest()
        if key != last_key[0]:
            predictor.set_image(image2d)
            last_key[0] = key
        return predictor.predict(box)

    return segment


def write_tables(results: List[LabelResult], out: Path, group_by: str = "label") -> dict:
    """Write per-case and summary CSV/Markdown tables and return the summary."""
    with open(out / "metrics_per_case.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["case", "label", "dice", "nsd"])
        writer.writeheader()
        writer.writerows(asdict(r) for r in results)

    summary = summarize(results, group_by)
    with open(out / "metrics_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "n", "dice_mean", "dice_std", "nsd_mean", "nsd_std"])
        for name, s in summary.items():
            writer.writerow(
                [name, s["n"], *(f"{s[k]:.4f}" for k in ("dice_mean", "dice_std", "nsd_mean", "nsd_std"))]
            )

    lines = ["| Group | n | Dice | NSD |", "|---|---|---|---|"]
    for name, s in summary.items():
        lines.append(
            f"| {name} | {s['n']} | {s['dice_mean']:.4f} ± {s['dice_std']:.4f} | "
            f"{s['nsd_mean']:.4f} ± {s['nsd_std']:.4f} |"
        )
    (out / "metrics_summary.md").write_text("\n".join(lines) + "\n")
    return summary


def plot_results(
    results: List[LabelResult],
    cases: List[Path],
    segment,
    out: Path,
    gts_dir: Optional[Path] = None,
    n_examples: int = 5,
) -> None:
    """Box plot of the metrics and a few qualitative examples."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from uniseg.data.dataset import mask_to_box
    from uniseg.utils.visualization import show_box, show_mask

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.boxplot([[r.dice for r in results], [r.nsd for r in results]])
    ax.set_xticks([1, 2], ["Dice", "NSD"])
    ax.set(ylim=(0, 1.02), title=f"UniSeg test metrics (n={len(results)})")
    fig.tight_layout()
    fig.savefig(out / "plots" / "metrics_boxplot.png", dpi=150)
    plt.close(fig)

    examples = cases[:n_examples]
    fig, axes = plt.subplots(1, len(examples), figsize=(4 * len(examples), 4), squeeze=False)
    for ax, path in zip(axes[0], examples):
        image, labels, _, _ = load_case(path, gts_dir)
        label = int(np.unique(labels[labels > 0])[0])
        gt = np.uint8(labels == label)
        z = int(np.argmax(gt.sum(axis=(1, 2))))  # slice where the structure is largest
        pred = segment_volume(image[z : z + 1], gt[z : z + 1], segment)[0]
        ax.imshow(image[z], cmap="gray" if image[z].ndim == 2 else None)
        show_mask(pred, ax)
        show_box(mask_to_box(gt[z]), ax)
        ax.set_title(f"{path.stem}\nlabel {label}" + (f", slice {z}" if len(image) > 1 else ""), fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "plots" / "examples.png", dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    out = Path(args.output)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "logs" / "evaluate.log", mode="w")],
    )
    log = logging.getLogger("evaluate")
    log.info("settings %s", json.dumps({k: v for k, v in vars(args).items()}, default=str))
    log.info("uniseg %s | torch %s | python %s", __version__, torch.__version__, platform.python_version())

    cases = sorted(Path(args.data).glob("*.npz"))[: args.max_cases]
    if not cases:
        raise SystemExit(f"No .npz cases in {args.data}. Run `make data` first.")

    gts_dir = Path(args.gts) if args.gts else None
    predictor = UniSegPredictor.from_checkpoint(args.checkpoint, args.model_type, args.device)
    log.info("checkpoint %s on %s, %d cases", args.checkpoint, predictor.device, len(cases))
    digest = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    log.info("checkpoint sha256 %s", digest)
    segment = make_segmenter(predictor)

    results: List[LabelResult] = []
    for path in cases:
        start = time.time()
        case_results = evaluate_case(path, segment, args.tolerance_mm, args.box_jitter, gts_dir)
        results.extend(case_results)
        for r in case_results:
            log.info(
                "%s label %d  dice %.4f  nsd %.4f  (%.1fs)",
                r.case,
                r.label,
                r.dice,
                r.nsd,
                time.time() - start,
            )

    summary = write_tables(results, out, args.group_by)
    plot_results(results, cases, segment, out, gts_dir)
    overall = summary["all"]
    log.info(
        "overall dice %.4f ± %.4f | nsd %.4f ± %.4f",
        overall["dice_mean"],
        overall["dice_std"],
        overall["nsd_mean"],
        overall["nsd_std"],
    )
    log.info("wrote results to %s", out)


if __name__ == "__main__":
    main()
