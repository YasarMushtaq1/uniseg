"""Move a random share of cases from images/ + labels/ into validation/ and testing/ folders.

python scripts/split_dataset.py data/FLARE22Train --image-suffix _0000.nii.gz --label-suffix .nii.gz
python scripts/split_dataset.py data/videos --folders      # each case is a folder (e.g. video frames)
"""

import argparse
import random
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, help="folder containing images/ and labels/")
    p.add_argument("--holdout", type=float, default=0.2, help="fraction moved out of training (split 50/50)")
    p.add_argument("--image-suffix", default=".png")
    p.add_argument("--label-suffix", default=".png")
    p.add_argument("--folders", action="store_true", help="cases are sub-folders with identical names")
    p.add_argument("--seed", type=int, default=2023)
    args = p.parse_args()

    images, labels = args.root / "images", args.root / "labels"
    cases = sorted(path.name for path in labels.iterdir() if not path.name.startswith("."))
    rng = random.Random(args.seed)
    held_out = rng.sample(cases, int(len(cases) * args.holdout))
    validation = set(held_out[: len(held_out) // 2])

    for name in held_out:
        split = "validation" if name in validation else "testing"
        image_name = name if args.folders else name[: -len(args.label_suffix)] + args.image_suffix
        for src_dir, item in ((images, image_name), (labels, name)):
            dst_dir = args.root / split / src_dir.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_dir / item), str(dst_dir / item))

    print(
        f"train: {len(cases) - len(held_out)}, validation: {len(validation)}, "
        f"testing: {len(held_out) - len(validation)}"
    )


if __name__ == "__main__":
    main()
