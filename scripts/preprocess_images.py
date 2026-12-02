"""Convert 2D images + label maps (e.g. PNG) into 1024x1024 training samples.

python scripts/preprocess_images.py --images raw/images --labels raw/labels --output data/npy/Derm_Skin

Polyp datasets store RGB or JPEG masks; ``--binarize`` turns them into a single 0/1 label
(grey value > 127 is foreground), for example:

python scripts/preprocess_images.py --images data/Kvasir-SEG/images --labels data/Kvasir-SEG/masks \
    --output data/npy/Kvasir --image-suffix .jpg --label-suffix .jpg --binarize
"""

import argparse
from pathlib import Path

import numpy as np
from skimage import io
from tqdm import tqdm

from uniseg.data.preprocessing import binarize_mask, normalize_mr, resize_image, resize_mask, to_rgb


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prefix", default=None, help="file name prefix (default: <output folder name>_)")
    p.add_argument("--image-suffix", default=".png")
    p.add_argument("--label-suffix", default=".png")
    p.add_argument("--remove-labels", type=int, nargs="*", default=[])
    p.add_argument(
        "--binarize",
        action="store_true",
        help="treat the mask as binary: grey value > 127 is label 1 (for RGB/JPEG polyp masks)",
    )
    p.add_argument(
        "--intensity-cutoff", action="store_true", help="percentile clipping (useful for grey images)"
    )
    args = p.parse_args()

    prefix = args.prefix if args.prefix is not None else args.output.name + "_"
    (args.output / "imgs").mkdir(parents=True, exist_ok=True)
    (args.output / "gts").mkdir(parents=True, exist_ok=True)

    label_files = sorted(args.labels.glob(f"*{args.label_suffix}"))
    for label_path in tqdm(label_files):
        stem = label_path.name[: -len(args.label_suffix)]
        image_path = args.images / f"{stem}{args.image_suffix}"
        if not image_path.exists():
            continue

        labels = io.imread(label_path)
        if args.binarize:
            labels = binarize_mask(labels)
        labels = np.uint8(labels)
        for label_id in args.remove_labels:
            labels[labels == label_id] = 0

        image = io.imread(image_path)
        if image.max() > 255:
            image = np.uint8((image - image.min()) / (image.max() - image.min()) * 255.0)
        image = to_rgb(image)
        if args.intensity_cutoff:
            image = normalize_mr(image)

        name = prefix + stem
        np.savez_compressed(args.output / f"{name}.npz", imgs=image, gts=labels)
        np.save(args.output / "imgs" / f"{name}.npy", resize_image(image) / 255.0)
        np.save(args.output / "gts" / f"{name}.npy", resize_mask(labels))


if __name__ == "__main__":
    main()
