"""Convert 3D CT/MR NIfTI volumes into 1024x1024 2D training slices.

    python scripts/preprocess_volumes.py \
        --images data/FLARE22Train/images --labels data/FLARE22Train/labels \
        --output data/npy/CT_Abd --modality CT --remove-labels 12 --max-cases 40

Writes ``<output>/imgs/*.npy`` (float [0, 1], 1024x1024x3), ``<output>/gts/*.npy`` (uint8 labels)
and one cropped ``.npz`` per case (original resolution, for evaluation).
"""

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

from uniseg.data.preprocessing import (
    clean_label_volume,
    min_max_normalize,
    normalize_mr,
    resize_image,
    resize_mask,
    window_ct,
)


def process_case(image_path: Path, label_path: Path, case_id: str, out: Path, args) -> int:
    labels = sitk.GetArrayFromImage(sitk.ReadImage(str(label_path)))
    labels = clean_label_volume(
        labels,
        remove_ids=args.remove_labels,
        instance_id=args.instance_label,
        min_voxels_3d=args.min_voxels_3d,
        min_pixels_2d=args.min_pixels_2d,
    )
    slices = np.unique(np.nonzero(labels)[0])
    if slices.size == 0:
        return 0

    image_itk = sitk.ReadImage(str(image_path))
    volume = sitk.GetArrayFromImage(image_itk)
    if args.modality.upper() == "CT":
        volume = window_ct(volume, args.window_level, args.window_width)
    else:
        volume = normalize_mr(volume)

    image_roi, label_roi = volume[slices], labels[slices]
    np.savez_compressed(out / f"{case_id}.npz", imgs=image_roi, gts=label_roi, spacing=image_itk.GetSpacing())
    if args.save_nifti:
        sitk.WriteImage(sitk.GetImageFromArray(image_roi), str(out / f"{case_id}_img.nii.gz"))
        sitk.WriteImage(sitk.GetImageFromArray(label_roi), str(out / f"{case_id}_gt.nii.gz"))

    for i, (img2d, gt2d) in enumerate(zip(image_roi, label_roi)):
        rgb = np.repeat(img2d[:, :, None], 3, axis=-1)
        name = f"{case_id}-{i:03d}.npy"
        np.save(out / "imgs" / name, min_max_normalize(resize_image(rgb)))
        np.save(out / "gts" / name, resize_mask(gt2d))
    return len(slices)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--modality", default="CT", help="CT uses windowing; anything else uses percentile clipping"
    )
    p.add_argument("--prefix", default=None, help="file name prefix (default: <output folder name>_)")
    p.add_argument("--image-suffix", default="_0000.nii.gz")
    p.add_argument("--label-suffix", default=".nii.gz")
    p.add_argument("--remove-labels", type=int, nargs="*", default=[])
    p.add_argument(
        "--instance-label", type=int, default=None, help="split this label into connected instances"
    )
    p.add_argument("--window-level", type=float, default=40)
    p.add_argument("--window-width", type=float, default=400)
    p.add_argument("--min-voxels-3d", type=int, default=1000)
    p.add_argument("--min-pixels-2d", type=int, default=100)
    p.add_argument("--max-cases", type=int, default=None, help="only process the first N cases")
    p.add_argument("--save-nifti", action="store_true", help="also write cropped volumes for visual checks")
    args = p.parse_args()

    prefix = args.prefix if args.prefix is not None else args.output.name + "_"
    (args.output / "imgs").mkdir(parents=True, exist_ok=True)
    (args.output / "gts").mkdir(parents=True, exist_ok=True)

    cases = []
    for label_path in sorted(args.labels.glob(f"*{args.label_suffix}")):
        stem = label_path.name[: -len(args.label_suffix)]
        image_path = args.images / f"{stem}{args.image_suffix}"
        if image_path.exists():
            cases.append((image_path, label_path, prefix + stem))
    cases = cases[: args.max_cases]
    print(f"{len(cases)} cases with matching image and label")

    total = sum(process_case(img, lbl, cid, args.output, args) for img, lbl, cid in tqdm(cases))
    print(f"Wrote {total} slices to {args.output}")


if __name__ == "__main__":
    main()
