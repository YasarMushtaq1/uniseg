"""Segment one object in a 2D image from a bounding-box prompt.

python scripts/infer.py -i assets/img_demo.png -o outputs --box 95 255 190 350
"""

import argparse
from pathlib import Path

from skimage import io

from uniseg import UniSegPredictor


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-i", "--image", default="assets/img_demo.png", help="input image")
    parser.add_argument("-o", "--output-dir", default="outputs", help="where to write the mask")
    parser.add_argument(
        "--box",
        type=float,
        nargs=4,
        metavar=("X0", "Y0", "X1", "Y1"),
        default=[95, 255, 190, 350],
        help="box prompt in pixel coordinates",
    )
    parser.add_argument("-c", "--checkpoint", default="work_dir/UniSeg/uniseg_vit_b.pth")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--device", default=None)
    parser.add_argument("--show", action="store_true", help="display the result with matplotlib")
    args = parser.parse_args()

    predictor = UniSegPredictor.from_checkpoint(args.checkpoint, args.model_type, args.device)
    image = io.imread(args.image)
    predictor.set_image(image)
    mask = predictor.predict(args.box)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"seg_{Path(args.image).name}"
    io.imsave(out_path, mask * 255, check_contrast=False)
    print(f"Mask saved to {out_path}")

    if args.show:
        import matplotlib.pyplot as plt

        from uniseg.utils.visualization import show_box, show_mask

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, title in zip(axes, ("Input + box prompt", "UniSeg segmentation")):
            ax.imshow(image, cmap="gray" if image.ndim == 2 else None)
            show_box(args.box, ax)
            ax.set_title(title)
            ax.axis("off")
        show_mask(mask, axes[1])
        plt.show()


if __name__ == "__main__":
    main()
