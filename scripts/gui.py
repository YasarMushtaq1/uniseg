"""Launch the interactive box-prompt segmentation GUI (requires PyQt5)."""

import argparse
import sys

from uniseg.apps.gui import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--checkpoint", default="work_dir/UniSeg/uniseg_vit_b.pth")
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    sys.exit(run(args.checkpoint, args.model_type, args.device))
