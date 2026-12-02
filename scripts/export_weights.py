"""Convert a training checkpoint (single- or multi-GPU) into inference weights.

python scripts/export_weights.py work_dir/UniSeg-ViT-B-*/uniseg_best.pth work_dir/UniSeg/uniseg_vit_b.pth
"""

import argparse

from uniseg.utils.checkpoint import export_inference_weights

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("training_checkpoint")
    parser.add_argument("output")
    args = parser.parse_args()
    print(f"Wrote {export_inference_weights(args.training_checkpoint, args.output)}")
