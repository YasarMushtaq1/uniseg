# UniSeg

UniSeg segments medical images from a box prompt. You draw a bounding box around an organ, lesion or other structure, and UniSeg returns a pixel-accurate mask. It works on 2D images and on 2D slices taken from 3D CT and MR volumes.

The model has three parts:

- A **ViT image encoder** turns a 1024×1024 image into a 64×64 grid of features.
- A **prompt encoder** embeds the bounding box.
- A **mask decoder** combines the two and predicts the mask.

During fine-tuning, the image encoder and mask decoder are trained and the prompt encoder stays frozen. The loss is soft Dice plus binary cross-entropy.

![architecture](assets/architecture.png)

---

## Project layout

```
uniseg/                     Python package
├── modeling/               network definition
│   ├── builder.py          build_model(), backbone sizes (vit_b / vit_l / vit_h)
│   ├── uniseg.py           UniSeg training wrapper, box-prompt decoding helpers
│   └── image_encoder.py, prompt_encoder.py, mask_decoder.py, transformer.py, sam.py
├── data/
│   ├── dataset.py          SliceDataset: imgs/*.npy + gts/*.npy  →  (image, mask, box)
│   └── preprocessing.py    resizing, normalisation, CT windowing, label cleaning
├── engine/
│   ├── trainer.py          Trainer + TrainConfig (single GPU, multi-GPU, AMP, resume)
│   └── losses.py           DiceBCELoss
├── inference.py            UniSegPredictor: embed an image once, segment many boxes
├── apps/
│   └── gui.py              PyQt5 desktop app
└── utils/                  checkpoints, visualisation, evaluation metrics

scripts/                    command-line entry points
├── preprocess_volumes.py   3D NIfTI (CT/MR)  → training slices
├── preprocess_images.py    2D images (PNG…)  → training slices
├── split_dataset.py        hold out validation / testing cases
├── train.py                training (single device or torchrun)
├── train_slurm.sh          multi-node training on SLURM
├── export_weights.py       training checkpoint → inference weights
├── infer.py                segment an image from the command line
└── gui.py                  launch the desktop app

extensions/                 point-prompt, text-prompt and 3D sparse-marker variants
comparisons/                baselines (DeepLabV3+, nnU-Net)
tests/                      unit and smoke tests
```

---

## Installation

You need Python 3.9 or newer, and PyTorch 2.0 or newer. Install the PyTorch build that matches your CUDA, MPS or CPU setup first.

```bash
conda create -n uniseg python=3.10 -y
conda activate uniseg
pip install -e .                       # core package
pip install -e ".[preprocess,gui]"   # optional extras
```

These extras are available:

| Extra        | Adds                                      | Needed for                          |
|--------------|-------------------------------------------|-------------------------------------|
| `preprocess` | `connected-components-3d`, `nibabel`      | `scripts/preprocess_volumes.py`     |
| `gui`        | `PyQt5`                                   | `scripts/gui.py`                    |
| `extensions` | `monai`, `transformers`, `opencv-python`  | `extensions/`, `comparisons/`       |
| `logging`    | `wandb`                                   | `--use-wandb`                       |
| `dev`        | `pytest`, `ruff`, `black`                 | tests and linting                   |

---

## Quick start

1. Put the trained UniSeg weights at `work_dir/UniSeg/uniseg_vit_b.pth`.
2. Run inference from the command line, the Python API, or the GUI.

**Command line**

```bash
python scripts/infer.py -i assets/img_demo.png --box 95 255 190 350 --show
```

The mask is written to `outputs/seg_img_demo.png`.

**Python**

```python
from skimage import io
from uniseg import UniSegPredictor

predictor = UniSegPredictor.from_checkpoint("work_dir/UniSeg/uniseg_vit_b.pth")
predictor.set_image(io.imread("assets/img_demo.png"))     # computes the image embedding once
mask = predictor.predict([95, 255, 190, 350])              # (H, W) uint8
masks = predictor.predict([[95, 255, 190, 350],            # several boxes at once
                           [300, 200, 420, 330]])          # (N, H, W)
```

**GUI**

```bash
python scripts/gui.py
```

Load an image and drag boxes over the structures you want to segment. Use **Save Mask** to export the label image. `Ctrl+Z` undoes the last box and `Ctrl+Q` quits.

---

## Training

### 1. Prepare data

Training reads one folder per dataset, laid out like this:

```
data/npy/<name>/
├── imgs/<case>-<slice>.npy   float32, 1024×1024×3, values in [0, 1]
└── gts/<case>-<slice>.npy    uint8,   1024×1024, integer label ids (0 = background)
```

**3D CT or MR volumes (NIfTI).** The example below uses an abdominal CT dataset with 13 organ labels:

```bash
python scripts/split_dataset.py data/FLARE22Train --image-suffix _0000.nii.gz --label-suffix .nii.gz
python scripts/preprocess_volumes.py \
    --images data/FLARE22Train/images --labels data/FLARE22Train/labels \
    --output data/npy/CT_Abd --modality CT --remove-labels 12
```

This script does the following:

- Applies a soft-tissue window to CT (level 40, width 400). For other modalities it clips intensities at the 0.5–99.5 percentiles instead.
- Removes objects smaller than 1000 voxels in 3D and smaller than 100 pixels in each slice.
- Keeps only the slices that contain foreground.
- Resizes those slices to 1024×1024.

It also saves one cropped `.npz` file per case at the original resolution, for evaluation.

**2D images:**

```bash
python scripts/preprocess_images.py --images raw/images --labels raw/labels --output data/npy/Derm_Skin
```

### 2. Get the pretrained backbone

Training starts from the pretrained ViT-B backbone at `work_dir/SAM/sam_vit_b_01ec64.pth`. If the file is missing, `train.py` offers to download it.

### 3. Train

On a single GPU, Apple Silicon (MPS) or CPU:

```bash
python scripts/train.py --data-root data/npy/CT_Abd --batch-size 2
```

On several GPUs in one machine:

```bash
torchrun --nproc_per_node 4 scripts/train.py --data-root data/npy/CT_Abd --batch-size 8 --num-workers 8
```

On several machines with SLURM (edit the `#SBATCH` lines for your cluster):

```bash
sbatch scripts/train_slurm.sh --data-root data/npy/CT_Abd
```

Commonly used options:

| Option                    | Default | Description                               |
|---------------------------|---------|-------------------------------------------|
| `--num-epochs`            | 1000    | number of epochs                          |
| `--lr`                    | 1e-4    | AdamW learning rate                       |
| `--weight-decay`          | 0.01    | AdamW weight decay                        |
| `--box-jitter`            | 20      | random box enlargement (px) for training  |
| `--grad-accum-steps`      | 1       | gradient accumulation                     |
| `--use-amp`               | off     | mixed precision (CUDA)                    |
| `--resume PATH`           | –       | continue from a training checkpoint       |
| `--use-wandb`             | off     | log to Weights & Biases                   |

Run `python scripts/train.py -h` to see every option.

Each run writes `work_dir/<task-name>-<timestamp>/`. That folder contains:

- `config.json`
- `uniseg_latest.pth`
- `uniseg_best.pth`
- `train_loss.png`

### 4. Export for inference

```bash
python scripts/export_weights.py work_dir/<run>/uniseg_best.pth work_dir/UniSeg/uniseg_vit_b.pth
```

This works for both single-GPU and multi-GPU checkpoints.

---

## Extensions

The `extensions/` folder contains three variants:

- **Point prompts** (`extensions/point_prompt`): segment from a single click instead of a box.
- **Text prompts** (`extensions/text_prompt`): segment from an organ name. A CLIP text encoder replaces the box encoder.
- **3D sparse markers** (`extensions/seg_3dnii_sparse_marker`): segment a whole 3D volume from boxes on a few slices, interpolating between them.

Each folder includes its own scripts. These variants need the `extensions` extra.

## Baselines

The `comparisons/` folder has training and inference scripts for DeepLabV3+ and nnU-Net. Both read the same preprocessed `npz` data. `uniseg/utils/surface_dice.py` provides the evaluation metrics: Dice and normalised surface distance.

---

## Tests

```bash
pip install -e ".[dev]"
pytest -m "not slow"    # fast unit tests
pytest                  # also runs one tiny training epoch on CPU
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
