# UniSeg

UniSeg segments medical images from a box prompt. You draw a bounding box around an organ, lesion or other structure, and UniSeg returns a pixel-accurate mask. It works on 2D images and on 2D slices taken from 3D CT and MR volumes.

The model has three parts:

- A **ViT image encoder** turns a 1024×1024 image into a 64×64 grid of features.
- A **prompt encoder** embeds the bounding box.
- A **mask decoder** combines the two and predicts the mask.

During fine-tuning, the image encoder and mask decoder are trained and the prompt encoder stays frozen. The loss is soft Dice plus binary cross-entropy.

![architecture](assets/architecture.png)

---

## TL;DR

**Evaluate the released model on the sample set (~400 MB download, no GPU needed):**

```bash
make install                              # dependencies + editable package
make checkpoint demo-data                 # v1.0 release assets: trained weights + 10-case sample set
make evaluate-demo                        # → results/ (metrics tables, plots, log)
```

**Full pipeline: train and evaluate on MSD Spleen CT:**

```bash
make install-dev     # dependencies, editable package, pre-commit hooks
make data            # download MSD Spleen CT, split it (seed 2023) and preprocess it
make train           # fine-tune with configs/train_spleen.yaml
make export evaluate # export the best checkpoint, then write metrics, plots and logs to results/
```

`make help` lists every target. Each step is also a plain Python script, described below.

---

## Results

The committed `results/` come from `make evaluate-demo`: the v1.0 checkpoint on the 10-case sample set
(8 2D modalities plus one CT and one MR volume, 38 structures), prompted with tight ground-truth boxes.
NSD uses a 2 mm tolerance for CT/MR and 2 pixels for 2D images.

| Case | n | Dice | NSD |
|---|---|---|---|
| **all** | 38 | 0.9261 ± 0.0729 | 0.5844 ± 0.2623 |
| 2DBox_CXR_demo | 1 | 0.9245 ± 0.0000 | 0.6764 ± 0.0000 |
| 2DBox_Dermoscopy_demo | 1 | 0.9708 ± 0.0000 | 0.1776 ± 0.0000 |
| 2DBox_Endoscopy_demo | 1 | 0.9875 ± 0.0000 | 0.4732 ± 0.0000 |
| 2DBox_Fundus_demo | 1 | 0.9806 ± 0.0000 | 0.2424 ± 0.0000 |
| 2DBox_Mammography_demo | 4 | 0.7912 ± 0.0985 | 0.1286 ± 0.0535 |
| 2DBox_Microscope_demo | 22 | 0.9590 ± 0.0167 | 0.6205 ± 0.1800 |
| 2DBox_OCT_demo | 4 | 0.8918 ± 0.0542 | 0.8437 ± 0.0678 |
| 2DBox_US_demo | 1 | 0.8871 ± 0.0000 | 0.3089 ± 0.0000 |
| 3DBox_CT_demo | 2 | 0.8524 ± 0.1062 | 0.9634 ± 0.0186 |
| 3DBox_MR_demo | 1 | 0.9066 ± 0.0000 | 0.8614 ± 0.0000 |

![metrics](results/plots/metrics_boxplot.png)
![examples](results/plots/examples.png)

---

## Project layout

```
src/uniseg/                 Python package (installed with `pip install -e .`)
├── modeling/               network: ViT image encoder, prompt encoder, mask decoder
├── data/                   SliceDataset, preprocessing (resizing, CT windowing, label cleaning)
├── engine/                 Trainer + TrainConfig, Dice+BCE loss
├── evaluation.py           Dice / NSD scoring of box-prompted 3D predictions
├── inference.py            UniSegPredictor: embed an image once, segment many boxes
├── apps/gui.py             PyQt5 desktop app
└── utils/                  seeding, config loading, checkpoints, metrics, plotting

configs/                    YAML experiment configs (train_*.yaml, eval_*.yaml)
scripts/                    command-line entry points (download, preprocess, train, evaluate, infer)
notebooks/                  demo.ipynb: inference walk-through and results plots
tests/                      unit tests (utilities, data, model, one tiny training epoch)
results/                    saved metrics tables, plots and logs (see results/README.md)
extensions/                 point-prompt, text-prompt and 3D sparse-marker variants
comparisons/                baselines (DeepLabV3+, nnU-Net)
assets/                     README figures and the demo image
```

Not in git: `data/` (downloaded datasets) and `work_dir/` (backbone weights, training runs, checkpoints).

---

## Setup

You need Python 3.9+ and PyTorch 2.0+. Pick **one**:

```bash
# conda
conda env create -f environment.yml && conda activate uniseg

# or pip / venv
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[dev]"
```

If you need a specific CUDA build of PyTorch, install it from https://pytorch.org first.

Optional extras: `gui` (PyQt5), `extensions` (monai, transformers, opencv), `logging` (wandb), `notebooks` (jupyter),
for example `pip install -e ".[gui]"`.

---

## Data

Datasets are downloaded, never committed.

| Dataset | Use | How to get it |
|---|---|---|
| **MSD Task09 Spleen** (41 labelled CT volumes, CC-BY-SA 4.0) | default train/test pipeline | `make data` (automatic, ~1.5 GB, no login) |
| **FLARE22** (abdominal CT, 13 organs) | larger multi-organ experiment (`configs/*_ct_abd.yaml`) | free registration at https://flare22.grand-challenge.org/, then see below |
| **Sample set** (10 cases: CXR, dermoscopy, endoscopy, fundus, mammography, microscopy, OCT, US, CT, MR; 16 MB) | quick evaluation (`configs/eval_demo.yaml`) | `make demo-data` (v1.0 release asset) |
| SAM ViT-B backbone | training starting point | `make backbone` (automatic, SHA-256 verified) |

`make data` runs these steps, which you can also run yourself:

```bash
python scripts/download_data.py spleen                         # → data/Spleen/{images,labels}
python scripts/split_dataset.py data/Spleen --image-suffix .nii.gz --label-suffix .nii.gz --seed 2023
python scripts/preprocess_volumes.py --images data/Spleen/images --labels data/Spleen/labels \
    --output data/npy/Spleen --modality CT --image-suffix .nii.gz --label-suffix .nii.gz
python scripts/preprocess_volumes.py --images data/Spleen/testing/images --labels data/Spleen/testing/labels \
    --output data/npy/Spleen_test --modality CT --image-suffix .nii.gz --label-suffix .nii.gz
```

The split holds out 20% of cases (half validation, half test) with a fixed seed. Preprocessing:

- applies a soft-tissue CT window (level 40, width 400); other modalities are clipped at the 0.5–99.5 percentiles;
- removes objects smaller than 1000 voxels in 3D and 100 pixels per slice;
- keeps only slices with foreground and resizes them to 1024×1024 (`imgs/*.npy`, `gts/*.npy`);
- saves one cropped `.npz` per case at the original resolution, used for evaluation.

**FLARE22:** after downloading into `data/FLARE22Train`:

```bash
python scripts/split_dataset.py data/FLARE22Train --image-suffix _0000.nii.gz --label-suffix .nii.gz
python scripts/preprocess_volumes.py --images data/FLARE22Train/images --labels data/FLARE22Train/labels \
    --output data/npy/CT_Abd --modality CT --remove-labels 12
python scripts/preprocess_volumes.py --images data/FLARE22Train/testing/images \
    --labels data/FLARE22Train/testing/labels --output data/npy/CT_Abd_test --modality CT --remove-labels 12
```

**Your own 2D images:** `python scripts/preprocess_images.py --images raw/images --labels raw/labels --output data/npy/MyData`

---

## Training

```bash
make train                                             # = python scripts/train.py --config configs/train_spleen.yaml
python scripts/train.py --config configs/train_spleen.yaml --num-epochs 20   # CLI flags override the config
torchrun --nproc_per_node 4 scripts/train.py --config configs/train_ct_abd.yaml   # multi-GPU
sbatch scripts/train_slurm.sh --config configs/train_ct_abd.yaml                  # multi-node SLURM
```

The image encoder and mask decoder are fine-tuned; the prompt encoder is frozen. The loss is soft Dice + BCE, the optimiser AdamW.
Every `TrainConfig` field is a config key and a `--kebab-case` flag (`python scripts/train.py -h`).

Each run writes `work_dir/<task-name>-<timestamp>/` with `config.json`, `uniseg_latest.pth`, `uniseg_best.pth`,
`train_log.csv` and `train_loss.png`. Then:

```bash
make export      # newest run's uniseg_best.pth → work_dir/UniSeg/uniseg_vit_b.pth (inference weights)
make summarize   # copy its loss log, summary and loss plot into results/
```

`make summarize` reads the loss history stored inside the training checkpoint, so it also works if only the `.pth` survived.

### Reproducibility

- `seed: 2023` in every config seeds Python `random`, NumPy and PyTorch (`uniseg.utils.seed.set_seed`); each DataLoader
  worker gets a derived seed, so box-prompt jitter is repeatable too.
- `deterministic: true` additionally forces deterministic cuDNN kernels (slower) for bit-repeatable GPU runs.
- The data split uses its own fixed seed (`--seed 2023`), and the SAM backbone download is SHA-256 checked.
- Each run saves its full resolved `config.json`; `results/logs/evaluate.log` records versions and settings.

---

## Evaluation

```bash
make evaluate                                            # = scripts/evaluate.py --config configs/eval_spleen.yaml
python scripts/evaluate.py --config configs/eval_ct_abd.yaml --checkpoint path/to/weights.pth
```

For every structure in every test case, the model is prompted slice by slice with the tight box around the ground truth,
and the stacked 3D mask is scored with **Dice** and **normalised surface Dice** (NSD, 2 mm tolerance). Outputs:

| File | Contents |
|---|---|
| `results/metrics_summary.md` / `.csv` | mean ± std Dice and NSD, overall and per label |
| `results/metrics_per_case.csv` | one row per (case, label) |
| `results/plots/metrics_boxplot.png`, `examples.png` | metric distribution and example predictions |
| `results/logs/evaluate.log` | settings, library versions, per-case scores |
| `results/logs/train_log.csv`, `results/plots/train_loss.png` | training curve (from `make summarize`) |

---

## Model checkpoint and sample data

The trained weights and the sample set are assets of the [v1.0 release](https://github.com/yasarmushtaq1/uniseg/releases/tag/v1.0),
not files in git:

| Asset | Size | SHA-256 | Get it |
|---|---|---|---|
| `uniseg_vit_b.pth` (ViT-B, inference weights) | 375 MB | `34b34b78…5be74` | `make checkpoint` → `work_dir/UniSeg/uniseg_vit_b.pth` |
| `demo_data.zip` | 16 MB | `bb1625f4…a489e` | `make demo-data` → `data/demo/{imgs,gts}` |

`make checkpoint` verifies the full hash. Maintainers rebuild the assets with `make release-assets` (writes `dist/`).

---

## Inference

1. Put the trained UniSeg weights at `work_dir/UniSeg/uniseg_vit_b.pth` (`make checkpoint`).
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

## Extensions

The `extensions/` folder contains three variants:

- **Point prompts** (`extensions/point_prompt`): segment from a single click instead of a box.
- **Text prompts** (`extensions/text_prompt`): segment from an organ name. A CLIP text encoder replaces the box encoder.
- **3D sparse markers** (`extensions/seg_3dnii_sparse_marker`): segment a whole 3D volume from boxes on a few slices, interpolating between them.

Each folder includes its own scripts. These variants need the `extensions` extra.

## Baselines

The `comparisons/` folder has training and inference scripts for DeepLabV3+ and nnU-Net. Both read the same preprocessed `npz` data. `uniseg/utils/surface_dice.py` provides the evaluation metrics: Dice and normalised surface distance.

---

## Tests and code quality

```bash
make test       # fast unit tests: seeding, configs, metrics, preprocessing, dataset, model, export
make test-all   # also trains one tiny epoch on CPU
make lint       # ruff lint + format check (also runs in GitHub Actions and as a pre-commit hook)
make format     # auto-fix
```

---

## Acknowledgements

The network architecture (ViT image encoder, prompt encoder, mask decoder) and the pretrained ViT-B backbone come from
**Segment Anything** (Meta AI, Apache 2.0):

```bibtex
@inproceedings{kirillov2023segany,
  title     = {Segment Anything},
  author    = {Kirillov, Alexander and Mintun, Eric and Ravi, Nikhila and Mao, Hanzi and Rolland, Chloe and
               Gustafson, Laura and Xiao, Tete and Whitehead, Spencer and Berg, Alexander C. and Lo, Wan-Yen and
               Doll{\'a}r, Piotr and Girshick, Ross},
  booktitle = {ICCV},
  year      = {2023}
}
```

The MSD Spleen data is from the Medical Segmentation Decathlon (Antonelli et al., *Nature Communications* 2022).

## License

MIT. See [LICENSE](LICENSE).

The network code in `src/uniseg/modeling/` is adapted from Segment Anything and remains under its
[Apache 2.0 license](https://github.com/facebookresearch/segment-anything/blob/main/LICENSE).
