# Results

Saved outputs of training and evaluation. They are written by:

```bash
make summarize   # logs/train_log.csv, logs/train_summary.json, plots/train_loss.png
make evaluate    # metrics_*.csv, metrics_summary.md, plots/*.png, logs/evaluate.log
```

| File | Contents |
|---|---|
| `metrics_summary.md`, `metrics_summary.csv` | mean ± std Dice and NSD (2 mm), overall and per label |
| `metrics_per_case.csv` | Dice and NSD for every (case, label) |
| `plots/metrics_boxplot.png` | distribution of Dice and NSD |
| `plots/examples.png` | example predictions (mask) and box prompts on test slices |
| `plots/train_loss.png` | training loss per epoch |
| `logs/train_log.csv`, `logs/train_summary.json` | per-epoch loss, best and final loss |
| `logs/evaluate.log` | evaluation settings, library versions and per-case scores |

Large raw predictions belong in `results/predictions/`, which is git-ignored.
