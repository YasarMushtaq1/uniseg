"""Unit tests for utilities that do not need the full network: seeding, configs, metrics, preprocessing."""

import json
import random

import numpy as np
import pytest
import torch

from uniseg.data.preprocessing import (
    binarize_mask,
    clean_label_volume,
    min_max_normalize,
    normalize_mr,
    resize_mask,
    to_rgb,
    window_ct,
)
from uniseg.evaluation import LabelResult, dice_score, evaluate_case, nsd_score, segment_volume, summarize
from uniseg.utils.config import load_config
from uniseg.utils.seed import set_seed


# --------------------------------------------------------------------------- seeding
def _draw():
    return random.random(), np.random.rand(), torch.rand(1).item()


def test_set_seed_makes_all_generators_repeatable():
    set_seed(123)
    first = _draw()
    set_seed(123)
    assert _draw() == first
    set_seed(124)
    assert _draw() != first


# --------------------------------------------------------------------------- configs
def test_load_config_yaml_and_kebab_keys(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("num-epochs: 3\nlr: 1.0e-4\n")
    assert load_config(path) == {"num_epochs": 3, "lr": 1e-4}


def test_load_config_json(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"batch_size": 4}))
    assert load_config(path) == {"batch_size": 4}


def test_load_config_rejects_unknown_format(tmp_path):
    path = tmp_path / "c.txt"
    path.write_text("x")
    with pytest.raises(ValueError):
        load_config(path)


def test_shipped_configs_only_use_known_fields():
    from pathlib import Path

    from uniseg.engine import TrainConfig

    fields = set(TrainConfig.__dataclass_fields__)
    for path in Path(__file__).parents[1].joinpath("configs").glob("train_*.yaml"):
        assert set(load_config(path)) <= fields, path.name


# --------------------------------------------------------------------------- metrics
def test_dice_perfect_disjoint_and_empty():
    a = np.zeros((10, 10), np.uint8)
    a[2:6, 2:6] = 1
    b = np.zeros_like(a)
    b[6:9, 6:9] = 1
    assert dice_score(a, a) == 1.0
    assert dice_score(a, b) == 0.0
    assert dice_score(np.zeros_like(a), np.zeros_like(a)) == 1.0


def test_dice_half_overlap():
    a = np.zeros((4, 4), np.uint8)
    a[:, :2] = 1  # 8 px
    b = np.zeros_like(a)
    b[:, 1:3] = 1  # 8 px, 4 shared
    assert dice_score(a, b) == pytest.approx(0.5)


def test_nsd_perfect_and_missing():
    gt = np.zeros((6, 20, 20), np.uint8)
    gt[1:5, 5:15, 5:15] = 1
    spacing = (2.0, 1.0, 1.0)
    assert nsd_score(gt, gt, spacing) == pytest.approx(1.0)
    assert nsd_score(gt, np.zeros_like(gt), spacing) == 0.0


def test_nsd_tolerates_small_shift():
    gt = np.zeros((6, 30, 30), np.uint8)
    gt[1:5, 5:20, 5:20] = 1
    shifted = np.roll(gt, 1, axis=2)  # 1 mm shift
    assert nsd_score(gt, shifted, (1.0, 1.0, 1.0), tolerance_mm=2.0) == pytest.approx(1.0)
    assert nsd_score(gt, shifted, (1.0, 1.0, 1.0), tolerance_mm=0.0) < 1.0


def test_segment_volume_prompts_only_foreground_slices():
    gt = np.zeros((4, 8, 8), np.uint8)
    gt[1, 2:5, 2:5] = 1
    gt[2, 3:6, 3:6] = 1
    calls = []

    def fake_segment(image2d, box):
        calls.append(box.tolist())
        mask = np.zeros(image2d.shape, np.uint8)
        x0, y0, x1, y1 = (int(v) for v in box)
        mask[y0 : y1 + 1, x0 : x1 + 1] = 1
        return mask

    pred = segment_volume(np.zeros_like(gt, float), gt, fake_segment)
    assert calls == [[2, 2, 4, 4], [3, 3, 5, 5]]
    assert dice_score(gt, pred) == 1.0  # boxes equal the squares


def test_evaluate_case_with_oracle(tmp_path):
    labels = np.zeros((3, 16, 16), np.uint8)
    labels[0:2, 2:6, 2:6] = 1
    labels[1:3, 9:14, 9:14] = 2
    path = tmp_path / "case.npz"
    np.savez(path, imgs=np.zeros_like(labels, float), gts=labels, spacing=(1.0, 1.0, 2.0))

    def oracle(image2d, box):  # perfect segmenter for axis-aligned squares
        mask = np.zeros(image2d.shape, np.uint8)
        x0, y0, x1, y1 = (int(v) for v in box)
        mask[y0 : y1 + 1, x0 : x1 + 1] = 1
        return mask

    results = evaluate_case(path, oracle)
    assert [(r.label, r.dice, r.nsd) for r in results] == [(1, 1.0, 1.0), (2, 1.0, 1.0)]


def test_summarize_groups_by_label():
    results = [LabelResult("a", 1, 1.0, 0.8), LabelResult("b", 1, 0.5, 0.6), LabelResult("a", 2, 0.9, 0.9)]
    summary = summarize(results)
    assert summary["all"]["n"] == 3
    assert summary["label_1"]["dice_mean"] == pytest.approx(0.75)
    assert summary["label_2"]["nsd_mean"] == pytest.approx(0.9)


# --------------------------------------------------------------------------- preprocessing
def test_to_rgb_handles_grey_and_rgba():
    assert to_rgb(np.zeros((5, 6))).shape == (5, 6, 3)
    assert to_rgb(np.zeros((5, 6, 4))).shape == (5, 6, 3)


def test_min_max_normalize_range_and_constant_input():
    out = min_max_normalize(np.array([2.0, 4.0, 6.0]))
    assert out.tolist() == [0.0, 0.5, 1.0]
    assert np.all(min_max_normalize(np.full(3, 7.0)) == 0.0)


def test_window_ct_maps_window_to_0_255():
    hu = np.array([-1000.0, -160.0, 40.0, 240.0, 2000.0])  # level 40, width 400
    out = window_ct(hu)
    assert out.min() == 0 and out.max() == 255
    assert out[0] == out[1] == 0 and out[3] == out[4] == 255


def test_normalize_mr_clips_outliers():
    volume = np.concatenate([np.linspace(0, 100, 1000), [1e6]])
    out = normalize_mr(volume)
    assert out.max() <= 255 and out.min() >= 0


def test_resize_mask_keeps_label_values():
    mask = np.zeros((10, 10), np.uint8)
    mask[:5] = 3
    out = resize_mask(mask, size=40)
    assert out.shape == (40, 40) and set(np.unique(out)) == {0, 3}


def test_clean_label_volume_removes_ids_and_small_objects():
    labels = np.zeros((4, 50, 50), np.uint8)
    labels[:, 5:30, 5:30] = 1  # large, kept
    labels[0, 40:42, 40:42] = 2  # tiny, dropped
    labels[:, 35:45, 5:15] = 5  # removed by id
    out = clean_label_volume(labels, remove_ids=[5], min_voxels_3d=100, min_pixels_2d=10)
    assert set(np.unique(out)) == {0, 1}


def test_summarize_groups_by_case():
    results = [LabelResult("a", 1, 1.0, 0.8), LabelResult("a", 2, 0.5, 0.6), LabelResult("b", 1, 0.9, 0.9)]
    summary = summarize(results, group_by="case")
    assert set(summary) == {"all", "a", "b"}
    assert summary["a"]["dice_mean"] == pytest.approx(0.75)


def test_nsd_2d_boundary_tolerance():
    a = np.zeros((30, 30), bool)
    a[5:20, 5:20] = True
    assert nsd_score(a, a, (1.0, 1.0)) == 1.0
    assert nsd_score(a, np.roll(a, 1, axis=1), (1.0, 1.0), tolerance_mm=2.0) == 1.0
    assert nsd_score(a, np.roll(a, 4, axis=1), (1.0, 1.0), tolerance_mm=2.0) < 1.0


def test_binarize_mask_handles_jpeg_noise_and_rgb():
    grey = np.array([[0, 8], [246, 255]], dtype=np.uint8)  # Kvasir-SEG JPEG levels
    assert binarize_mask(grey).tolist() == [[0, 0], [1, 1]]
    rgb = np.stack([grey, grey, grey], axis=-1)
    out = binarize_mask(rgb)
    assert out.dtype == np.uint8 and out.shape == (2, 2) and out.tolist() == [[0, 0], [1, 1]]
