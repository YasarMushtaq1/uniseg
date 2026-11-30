import numpy as np
import pytest
import torch

from uniseg import UniSeg, UniSegPredictor, build_model
from uniseg.data import SliceDataset, mask_to_box, prepare_image, scale_boxes
from uniseg.engine import DiceBCELoss, TrainConfig, Trainer
from uniseg.utils.checkpoint import export_inference_weights, save_training_state


@pytest.fixture(scope="module")
def backbone():
    torch.manual_seed(0)
    return build_model("vit_b")


@pytest.fixture
def slice_dir(tmp_path):
    (tmp_path / "imgs").mkdir()
    (tmp_path / "gts").mkdir()
    for i in range(2):
        image = np.random.rand(1024, 1024, 3).astype(np.float32)
        labels = np.zeros((1024, 1024), np.uint8)
        labels[100:300, 200:400] = 1
        labels[600:700, 600:800] = 3
        np.save(tmp_path / "imgs" / f"case-{i:03d}.npy", image)
        np.save(tmp_path / "gts" / f"case-{i:03d}.npy", labels)
    return tmp_path


def test_mask_to_box_without_jitter():
    mask = np.zeros((50, 60), np.uint8)
    mask[10:20, 30:41] = 1
    assert mask_to_box(mask, jitter=0).tolist() == [30, 10, 40, 19]


def test_scale_boxes_maps_to_1024_grid():
    assert scale_boxes([[0, 0, 512, 256]], height=512, width=1024).tolist() == [[0, 0, 512, 512]]


def test_prepare_image_shape_and_range():
    tensor = prepare_image(np.random.randint(0, 255, (300, 200), np.uint8), torch.device("cpu"))
    assert tensor.shape == (1, 3, 1024, 1024)
    assert 0.0 <= tensor.min() and tensor.max() <= 1.0


def test_dataset_item(slice_dir):
    dataset = SliceDataset(slice_dir)
    image, mask, box, name = dataset[0]
    assert image.shape == (3, 1024, 1024) and mask.shape == (1, 1024, 1024)
    assert set(mask.unique().tolist()) == {0, 1}
    assert box.shape == (4,) and name == "case-000.npy"


def test_loss_is_lower_for_correct_prediction():
    target = torch.zeros(1, 1, 8, 8)
    target[..., 2:6, 2:6] = 1
    loss = DiceBCELoss()
    assert loss(target * 20 - 10, target) < loss(-(target * 20 - 10), target)


def test_uniseg_forward_and_frozen_prompt_encoder(backbone):
    model = UniSeg(backbone)
    assert not any(p.requires_grad for p in model.prompt_encoder.parameters())
    with torch.no_grad():
        out = model(torch.rand(1, 3, 1024, 1024), torch.tensor([[100.0, 100.0, 400.0, 400.0]]))
    assert out.shape == (1, 1, 1024, 1024)


def test_predictor_single_and_batch(backbone):
    predictor = UniSegPredictor(backbone, torch.device("cpu"))
    predictor.set_image(np.random.randint(0, 255, (256, 320, 3), np.uint8))
    assert predictor.predict([10, 10, 100, 100]).shape == (256, 320)
    assert predictor.predict([[10, 10, 100, 100], [50, 50, 200, 200]]).shape == (2, 256, 320)


def test_export_roundtrip(backbone, tmp_path):
    model = UniSeg(backbone)
    optimizer = torch.optim.AdamW(model.trainable_parameters())
    # simulate a DDP checkpoint with "module." prefixes
    wrapped = torch.nn.Module()
    wrapped.module = model
    save_training_state(tmp_path / "train.pth", wrapped, optimizer, epoch=0)
    out = export_inference_weights(tmp_path / "train.pth", tmp_path / "infer.pth")
    build_model("vit_b", checkpoint=out)  # loads with strict key matching


@pytest.mark.slow
def test_one_training_epoch(slice_dir, tmp_path):
    cfg = TrainConfig(data_root=str(slice_dir), work_dir=str(tmp_path), backbone_checkpoint=None,
                      num_epochs=1, batch_size=1)
    trainer = Trainer(cfg, device=torch.device("cpu"))
    trainer.fit()
    assert (trainer.output_dir / "uniseg_latest.pth").exists()
    assert (trainer.output_dir / "uniseg_best.pth").exists()
