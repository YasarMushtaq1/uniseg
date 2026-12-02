# One-command entry points. Run `make help` for the list.
PYTHON ?= python
TRAIN_CONFIG ?= configs/train_spleen.yaml
EVAL_CONFIG  ?= configs/eval_spleen.yaml
CHECKPOINT   ?= work_dir/UniSeg/uniseg_vit_b.pth
RUN          ?= $(lastword $(sort $(wildcard work_dir/UniSeg-ViT-B-Spleen-*)))

.PHONY: help install install-dev data demo-data polyp-data evaluate-kvasir evaluate-cvc300 backbone checkpoint train export evaluate evaluate-demo summarize demo release-assets test test-all lint format clean

help:  ## Show this help
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

install:  ## Install the package and its runtime dependencies
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e . --no-deps

install-dev: install  ## Also install test, lint and pre-commit tools
	$(PYTHON) -m pip install -e ".[dev]"
	pre-commit install

data: data/npy/Spleen data/npy/Spleen_test  ## Download MSD Spleen CT, split it and preprocess it

data/Spleen/testing:
	$(PYTHON) scripts/download_data.py spleen
	$(PYTHON) scripts/split_dataset.py data/Spleen --image-suffix .nii.gz --label-suffix .nii.gz --seed 2023

data/npy/Spleen: data/Spleen/testing
	$(PYTHON) scripts/preprocess_volumes.py --images data/Spleen/images --labels data/Spleen/labels \
		--output data/npy/Spleen --modality CT --image-suffix .nii.gz --label-suffix .nii.gz

data/npy/Spleen_test: data/Spleen/testing
	$(PYTHON) scripts/preprocess_volumes.py --images data/Spleen/testing/images --labels data/Spleen/testing/labels \
		--output data/npy/Spleen_test --modality CT --image-suffix .nii.gz --label-suffix .nii.gz

demo-data:  ## Download the 10-case sample set (2D + CT/MR) from the GitHub release
	$(PYTHON) scripts/download_data.py demo

polyp-data: data/npy/Kvasir data/npy/CVC300  ## Download and preprocess Kvasir-SEG and CVC-300 (polyps)

data/npy/Kvasir:
	$(PYTHON) scripts/download_data.py kvasir
	$(PYTHON) scripts/preprocess_images.py --images data/Kvasir-SEG/images --labels data/Kvasir-SEG/masks \
		--output data/npy/Kvasir --image-suffix .jpg --label-suffix .jpg --binarize

data/npy/CVC300:
	$(PYTHON) scripts/download_data.py cvc300
	$(PYTHON) scripts/preprocess_images.py --images data/CVC-300/images --labels data/CVC-300/masks \
		--output data/npy/CVC300 --binarize

backbone:  ## Download the pretrained SAM ViT-B backbone
	$(PYTHON) scripts/download_data.py backbone

checkpoint:  ## Download the released ViT-B weights (unchanged MedSAM checkpoint)
	$(PYTHON) scripts/download_data.py checkpoint

train: data backbone  ## Train with $(TRAIN_CONFIG)
	$(PYTHON) scripts/train.py --config $(TRAIN_CONFIG)

export:  ## Export the newest run's best checkpoint to $(CHECKPOINT)
	$(PYTHON) scripts/export_weights.py $(RUN)/uniseg_best.pth $(CHECKPOINT)

evaluate: data  ## Evaluate $(CHECKPOINT) with $(EVAL_CONFIG); writes results/
	$(PYTHON) scripts/evaluate.py --config $(EVAL_CONFIG) --checkpoint $(CHECKPOINT)

evaluate-demo:  ## Evaluate $(CHECKPOINT) on the sample set; writes results/ (as committed)
	$(PYTHON) scripts/evaluate.py --config configs/eval_demo.yaml --checkpoint $(CHECKPOINT)

evaluate-kvasir: data/npy/Kvasir  ## Evaluate $(CHECKPOINT) on Kvasir-SEG; writes results/kvasir/
	$(PYTHON) scripts/evaluate.py --config configs/eval_kvasir.yaml --checkpoint $(CHECKPOINT)

evaluate-cvc300: data/npy/CVC300  ## Evaluate $(CHECKPOINT) on CVC-300; writes results/cvc300/
	$(PYTHON) scripts/evaluate.py --config configs/eval_cvc300.yaml --checkpoint $(CHECKPOINT)

summarize:  ## Rebuild results/logs + loss plot from the newest run's training checkpoint
	$(PYTHON) scripts/summarize_training.py $(RUN)/uniseg_latest.pth --output results

demo:  ## Segment the demo image
	$(PYTHON) scripts/infer.py -i assets/img_demo.png --box 95 255 190 350 -c $(CHECKPOINT)

release-assets:  ## Build dist/ with the checkpoint, demo_data.zip and SHA256SUMS for the GitHub release
	mkdir -p dist
	cp -L $(CHECKPOINT) dist/uniseg_vit_b.pth
	rm -f dist/demo_data.zip && cd data && zip -rqX ../dist/demo_data.zip demo/imgs demo/gts -x '*.DS_Store'
	cd dist && shasum -a 256 uniseg_vit_b.pth demo_data.zip > SHA256SUMS

test:  ## Fast unit tests
	$(PYTHON) -m pytest -m "not slow"

test-all:  ## All tests, including one tiny CPU training epoch
	$(PYTHON) -m pytest

lint:  ## Check style
	ruff check .
	ruff format --check .

format:  ## Auto-format and fix lint issues
	ruff format .
	ruff check --fix .

clean:  ## Remove caches and outputs (keeps data/ and work_dir/)
	rm -rf .pytest_cache .ruff_cache outputs build *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
