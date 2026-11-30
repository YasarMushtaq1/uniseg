"""Download what training and evaluation need. Large files are downloaded, never committed.

    python scripts/download_data.py backbone     # SAM ViT-B weights (~375 MB), the training starting point
    python scripts/download_data.py spleen       # MSD Task09 Spleen CT (~1.5 GB, CC-BY-SA 4.0, no login)
    python scripts/download_data.py checkpoint   # trained UniSeg weights from the GitHub release
    python scripts/download_data.py all

FLARE22 (the abdominal CT dataset used in the README examples) needs a free registration at
https://flare22.grand-challenge.org/ and has to be downloaded by hand.
"""

import argparse
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Optional

from tqdm import tqdm

SAM_VIT_B_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_VIT_B_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
SPLEEN_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar"
# Set after the v1.0 release is published; see README "Model checkpoint".
CHECKPOINT_URL = "https://github.com/yasarmushtaq1/uniseg/releases/download/v1.0/uniseg_vit_b.pth"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, dest: Path, expected_sha256: Optional[str] = None) -> Path:
    """Download ``url`` to ``dest`` with a progress bar, skipping it if already present and valid."""
    if dest.exists() and (expected_sha256 is None or sha256(dest) == expected_sha256):
        print(f"{dest} already present")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as f:
        total = int(response.headers.get("Content-Length", 0)) or None
        with tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            while block := response.read(1 << 20):
                f.write(block)
                bar.update(len(block))
    if expected_sha256 and sha256(tmp) != expected_sha256:
        tmp.unlink()
        raise RuntimeError(f"Checksum mismatch for {url}")
    tmp.rename(dest)
    return dest


def get_backbone(work_dir: Path) -> None:
    download(SAM_VIT_B_URL, work_dir / "SAM" / "sam_vit_b_01ec64.pth", SAM_VIT_B_SHA256)


def get_checkpoint(work_dir: Path) -> None:
    download(CHECKPOINT_URL, work_dir / "UniSeg" / "uniseg_vit_b.pth")


def get_spleen(data_dir: Path) -> None:
    """Download MSD Spleen and lay it out as ``data/Spleen/{images,labels}/spleen_N.nii.gz``."""
    root = data_dir / "Spleen"
    if (root / "labels").exists() or (root / "testing").exists():
        print(f"{root} already prepared")
        return
    archive = download(SPLEEN_URL, data_dir / "raw" / "Task09_Spleen.tar")
    with tarfile.open(archive) as tar:
        # the "data" filter blocks path traversal; older Pythons lack it
        extra = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(data_dir / "raw", **extra)
    source = data_dir / "raw" / "Task09_Spleen"
    for src_name, dst_name in (("imagesTr", "images"), ("labelsTr", "labels")):
        (root / dst_name).mkdir(parents=True, exist_ok=True)
        for path in sorted((source / src_name).glob("spleen_*.nii.gz")):  # skips macOS "._" files
            shutil.copy2(path, root / dst_name / path.name)
    print(f"Spleen CT ready in {root} ({len(list((root / 'labels').iterdir()))} labelled cases)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["backbone", "spleen", "checkpoint", "all"])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--work-dir", type=Path, default=Path("work_dir"))
    args = p.parse_args()

    if args.what in ("backbone", "all"):
        get_backbone(args.work_dir)
    if args.what in ("spleen", "all"):
        get_spleen(args.data_dir)
    if args.what in ("checkpoint", "all"):
        get_checkpoint(args.work_dir)


if __name__ == "__main__":
    main()
