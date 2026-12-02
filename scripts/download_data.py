"""Download what training and evaluation need. Large files are downloaded, never committed.

    python scripts/download_data.py backbone     # SAM ViT-B weights (~375 MB), the training starting point
    python scripts/download_data.py spleen       # MSD Task09 Spleen CT (~1.5 GB, CC-BY-SA 4.0, no login)
    python scripts/download_data.py checkpoint   # released ViT-B weights (unchanged MedSAM checkpoint, ~375 MB)
    python scripts/download_data.py demo         # 10-case multi-modality sample set from the release (~16 MB)
    python scripts/download_data.py kvasir       # Kvasir-SEG: 1,000 polyp images + masks (~46 MB, Simula)
    python scripts/download_data.py cvc300       # CVC-300 / EndoScene test set: 60 frames (Figshare, ~583 MB archive)
    python scripts/download_data.py all          # everything above except kvasir and cvc300

FLARE22 (the abdominal CT dataset used in the README examples) needs a free registration at
https://flare22.grand-challenge.org/ and has to be downloaded by hand.
"""

import argparse
import hashlib
import shutil
import tarfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from tqdm import tqdm

SAM_VIT_B_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
SAM_VIT_B_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
SPLEEN_URL = "https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar"
# Assets of the v1.0 GitHub release; see README "Model checkpoint and sample data".
RELEASE_URL = "https://github.com/yasarmushtaq1/uniseg/releases/download/v1.0"
CHECKPOINT_URL = f"{RELEASE_URL}/uniseg_vit_b.pth"
CHECKPOINT_SHA256 = "34b34b78c1d18cb8c6bf84cf9c00e135d6d6c965699f3c0e31ef1bc9dcb5be74"
DEMO_URL = f"{RELEASE_URL}/demo_data.zip"
KVASIR_URL = "https://datasets.simula.no/downloads/kvasir-seg.zip"
KVASIR_SHA256 = "03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7"
# Figshare polyp collection (DOI 10.6084/m9.figshare.21221579.v2, CC BY 4.0); holds CVC-300 among others
POLYP_COLLECTION_URL = "https://ndownloader.figshare.com/files/37636550"
POLYP_COLLECTION_SHA256 = "002f6dbe0116e8901ebeeb9e757b8b65f056a86f432393986861f048332357a8"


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
    download(CHECKPOINT_URL, work_dir / "UniSeg" / "uniseg_vit_b.pth", CHECKPOINT_SHA256)


def get_demo(data_dir: Path) -> None:
    """Download the sample set as ``data/demo/{imgs,gts}/<case>.npz`` (used by ``configs/eval_demo.yaml``)."""
    root = data_dir / "demo"
    if (root / "imgs").exists() and (root / "gts").exists():
        print(f"{root} already prepared")
        return
    archive = download(DEMO_URL, data_dir / "raw" / "demo_data.zip")
    with zipfile.ZipFile(archive) as zf:  # extractall drops absolute paths and ".." components
        zf.extractall(data_dir)
    print(f"Demo set ready in {root} ({len(list((root / 'imgs').glob('*.npz')))} cases)")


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


def extract_members(archive: Path, prefix: str, dest: Path) -> int:
    """Extract the archive members under ``prefix`` (e.g. ``"CVC-300/"``) into ``dest``; return the file count."""
    with zipfile.ZipFile(archive) as zf:
        members = [m for m in zf.namelist() if m.startswith(prefix) and not m.endswith("/")]
        members = [m for m in members if "/__MACOSX/" not in m and not Path(m).name.startswith("._")]
        zf.extractall(dest, members)  # extractall drops absolute paths and ".." components
    return len(members)


def get_kvasir(data_dir: Path) -> None:
    """Download Kvasir-SEG as ``data/Kvasir-SEG/{images,masks}/<id>.jpg``."""
    root = data_dir / "Kvasir-SEG"
    if (root / "masks").exists():
        print(f"{root} already prepared")
        return
    archive = download(KVASIR_URL, data_dir / "raw" / "kvasir-seg.zip", KVASIR_SHA256)
    n = extract_members(archive, "Kvasir-SEG/", data_dir)
    print(f"Kvasir-SEG ready in {root} ({n} files)")


def get_cvc300(data_dir: Path) -> None:
    """Download CVC-300 as ``data/CVC-300/{images,masks}/<id>.png`` from the Figshare polyp collection."""
    root = data_dir / "CVC-300"
    if (root / "masks").exists():
        print(f"{root} already prepared")
        return
    archive = download(
        POLYP_COLLECTION_URL, data_dir / "raw" / "polyp_collection.zip", POLYP_COLLECTION_SHA256
    )
    n = extract_members(archive, "CVC-300/", data_dir)
    print(f"CVC-300 ready in {root} ({n} files)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=["backbone", "spleen", "checkpoint", "demo", "kvasir", "cvc300", "all"])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--work-dir", type=Path, default=Path("work_dir"))
    args = p.parse_args()

    if args.what in ("backbone", "all"):
        get_backbone(args.work_dir)
    if args.what in ("spleen", "all"):
        get_spleen(args.data_dir)
    if args.what in ("checkpoint", "all"):
        get_checkpoint(args.work_dir)
    if args.what in ("demo", "all"):
        get_demo(args.data_dir)
    if args.what == "kvasir":
        get_kvasir(args.data_dir)
    if args.what == "cvc300":
        get_cvc300(args.data_dir)


if __name__ == "__main__":
    main()
