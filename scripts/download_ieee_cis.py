"""Download the IEEE-CIS competition archive with Kaggle CLI and safely extract its CSVs."""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED = {
    "train_transaction.csv",
    "train_identity.csv",
    "test_transaction.csv",
    "test_identity.csv",
}


def main() -> None:
    api_token = os.getenv("KAGGLE_API_TOKEN")
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")
    if not api_token and not (username and key):
        raise RuntimeError("Configure KAGGLE_API_TOKEN, or both legacy secrets KAGGLE_USERNAME and KAGGLE_KEY")

    root = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "ieee-cis"
    data_dir = Path(os.environ.get("DATA_DIR", root / "data"))
    root.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["kaggle", "competitions", "download", "-c", "ieee-fraud-detection", "-p", str(root)],
        check=True,
    )

    archives = sorted(root.glob("*.zip"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not archives:
        raise FileNotFoundError("Kaggle CLI completed without producing a ZIP archive")

    archive = archives[0]
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        missing = EXPECTED - names
        if missing:
            raise RuntimeError(f"Kaggle archive is missing required files: {sorted(missing)}")
        for name in sorted(EXPECTED):
            info = zipped.getinfo(name)
            if info.file_size <= 0:
                raise RuntimeError(f"Archive member is empty: {name}")
            target = data_dir / name
            with zipped.open(name) as source, target.open("wb") as destination:
                while chunk := source.read(8 * 1024 * 1024):
                    destination.write(chunk)
            if target.stat().st_size != info.file_size:
                raise RuntimeError(f"Extracted size mismatch for {name}")
            print(f"Extracted {name}: {info.file_size:,} bytes")

    print("Kaggle acquisition and archive integrity checks passed.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"DATA_ACQUISITION_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
