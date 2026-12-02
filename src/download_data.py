"""Download the UCI 'Diabetes 130-US Hospitals for Years 1999-2008' dataset.

Source : https://archive.ics.uci.edu/dataset/296
DOI    : https://doi.org/10.24432/C5230J
License: Creative Commons Attribution 4.0 International (CC BY 4.0)

The official zip is used (rather than the ``ucimlrepo`` loader) so that the raw
file keeps its original ``"?"`` missing-value markers and the ``IDS_mapping.csv``
lookup table, both of which the data-quality audit needs.
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
EXPECTED_FILES = ("diabetic_data.csv", "IDS_mapping.csv")
TIMEOUT_SECONDS = 120


def download_zip(url: str = DATA_URL) -> bytes:
    """Return the bytes of the dataset zip archive."""
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def extract_expected(archive: bytes, out_dir: Path = RAW_DIR) -> list[Path]:
    """Extract only the expected CSV files (by base name) into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            if name in EXPECTED_FILES:
                target = out_dir / name
                target.write_bytes(zf.read(member))
                written.append(target)
    missing = set(EXPECTED_FILES) - {p.name for p in written}
    if missing:
        raise FileNotFoundError(f"Archive is missing expected files: {missing}")
    return written


def main() -> None:
    """Download (if needed) and report SHA-256 checksums of the raw files."""
    if all((RAW_DIR / f).exists() for f in EXPECTED_FILES):
        print("Raw files already present; skipping download.")
        paths = [RAW_DIR / f for f in EXPECTED_FILES]
    else:
        print(f"Downloading {DATA_URL}")
        paths = extract_expected(download_zip())
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f"{path.name}: {path.stat().st_size:,} bytes  sha256={digest}")


if __name__ == "__main__":
    main()
