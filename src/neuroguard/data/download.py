"""Download CHB-MIT from PhysioNet (open access, ODC-By 1.0).

Examples
--------
    neuroguard-download --patients chb01 chb02 chb03     # a quick start (~5 GB)
    neuroguard-download                                  # all 24 cases (42.6 GB)
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
from pathlib import Path

from neuroguard.config import add_config_arg, config_from_args

BASE_URL = "https://physionet.org/files/chbmit/1.0.0/"
ALL_PATIENTS = [f"chb{i:02d}" for i in range(1, 25)]


def _fetch(url: str, dest: Path, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=1 << 20)
            tmp.replace(dest)
            return
        except Exception as exc:  # network hiccups are common on 40 GB downloads
            print(f"  retry {attempt}/{retries} for {url}: {exc}", file=sys.stderr)
    raise RuntimeError(f"Failed to download {url}")


def list_records() -> list[str]:
    with urllib.request.urlopen(BASE_URL + "RECORDS", timeout=60) as resp:
        return [line.strip() for line in resp.read().decode().splitlines() if line.strip()]


def download(raw_dir: Path, patients: list[str]) -> None:
    records = [r for r in list_records() if r.split("/")[0] in patients]
    print(f"Downloading {len(records)} EDF files for {len(patients)} cases into {raw_dir}")
    for patient in patients:
        _fetch(f"{BASE_URL}{patient}/{patient}-summary.txt", raw_dir / patient / f"{patient}-summary.txt")
    for i, rec in enumerate(records, 1):
        print(f"[{i}/{len(records)}] {rec}")
        _fetch(BASE_URL + rec, raw_dir / rec)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(parser)
    parser.add_argument("--patients", nargs="*", default=ALL_PATIENTS)
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    download(Path(cfg["paths"]["raw_dir"]), args.patients)


if __name__ == "__main__":
    main()
