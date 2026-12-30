"""Fetch only the 20-subject Sleep-EDF cohort and verify each file."""

import hashlib
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/sleep-edfx/1.0.0/"
ROOT = Path("data/edf")


def get(entry):
    digest, relative = entry
    dest = ROOT / Path(relative).name
    for attempt in range(3):
        try:
            if (
                dest.exists()
                and hashlib.sha256(dest.read_bytes()).hexdigest() == digest
            ):
                return
            with urllib.request.urlopen(BASE + relative, timeout=100) as response:
                blob = response.read()
            if hashlib.sha256(blob).hexdigest() != digest:
                raise ValueError(f"Checksum mismatch: {len(blob)} bytes")
            dest.write_bytes(blob)
            print("verified", dest.name, flush=True)
            return
        except (OSError, ValueError) as error:
            print(relative, error, flush=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(BASE + "SHA256SUMS.txt", timeout=40) as response:
        entries = [
            line.decode().split() for line in response if b"sleep-cassette/SC4" in line
        ]
    cohort = sorted(
        (h, p)
        for h, p in entries
        if re.fullmatch(r"sleep-cassette/SC4[01]\d\w+-(PSG|Hypnogram)\.edf", p)
    )
    if len(cohort) != 78:
        raise ValueError(f"Expected 39 pairs, got {len(cohort)} files")
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(get, cohort))
