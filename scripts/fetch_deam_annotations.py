#!/usr/bin/env python3
"""Explicitly download and verify the DEAM static/dynamic annotation archive."""

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/api/records/11400122/files/DEAM_Annotations.zip/content"
MD5 = "31731747c2a52a3332c17f9dc9a4b1e8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="Destination directory, not the ZIP path")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    output = args.destination / "DEAM_Annotations.zip"
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    with urllib.request.urlopen(URL) as response, output.open("wb") as destination:
        while block := response.read(1024 * 1024):
            destination.write(block)
    actual = hashlib.md5(output.read_bytes()).hexdigest()
    if actual != MD5:
        output.unlink()
        raise SystemExit(f"checksum mismatch: expected {MD5}, got {actual}")
    print(output)


if __name__ == "__main__":
    main()
