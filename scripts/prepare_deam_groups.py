#!/usr/bin/env python3
"""Extract an artist-disjoint DEAM group map from the official metadata CSVs."""

import argparse
import csv
from pathlib import Path


def names(row):
    return {name.strip().lower(): name for name in row if name is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", nargs="+", type=Path, help="Official DEAM metadata CSV files")
    parser.add_argument("output", type=Path, help="Destination song_id,group CSV")
    args = parser.parse_args()

    groups = {}
    for metadata_path in args.metadata:
        with metadata_path.open(newline="", encoding="utf-8-sig") as source:
            rows = list(csv.DictReader(source))
        if not rows:
            raise SystemExit(f"metadata CSV is empty: {metadata_path}")
        headers = names(rows[0])
        song_column = headers.get("song_id") or headers.get("id")
        artist_column = headers.get("artist")
        if song_column is None or artist_column is None:
            raise SystemExit(f"metadata CSV requires song_id/id and artist columns: {metadata_path}")
        for row in rows:
            song_id = row[song_column].strip()
            artist = row[artist_column].strip()
            if not song_id or not artist:
                raise SystemExit(f"missing song ID or artist in {metadata_path}")
            previous = groups.setdefault(song_id, artist)
            if previous != artist:
                raise SystemExit(f"conflicting artists for DEAM song {song_id}")

    with args.output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=["song_id", "group"])
        writer.writeheader()
        writer.writerows(
            {"song_id": song_id, "group": groups[song_id]}
            for song_id in sorted(groups, key=int)
        )


if __name__ == "__main__":
    main()
