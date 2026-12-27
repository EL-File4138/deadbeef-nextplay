#!/usr/bin/env python3
"""Convert DEAM static annotations into a grouped Phase 1 population manifest.

Each DEAM static annotation CSV must expose song_id, valence_mean, and
arousal_mean. The required group CSV has song_id,group, where group is an
artist or recording identity. Output paths are constructed from audio_root and
audio_pattern, and must correspond exactly to paths scanned by NextPlay.
"""

import argparse
import csv
import hashlib
from pathlib import Path


def columns(row):
    return {name.strip().lower(): name for name in row}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", nargs="+", type=Path, help="DEAM static annotation CSV files")
    parser.add_argument("groups", type=Path, help="CSV with song_id,group")
    parser.add_argument("audio_root", type=Path, help="Root containing the separately obtained audio")
    parser.add_argument("output", type=Path, help="Destination NextPlay label manifest")
    parser.add_argument("--audio-pattern", default="{song_id}.mp3")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", default="nextplay-deam-v1")
    args = parser.parse_args()
    if not 0.0 < args.test_fraction < 1.0:
        raise SystemExit("test fraction must be strictly between zero and one")

    with args.groups.open(newline="", encoding="utf-8") as source:
        group_rows = list(csv.DictReader(source))
    if not group_rows or {"song_id", "group"} - set(group_rows[0]):
        raise SystemExit("group CSV requires song_id,group columns")
    groups = {row["song_id"].strip(): row["group"].strip() for row in group_rows}
    if len(groups) != len(group_rows) or any(not group for group in groups.values()):
        raise SystemExit("group CSV must contain one non-empty group per song_id")

    annotations = []
    for annotation_path in args.annotations:
        with annotation_path.open(newline="", encoding="utf-8") as source:
            shard = list(csv.DictReader(source))
        if not shard:
            raise SystemExit(f"annotation CSV is empty: {annotation_path}")
        annotations.extend(shard)
    if not annotations:
        raise SystemExit("annotation CSV is empty")
    rows = []
    seen_song_ids = set()
    for annotation in annotations:
        names = columns(annotation)
        required = {"song_id", "valence_mean", "arousal_mean"}
        if required - set(names):
            raise SystemExit("annotation CSV requires song_id,valence_mean,arousal_mean columns")
        song_id = annotation[names["song_id"]].strip()
        if song_id in seen_song_ids:
            raise SystemExit(f"duplicate annotation for DEAM song {song_id}")
        seen_song_ids.add(song_id)
        if song_id not in groups:
            continue
        path = args.audio_root / args.audio_pattern.format(song_id=song_id)
        if not path.is_file():
            raise SystemExit(f"missing audio for DEAM song {song_id}: {path}")
        # DEAM static ratings use a 1-9 scale; map its neutral midpoint to zero.
        valence = (float(annotation[names["valence_mean"]]) - 5.0) / 4.0
        arousal = (float(annotation[names["arousal_mean"]]) - 5.0) / 4.0
        bucket = int.from_bytes(
            hashlib.sha256(f"{args.split_seed}:{groups[song_id]}".encode()).digest()[:8], "big"
        ) / 2**64
        rows.append(
            {
                "path": str(path),
                "group": groups[song_id],
                "split": "test" if bucket < args.test_fraction else "train",
                "valence": valence,
                "arousal": arousal,
            }
        )
    if len(rows) < 3 or not any(row["split"] == "test" for row in rows):
        raise SystemExit("insufficient mapped rows for a grouped train/test split")
    with args.output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=["path", "group", "split", "valence", "arousal"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["path"]))


if __name__ == "__main__":
    main()
