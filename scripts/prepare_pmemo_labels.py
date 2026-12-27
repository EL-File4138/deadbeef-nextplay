#!/usr/bin/env python3
"""Create a grouped PMEmo listener-rated VA manifest for local evaluation only."""

import argparse
import csv
import hashlib
from pathlib import Path


def rows_by_id(path: Path, key: str) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    if not rows or key not in rows[0]:
        raise SystemExit(f"{path} requires a {key} column")
    result = {row[key].strip(): row for row in rows}
    if len(result) != len(rows):
        raise SystemExit(f"{path} contains duplicate {key} values")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path, help="PMEmo static_annotations.csv")
    parser.add_argument("metadata", type=Path, help="PMEmo metadata.csv")
    parser.add_argument("audio_root", type=Path, help="PMEmo chorus directory")
    parser.add_argument("output", type=Path, help="Destination Phase 1 label manifest")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", default="nextplay-pmemo-v1")
    args = parser.parse_args()
    if not 0.0 < args.test_fraction < 1.0:
        raise SystemExit("test fraction must be strictly between zero and one")

    annotations = rows_by_id(args.annotations, "musicId")
    metadata = rows_by_id(args.metadata, "musicId")
    required = {"Arousal(mean)", "Valence(mean)"}
    if required - set(next(iter(annotations.values()))):
        raise SystemExit("PMEmo annotations require Arousal(mean),Valence(mean)")
    if "artist" not in next(iter(metadata.values())) or "fileName" not in next(iter(metadata.values())):
        raise SystemExit("PMEmo metadata requires artist,fileName")

    rows = []
    for music_id, annotation in annotations.items():
        item = metadata.get(music_id)
        if item is None:
            raise SystemExit(f"missing PMEmo metadata for {music_id}")
        group = item["artist"].strip()
        if not group:
            raise SystemExit(f"missing PMEmo artist for {music_id}")
        path = args.audio_root / item["fileName"].strip()
        if not path.is_file():
            raise SystemExit(f"missing PMEmo audio for {music_id}: {path}")
        bucket = int.from_bytes(
            hashlib.sha256(f"{args.split_seed}:{group}".encode()).digest()[:8], "big"
        ) / 2**64
        rows.append(
            {
                "path": str(path),
                "group": group,
                "split": "test" if bucket < args.test_fraction else "train",
                "valence": float(annotation["Valence(mean)"]) * 2.0 - 1.0,
                "arousal": float(annotation["Arousal(mean)"]) * 2.0 - 1.0,
            }
        )
    if len(rows) < 3 or not any(row["split"] == "test" for row in rows):
        raise SystemExit("insufficient PMEmo rows for a grouped train/test split")
    with args.output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=["path", "group", "split", "valence", "arousal"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: row["path"]))


if __name__ == "__main__":
    main()
