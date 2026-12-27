#!/usr/bin/env python3
"""Stream NextPlay MER descriptor sequences from SQLite into a long-format CSV.

Each `descriptor_sequences` row stores one analysis-window sequence as
frame-major little-endian f32 (`f32le`) in its `data` blob. The exporter
expands every blob, one row per (frame, dimension) pair, without materializing
the whole table:

- `timestamp_seconds` = `window_start_seconds + offset_seconds + frame * hop_seconds`
- `dimension_index` is the column within the fixed-dimension vector
- `value` is the raw float

Timing axes come straight from the stored columns; nothing is recalculated.
The tempogram and modulation-DFT sequences are window-level vectors (a single
"frame" whose `hop_seconds` equals the window duration), so each emits exactly
`dimensions` rows at one timestamp. These are inspection exports, not model
training claims.

With the optional pilot `--concepts PATH` flag a companion window-concept CSV
(the saved v1.3 contract scalars) is written next to the sequence export. No
model is retrained by this script.
"""

import argparse
import csv
import sqlite3
import struct
import sys

SEQUENCE_QUERY = """
    SELECT track_path, window_start_seconds, name, method, hop_seconds,
           offset_seconds, dimensions, dtype, data
    FROM descriptor_sequences
    ORDER BY track_path, window_start_seconds, name
"""

CONCEPTS_QUERY = """
    SELECT track_path, window_start_seconds, name, value, measurement_quality, method
    FROM concepts
    ORDER BY track_path, window_start_seconds, name
"""


def iter_sequence_rows(connection: sqlite3.Connection):
    """Yield (timestamp, dimension_index, value, metadata) per stored float."""
    cursor = connection.execute(SEQUENCE_QUERY)
    while True:
        batch = cursor.fetchmany(64)
        if not batch:
            return
        for (track_path, window_start, name, method, hop, offset, dimensions,
             dtype, blob) in batch:
            if dtype != "f32le":
                raise ValueError(
                    f"{track_path}@{window_start} {name}: unsupported dtype {dtype!r}"
                )
            if len(blob) % 4 != 0 or len(blob) // 4 % dimensions != 0:
                raise ValueError(
                    f"{track_path}@{window_start} {name}: blob of {len(blob)} bytes "
                    f"is not a multiple of {dimensions} 4-byte floats"
                )
            frames = len(blob) // (4 * dimensions)
            floats = struct.unpack(f"<{len(blob) // 4}f", blob)
            for frame in range(frames):
                timestamp = window_start + offset + frame * hop
                base = frame * dimensions
                for dimension in range(dimensions):
                    yield (track_path, window_start, name, method, hop, offset,
                           dimensions, timestamp, dimension, floats[base + dimension])


def export_sequences(database: str, output: str) -> int:
    with sqlite3.connect(database) as connection, open(
        output, "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "track_path", "window_start_seconds", "name", "method",
            "hop_seconds", "offset_seconds", "dimensions",
            "timestamp_seconds", "dimension_index", "value",
        ])
        rows = 0
        for row in iter_sequence_rows(connection):
            writer.writerow(row)
            rows += 1
    return rows


def export_concepts(database: str, output: str) -> int:
    with sqlite3.connect(database) as connection, open(
        output, "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "track_path", "window_start_seconds", "concept", "value",
            "measurement_quality", "method",
        ])
        rows = 0
        for row in connection.execute(CONCEPTS_QUERY):
            writer.writerow(row)
            rows += 1
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", help="Path to the NextPlay MER SQLite catalog")
    parser.add_argument("output", help="Destination CSV path for sequence rows")
    parser.add_argument(
        "--concepts",
        metavar="PATH",
        help="Optionally also write a companion window-concept CSV (pilot tooling)",
    )
    args = parser.parse_args(argv)
    try:
        count = export_sequences(args.database, args.output)
        if args.concepts:
            count += export_concepts(args.database, args.concepts)
    except (sqlite3.Error, ValueError) as error:
        print(f"export_sequences: {error}", file=sys.stderr)
        return 1
    print(f"wrote {count} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
