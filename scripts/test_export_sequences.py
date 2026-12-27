import csv
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path

from export_sequences import export_concepts, export_sequences, main

SCHEMA = """
CREATE TABLE tracks (
    path TEXT PRIMARY KEY NOT NULL,
    id TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    feature_version TEXT NOT NULL,
    duration_seconds REAL NOT NULL
);
CREATE TABLE windows (
    track_path TEXT NOT NULL REFERENCES tracks(path) ON DELETE CASCADE,
    start_seconds REAL NOT NULL,
    duration_seconds REAL NOT NULL,
    PRIMARY KEY (track_path, start_seconds)
);
CREATE TABLE concepts (
    track_path TEXT NOT NULL,
    window_start_seconds REAL NOT NULL,
    name TEXT NOT NULL,
    value REAL,
    measurement_quality REAL NOT NULL,
    method TEXT NOT NULL,
    PRIMARY KEY (track_path, window_start_seconds, name),
    FOREIGN KEY (track_path, window_start_seconds)
      REFERENCES windows(track_path, start_seconds) ON DELETE CASCADE
);
CREATE TABLE descriptor_sequences (
    track_path TEXT NOT NULL,
    window_start_seconds REAL NOT NULL,
    name TEXT NOT NULL,
    method TEXT NOT NULL,
    hop_seconds REAL NOT NULL,
    offset_seconds REAL NOT NULL,
    dimensions INTEGER NOT NULL CHECK(dimensions > 0),
    dtype TEXT NOT NULL,
    data BLOB NOT NULL,
    PRIMARY KEY (track_path, window_start_seconds, name),
    FOREIGN KEY (track_path, window_start_seconds)
      REFERENCES windows(track_path, start_seconds) ON DELETE CASCADE
);
"""

def f32le(values):
    return struct.pack(f"<{len(values)}f", *values)


class ExportSequenceTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.database = str(Path(self.root.name) / "catalog.sqlite")
        with sqlite3.connect(self.database) as connection:
            connection.executescript(SCHEMA)
            connection.execute(
                "INSERT INTO tracks VALUES ('a.flac', 'id-a', 'fp-a', 'explicit-v1.3', 60.0)"
            )
            connection.execute(
                "INSERT INTO windows VALUES ('a.flac', 30.0, 30.0)"
            )

    def tearDown(self):
        self.root.cleanup()

    def insert_sequence(self, name, hop, offset, dimensions, blob, method="m-v1"):
        with sqlite3.connect(self.database) as connection:
            connection.execute(
                "INSERT INTO descriptor_sequences VALUES ('a.flac', 30.0, ?, ?, ?, ?, ?, 'f32le', ?)",
                (name, method, hop, offset, dimensions, blob),
            )

    def test_frame_major_blob_expands_to_timestamps_and_dimensions(self):
        # Two frames of three dimensions, frame-major.
        self.insert_sequence("mfcc", 512 / 48_000, 0.0, 3, f32le([1, 2, 3, 4, 5, 6]))
        output = Path(self.root.name) / "sequences.csv"
        self.assertEqual(export_sequences(self.database, str(output)), 6)
        with open(output, newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["timestamp_seconds"], str(30.0 + 0.0))
        self.assertEqual(rows[3]["timestamp_seconds"], f"{30.0 + 512 / 48_000!r}")
        self.assertEqual([row["dimension_index"] for row in rows[:3]], ["0", "1", "2"])
        self.assertEqual([row["value"] for row in rows[:3]], ["1.0", "2.0", "3.0"])
        self.assertEqual(rows[0]["name"], "mfcc")
        self.assertEqual(rows[0]["method"], "m-v1")

    def test_recurrence_offset_shifts_timestamps(self):
        self.insert_sequence("recurrence_novelty", 1.0, 4.0, 1, f32le([0.25, 0.5]))
        output = Path(self.root.name) / "sequences.csv"
        export_sequences(self.database, str(output))
        with open(output, newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["timestamp_seconds"] for row in rows], ["34.0", "35.0"])

    def test_window_level_vector_emits_one_timestamp(self):
        self.insert_sequence("tempogram", 30.0, 0.0, 4, f32le([0.1, 0.2, 0.3, 0.4]))
        output = Path(self.root.name) / "sequences.csv"
        export_sequences(self.database, str(output))
        with open(output, newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["timestamp_seconds"] for row in rows}, {"30.0"})

    def test_empty_blob_emits_no_rows(self):
        self.insert_sequence("chroma", 8192 / 48_000, 0.0, 12, b"")
        output = Path(self.root.name) / "sequences.csv"
        self.assertEqual(export_sequences(self.database, str(output)), 0)

    def test_truncated_blob_is_rejected(self):
        self.insert_sequence("mfcc", 0.01, 0.0, 3, f32le([1.0, 2.0]))
        output = Path(self.root.name) / "sequences.csv"
        with self.assertRaises(ValueError):
            export_sequences(self.database, str(output))

    def test_unsupported_dtype_is_rejected(self):
        with sqlite3.connect(self.database) as connection:
            connection.execute(
                "INSERT INTO descriptor_sequences VALUES ('a.flac', 30.0, 'x', 'm', 1.0, 0.0, 1, 'f64le', ?)",
                (f32le([1.0]),),
            )
        output = Path(self.root.name) / "sequences.csv"
        with self.assertRaises(ValueError):
            export_sequences(self.database, str(output))

    def test_concepts_companion_export(self):
        with sqlite3.connect(self.database) as connection:
            connection.execute(
                "INSERT INTO concepts VALUES ('a.flac', 30.0, 'ioi_mean_seconds', 0.5, 0.9, 'onset-peak-ioi-v1')"
            )
        output = Path(self.root.name) / "concepts.csv"
        self.assertEqual(export_concepts(self.database, str(output)), 1)
        with open(output, newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(rows[0]["concept"], "ioi_mean_seconds")
        self.assertEqual(rows[0]["value"], "0.5")

    def test_main_reports_row_count(self):
        self.insert_sequence("onset_envelope", 512 / 48_000, 0.0, 1, f32le([0.0, 1.0]))
        output = Path(self.root.name) / "sequences.csv"
        code = main([self.database, str(output)])
        self.assertEqual(code, 0)
        with open(output, newline="", encoding="utf-8") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 2)

    def test_main_reports_database_error_as_failure(self):
        code = main([str(Path(self.root.name) / "missing.sqlite"),
                     str(Path(self.root.name) / "out.csv")])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
