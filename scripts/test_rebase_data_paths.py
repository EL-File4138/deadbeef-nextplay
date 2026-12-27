import sqlite3
import tempfile
import unittest
from pathlib import Path

from rebase_data_paths import rebase_sqlite


class RebaseTest(unittest.TestCase):
    def test_sequences_and_standalone_items(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.sqlite"
            with sqlite3.connect(path) as db:
                db.executescript("""
                    CREATE TABLE windows(track_path TEXT PRIMARY KEY);
                    CREATE TABLE descriptor_sequences(track_path TEXT REFERENCES windows(track_path));
                    CREATE TABLE items(path TEXT);
                    INSERT INTO windows VALUES('/old/song');
                    INSERT INTO descriptor_sequences VALUES('/old/song');
                    INSERT INTO items VALUES('/old/song');
                """)
                self.assertEqual(
                    sum(rebase_sqlite(path, "/old/", "/new/", False).values()), 3
                )
                self.assertEqual(
                    db.execute("SELECT path FROM items").fetchone()[0], "/old/song"
                )
                rebase_sqlite(path, "/old/", "/new/", True)
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    db.execute("SELECT path FROM items").fetchone()[0], "/new/song"
                )
