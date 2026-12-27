#!/usr/bin/env python3
"""Transactionally rebase absolute paths in a NextPlay SQLite catalog or CSV.

Run dry by default after relocating `datasets/`; pass --write only after checking
the reported count. SQLite catalogs update tracks and all known dependent paths
in one transaction. CSV files require a `path` column and are atomically replaced.
"""

import argparse
import csv
import os
import sqlite3
import tempfile
from pathlib import Path


def normalized_prefix(value: str) -> str:
    return value.rstrip("/") + "/"


def sqlite_columns(connection, table):
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def rebase_sqlite(path, old, new, write):
    known_columns = {
        "tracks": ("path", "duplicate_of"),
        "windows": ("track_path",),
        "descriptor_sequences": ("track_path",),
        "track_summaries": ("track_path",),
        "population_predictions": ("track_path",),
        "items": ("path",),
        "concepts": ("track_path",),
        "recording_fingerprints": ("track_path",),
        "embeddings": ("track_path",),
    }
    with sqlite3.connect(
        path if write else Path(path).resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        targets = [
            (table, column)
            for table, columns in known_columns.items()
            if table in tables
            for column in columns
            if column in sqlite_columns(connection, table)
        ]
        counts = {
            f"{table}.{column}": connection.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {column} LIKE ?", (old + "%",)
            ).fetchone()[0]
            for table, column in targets
        }
        if not write:
            return counts
        path_conflicts = (
            "tracks" in tables
            and connection.execute(
                "SELECT COUNT(*) FROM tracks WHERE path LIKE ?", (new + "%",)
            ).fetchone()[0]
        )
        if path_conflicts:
            raise SystemExit(
                "catalog already contains paths under the destination prefix"
            )
        connection.execute("PRAGMA foreign_keys = OFF")
        try:
            connection.execute("BEGIN IMMEDIATE")
            for table, column in targets:
                connection.execute(
                    f"UPDATE {table} SET {column} = ? || substr({column}, length(?) + 1) "
                    f"WHERE {column} LIKE ?",
                    (new, old, old + "%"),
                )
            if connection.execute("PRAGMA foreign_key_check").fetchone():
                raise SystemExit("rebased catalog has foreign key violations")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.execute("PRAGMA foreign_keys = ON")
        return counts


def rebase_csv(path, old, new, write):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames or "path" not in reader.fieldnames:
            raise SystemExit("CSV input requires a path column")
        rows = list(reader)
        fields = reader.fieldnames
    count = sum(row["path"].startswith(old) for row in rows)
    if not write:
        return {"path": count}
    with tempfile.NamedTemporaryFile(
        "w", newline="", encoding="utf-8", dir=path.parent, delete=False
    ) as temporary:
        writer = csv.DictWriter(temporary, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            if row["path"].startswith(old):
                row["path"] = new + row["path"][len(old) :]
            writer.writerow(row)
    os.replace(temporary.name, path)
    return {"path": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input", type=Path, help="SQLite catalog or CSV manifest/export"
    )
    parser.add_argument("old_prefix", help="Current absolute data-root path")
    parser.add_argument("new_prefix", help="Replacement absolute data-root path")
    parser.add_argument(
        "--write", action="store_true", help="Apply the rebasing operation"
    )
    args = parser.parse_args()
    old, new = normalized_prefix(args.old_prefix), normalized_prefix(args.new_prefix)
    if old == new:
        raise SystemExit("old and new prefixes must differ")
    if not args.input.is_file():
        raise SystemExit(f"input does not exist: {args.input}")
    if args.input.suffix == ".sqlite":
        counts = rebase_sqlite(args.input, old, new, args.write)
    elif args.input.suffix == ".csv":
        counts = rebase_csv(args.input, old, new, args.write)
    else:
        raise SystemExit("input must have a .sqlite or .csv suffix")
    action = "rebased" if args.write else "would rebase"
    print(f"{action} {sum(counts.values())} path(s): {counts}")


if __name__ == "__main__":
    main()
