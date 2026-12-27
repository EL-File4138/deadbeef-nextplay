#!/usr/bin/env python3
"""Extract frozen MusicFM-FMA embeddings for available catalog windows.

Use the Python environment described in docs/TRAINING.md. The output stores
mean-pooled layer embeddings only; it never trains or modifies MusicFM.
"""

import argparse
import hashlib
import sqlite3
import subprocess
import sys
from pathlib import Path

SAMPLE_RATE = 24_000
WINDOW_SECONDS = 30.0
SAMPLES_PER_WINDOW = int(SAMPLE_RATE * WINDOW_SECONDS)
EMBEDDING_FORMAT = "musicfm-fma-mean-pool-v2"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_revision(root: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(root / "musicfm"), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def decode_window(path: str, start_seconds: float, duration_seconds: float):
    result = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-ss",
            f"{start_seconds:.6f}",
            "-t",
            f"{duration_seconds:.6f}",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        check=False,
        capture_output=True,
    )
    if result.returncode:
        return None, result.stderr.decode("utf-8", "replace").strip()
    return result.stdout, None


def require_compatible_metadata(connection, expected):
    connection.execute(
        "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    previous = dict(connection.execute("SELECT key, value FROM metadata"))
    conflicting = [
        key
        for key, value in expected.items()
        if key in previous and previous[key] != value
    ]
    if conflicting:
        raise SystemExit(
            "embedding output is incompatible for: " + ", ".join(conflicting)
        )
    connection.executemany(
        "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)", expected.items()
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS embeddings (
            track_path TEXT NOT NULL,
            window_start_seconds REAL NOT NULL,
            window_duration_seconds REAL NOT NULL,
            dimensions INTEGER NOT NULL,
            dtype TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY(track_path, window_start_seconds)
        )
        """
    )
    connection.commit()


def catalog_windows(catalog: Path, minimum_duration: float):
    with sqlite3.connect(catalog) as connection:
        versions = {
            row[0]
            for row in connection.execute("SELECT DISTINCT feature_version FROM tracks")
        }
        if len(versions) != 1:
            raise SystemExit(
                "catalog must contain exactly one extractor feature version"
            )
        rows = connection.execute(
            """
            SELECT w.track_path, w.start_seconds, w.duration_seconds
            FROM windows AS w
            JOIN tracks AS t ON t.path = w.track_path
            WHERE w.duration_seconds >= ? AND w.duration_seconds <= ?
            ORDER BY w.track_path, w.start_seconds
            """,
            (minimum_duration, WINDOW_SECONDS),
        ).fetchall()
    return next(iter(versions)), rows


def load_model(root: Path, checkpoint: Path, stats: Path, device: str):
    import torch
    from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
        Wav2Vec2ConformerConfig,
    )

    sys.path.insert(0, str(root))
    from musicfm.model.musicfm_25hz import MusicFM25Hz

    # MusicFM hard-codes a remote Hugging Face config lookup. These values load
    # the pinned FMA checkpoint strictly and make extraction network-independent.
    Wav2Vec2ConformerConfig.from_pretrained = classmethod(
        lambda cls, *args, **kwargs: cls(
            intermediate_size=4096,
            num_attention_heads=16,
            position_embeddings_type="rotary",
        )
    )
    model = MusicFM25Hz(stat_path=str(stats), model_path=str(checkpoint))
    return model.eval().to(device), torch


def latent_at_layer(model, waveform, layer):
    if not 1 <= layer <= len(model.conformer.layers):
        raise SystemExit(f"layer must be between 1 and {len(model.conformer.layers)}")
    captured = []

    def capture(_, __, output):
        captured.append(output)

    hook = model.conformer.layers[layer - 1].register_forward_hook(capture)
    try:
        features = model.preprocessing(waveform, features=["melspec_2048"])
        features = model.normalize(features)
        model.conformer(model.conv(features["melspec_2048"]))
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("MusicFM did not emit the requested hidden layer")
    return captured[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "catalog", type=Path, help="Feature catalog created by nextplay-mer scan"
    )
    parser.add_argument("output", type=Path, help="Resumable SQLite embedding store")
    parser.add_argument(
        "--phase2-root",
        type=Path,
        default=Path("datasets/phase2"),
        help="Directory containing the pinned musicfm checkout and checkpoints",
    )
    parser.add_argument(
        "--layer", type=int, default=7, help="Frozen MusicFM hidden-state index"
    )
    parser.add_argument(
        "--device", default="auto", help="Torch device, or auto for CUDA when available"
    )
    parser.add_argument(
        "--limit", type=int, help="Process at most this many pending windows"
    )
    parser.add_argument(
        "--first-window-only",
        action="store_true",
        help="Extract only first windows (same frozen waveform/embedding policy)",
    )
    parser.add_argument(
        "--minimum-duration",
        type=float,
        default=5.0,
        help="Skip catalog windows shorter than this duration in seconds",
    )
    args = parser.parse_args()

    root = args.phase2_root.resolve()
    checkpoint = root / "checkpoints/pretrained_fma.pt"
    stats = root / "checkpoints/fma_stats.json"
    for path in (args.catalog, root / "musicfm", checkpoint, stats):
        if not path.exists():
            raise SystemExit(f"required path does not exist: {path}")
    if not 0.0 < args.minimum_duration <= WINDOW_SECONDS:
        raise SystemExit(
            "minimum duration must be within the 0 to 30 second window policy"
        )
    feature_version, windows = catalog_windows(args.catalog, args.minimum_duration)
    if args.first_window_only:
        windows = [row for row in windows if row[1] == 0]
    if not windows:
        raise SystemExit("catalog has no windows within the configured duration policy")

    import torch

    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    )
    if device == "auto":
        device = "cpu"
    expected = {
        "embedding_format": EMBEDDING_FORMAT,
        "musicfm_source_revision": source_revision(root),
        "checkpoint_sha256": sha256(checkpoint),
        "stats_sha256": sha256(stats),
        "extractor_feature_version": feature_version,
        "layer": str(args.layer),
        "sample_rate": str(SAMPLE_RATE),
        "window_policy": f"catalog-available-{args.minimum_duration:g}-to-{WINDOW_SECONDS:g}-seconds",
        "pooling": "mean-over-25hz-frames",
    }
    with sqlite3.connect(args.output) as output:
        require_compatible_metadata(output, expected)
        completed = {
            (path, start)
            for path, start in output.execute(
                "SELECT track_path, window_start_seconds FROM embeddings"
            )
        }
        pending = [row for row in windows if (row[0], row[1]) not in completed]
        if args.limit is not None:
            if args.limit < 1:
                raise SystemExit("limit must be positive")
            pending = pending[: args.limit]
        if not pending:
            print("all compatible embeddings already exist")
            return
        model, torch = load_model(root, checkpoint, stats, device)
        failures = 0
        for index, (track_path, start, duration) in enumerate(pending, start=1):
            payload, error = decode_window(track_path, start, duration)
            if error:
                print(f"warning: {track_path}: {error}", file=sys.stderr)
                failures += 1
                continue
            waveform = torch.frombuffer(bytearray(payload), dtype=torch.float32)
            expected_samples = round(SAMPLE_RATE * duration)
            if waveform.numel() < expected_samples * 0.999:
                print(
                    f"warning: {track_path}: decoded window is shorter than its catalog duration",
                    file=sys.stderr,
                )
                failures += 1
                continue
            waveform = waveform[:expected_samples].unsqueeze(0).to(device)
            with torch.inference_mode():
                embedding = latent_at_layer(model, waveform, args.layer).mean(dim=1)
            vector = (
                embedding.squeeze(0).float().cpu().numpy().astype("<f4", copy=False)
            )
            output.execute(
                """
                INSERT OR REPLACE INTO embeddings(
                    track_path, window_start_seconds, window_duration_seconds,
                    dimensions, dtype, vector
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (track_path, start, duration, vector.size, "f32le", vector.tobytes()),
            )
            output.commit()
            if index % 25 == 0 or index == len(pending):
                print(f"embedded {index}/{len(pending)} windows; {failures} failed")
        print(f"completed {len(pending) - failures} embeddings; {failures} failed")


if __name__ == "__main__":
    main()
