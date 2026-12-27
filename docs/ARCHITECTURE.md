# Architecture

NextPlay is a two-crate Rust workspace separating a pure-Rust audio analysis and sequencing core (`nextplay-mer`) from the host-specific DeaDBeeF C and GTK3 plugin shim (`deadbeef-plugin`).

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                       DeaDBeeF Host Process (Linux)                     │
│                                                                         │
│  ┌──────────────────────────────┐    ┌───────────────────────────────┐  │
│  │ deadbeef-plugin/src/host.c   │    │ deadbeef-plugin/src/lib.rs    │  │
│  │ • DB_misc_t lifecycle & IPC  │◄──►│ • Dedicated 'nextplay' thread │  │
│  │ • Shuffle menu & GTK3 panel  │    │ • 512-phase sinc resampler    │  │
│  │ • DB_decoder_t PCM reader    │    │ • Playqueue & preview driver  │  │
│  └──────────────────────────────┘    └───────────────┬───────────────┘  │
└──────────────────────────────────────────────────────┼──────────────────┘
                                                       │ canonical 48 kHz
                                                       │ AudioBuffer
                                                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   nextplay-mer (unsafe_code = "forbid")                 │
│                                                                         │
│  • dsp / descriptors / concepts : explicit-v1.5 features & summaries    │
│  • model                        : Pure-Rust MLP + 2D Conv mel predictor │
│  • nextplay                     : Directional transition & 1-step radio │
│  • personal                     : Diagonal Laplace & Gauss-Hermite BALD │
│  • storage / catalog / continuation : Transactional SQLite persistence  │
│  • audio (optional 'ffmpeg' feature): Standalone CLI decoder adapter    │
└──────────────────────────────────────┬──────────────────────────────────┘
                                       │
                    ┌──────────────────┴──────────────────┐
                    ▼                                     ▼
     nextplay_population_v1.json                   nextplay.sqlite
     (External <100 KB weights, RO)         (WAL catalog + feedback journal)
```

## Crate and Dependency Boundaries

| Component | Path | Safety and Dependencies | Role |
|---|---|---|---|
| `nextplay-mer` (lib) | `src/` | `#![forbid(unsafe_code)]`; `rusqlite` (bundled SQLite) only when `default-features = false` | Deterministic 48 kHz DSP, structural windowing, compact model parser and inference, directional sequencing, Bayesian active learning, and SQLite storage. |
| `nextplay-mer` (CLI) | `src/main.rs`, `src/audio.rs` | Enables optional `ffmpeg` feature (`ffmpeg-next` 8); optional `fpcalc` subprocess | Standalone folder scanner, batch predictor, and headless backend for `scripts/pilot_web.py`. |
| `deadbeef-plugin` | `deadbeef-plugin/` | `cdylib` (`ddb_nextplay`); thin C shim (`src/host.c`) compiled via `cc` against DeaDBeeF API 1.19 and GTK3 | Bridges DeaDBeeF decoder, playlist, playqueue, menu, and GTKUI widget APIs to a background Rust worker without linking FFmpeg. |
| Offline training | `scripts/` | Python 3.11, PyTorch, NumPy, pinned `MusicFM` checkout (build-time only) | Prepares artist-disjoint manifests, distills `nextplay_population_v1.json`, checks forward numerical parity, and evaluates cross-artist retrieval. |

## Plugin Threading, Decoding, and Host Safety

DeaDBeeF audio callbacks and GTK UI callbacks never block on disk I/O, SQLite transactions, or DSP extraction. `deadbeef-plugin` routes runtime work through a single background worker thread:

- Event forwarding: `host.c` listens to DeaDBeeF lifecycle notifications (`DB_EV_PLUGINSLOADED`, `DB_EV_CONFIGCHANGED`, `DB_EV_PLAYLISTSWITCHED`, `DB_EV_PLAYLISTCHANGED`, `DB_EV_SONGCHANGED`, `DB_EV_SONGSTARTED`), menu actions, CLI commands, and GTK3 button signals, sending integer opcodes over an `mpsc::channel` (`np_event`) to the `nextplay` Rust thread.
- Snapshot UI polling: the GTK3 notebook widget (`Radio` and `Calibration` pages, registered via `ddb_gtkui_t::w_reg_widget` for Design Mode docking or opened as a transient window) polls a `#[repr(C)] View` struct every 300 ms (`np_view`) guarded by a short-lived `Mutex<Panel>`. No SQLite connection or PCM buffer touches GTK callbacks.
- Host-decoded 48 kHz canonicalization: for unindexed playlist items, the worker opens the track's assigned `DB_decoder_t` in `host.c` and converts blocks to 32-bit float via `api->pcm_convert`. Rust de-interleaves up to 8 channels, enforces duration and memory bounds (at least 10 seconds; at most $64 \times 10^6$ interleaved samples at both source and 48 kHz rates), and resamples non-48 kHz streams per channel with a 32-tap, 512-phase cosine-windowed sinc filter (lowering cutoff before decimation) into `AudioBuffer`.
- Non-intrusive playqueue and shuffle sync:
  - NextPlay appends a `NextPlay Radio` radio item to DeaDBeeF's playback-order menu group (`order_linear`) and sets built-in shuffle to `DDB_SHUFFLE_OFF` while active.
  - `host_enqueue` pushes a track onto DeaDBeeF's play queue only when the queue is empty and the expected source track is still playing, leaving manual user queue additions intact. Turning radio off or starting calibration cancels any pending NextPlay queue entry (`host_cancel`).
  - Calibration previews (`host_preview` and `host_preview_tick`) seek to each track's representative `body` timestamp and stop playback after 10 seconds.

## SQLite Persistence Schema

Catalog writes commit per track under WAL mode (`PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;`). Interrupted scans retain completed tracks, and resumed scans skip paths already stored with `FEATURE_VERSION = "explicit-v1.5"`.

### Core catalog tables (`CatalogDatabase` in `src/storage.rs`)

- `tracks`: primary key `path`, content hash `fingerprint` (`fnv1a64:...`), 64-bit `acoustic_signature` (`spectral-shape-simhash-v1:...`), intra-scan `duplicate_of`, `feature_version`, `decoder_backend` (`deadbeef` or `ffmpeg`), `working_format`, `sample_rate`, `source_channels`, `duration_seconds`, normalized `artist` and `title` (with filename and parent-folder fallback), and optional `chromaprint_60s` raw `u32le` blob.
- `track_summaries`: primary key `(track_path, role)` where `role IN ('body', 'intro', 'outro')`. Stores `start_seconds`, `duration_seconds`, `loudness`, `brightness`, `tempo`, `pulse`, and 12-bin L1-normalized `chroma_f32le` (`48` bytes).
- `windows`: primary key `(track_path, start_seconds)` for the selected `body` window.
- `concepts`: primary key `(track_path, window_start_seconds, name)` storing the 21 fixed window channels and 12 extra summary scalars (`value`, `measurement_quality`, `method`).
- `descriptor_sequences`: primary key `(track_path, window_start_seconds, name)` storing 13 frame-major `f32le` sequence blobs with `method`, `hop_seconds`, `offset_seconds`, and `dimensions`.
- `population_predictions`: primary key `track_path`, keyed to `weights_sha256`. Stores the 8 predicted standardized concepts, `valence`, `arousal`, and Mahalanobis `uncertainty`. When `nextplay_population_v1.json` changes, predictions refresh from stored descriptors without re-decoding audio.

### Session projection and feedback tables

- `nextplay_feedback` (stored in `nextplay.sqlite` by `deadbeef-plugin`): append-only journal `(id, a..h, answer, src, dst, created)` recording the exact 3-axis plus fixed-risk `Transition` observation vectors `(u, v)` when an answer (`fit`, `broke`, `A`, `B`, `both`, `neither`, `skip`, or `reset`) is saved. Recording observation vectors directly keeps preference replay independent of playlist edits or rescan order; `reset` appends a marker row so prior history remains intact.
- `library`, `radio_texture`, `continuation` (`src/continuation.rs`): snapshot tables built in memory by the plugin (at 12 tracks, every 100 newly scanned tracks, and scan completion) or persisted in a standalone session `.sqlite` file for CLI and web testing. Computes transitive artist/recording equivalence components and standardized 30-dimensional body texture vectors (12 MFCC means `c1..c12`, 12 MFCC standard deviations, and 6 dynamic/onset/contrast/clarity scalars).

## Identity and Deduplication Graph

To avoid repeating alternate encodings in radio sessions or leaking variants across artist-disjoint calibration and benchmark splits, `continuation::snapshot` and `catalog::evaluation_groups` maintain two union-find partitions:

- `recording` (same musical recording): merges files that share an `fnv1a64` byte digest, match via 60-second aligned raw Chromaprint (`>= 160` overlapping frames across offsets `[-16, +16]` with `< 10%` overall bit error and `< 15%` bit error in every 40-frame block), or—when `chromaprint_60s` is unavailable—share normalized `(artist, title)` or `(title, acoustic_signature)`.
- `component` / `group` (artist and variant connected component): merges tracks sharing a normalized `artist` or belonging to the same `recording` group, pulling alternate-language or multi-credit variants into one disjoint group.

## External Model Artifact Contract

`src/model.rs` loads `nextplay_population_v1.json` with a fixed-layout parser requiring no `serde` or tensor dependencies:

- Validates `"version": "explicit-v1.5"`, a 64-character hex `"weights_sha256"`, file size `< 100,000` bytes, finite parameters within magnitude limits, positive input scales (`>= 1e-10`), and exact parameter counts (`COUNT = 6,665` standardization and MLP parameters plus `RESIDUAL = 4,050` temporal filter parameters = `10,715` floats for the standard `--temporal` model).
- Offline training checks numerical parity between PyTorch and Rust (`atol = 1e-5`, typical maximum difference `< 1e-6`) across all held-out test tracks; see [TRAINING.md](TRAINING.md) and [METHODOLOGY.md](METHODOLOGY.md).
