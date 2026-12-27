<p align="center">
  <img src="docs/assets/icon.svg" alt="deadbeef-nextplay logo" width="140" />
</p>

<h1 align="center">deadbeef-nextplay</h1>

<p align="center">
  <em>Adequate music recommendations, minus the data appetite.</em>
</p>

<p align="center">
  <a href="https://github.com/EL-File4138/deadbeef-nextplay/releases"><img alt="Latest release" src="https://img.shields.io/github/v/release/EL-File4138/deadbeef-nextplay?include_prereleases&display_name=tag&sort=semver&style=for-the-badge"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/github/license/EL-File4138/deadbeef-nextplay?style=for-the-badge"></a>
  <img alt="Platform" src="https://img.shields.io/badge/platform-Linux%20%7C%20DeaDBeeF%201.10%2B-388E3C?style=for-the-badge">
</p>

NextPlay is an offline mood-continuation radio plugin for the [DeaDBeeF](https://deadbeef.sourceforge.io/) audio player on Linux, backed by a local Rust audio analysis, mood prediction, and active preference-learning engine (`nextplay-mer`).

Given the currently playing track, NextPlay scores songs in the active playlist by mood proximity, rhythm and timbre compatibility, `outro -> intro` boundary handoff, recent-track texture continuity, and one-step exit lookahead. Analysis, recommendations, and preference updates stay on your machine.

> **Notice:** You can build the plugin without weights, but the runtime worker requires a separately trained `nextplay_population_v1.json` predictor file (`< 100 KB`); follow [docs/TRAINING.md](docs/TRAINING.md) to train it locally, as redistribution terms for upstream training corpora remain unresolved.

## Quick Start

1. Build `ddb_nextplay` from source (see [Developing](#developing)) and train `models/nextplay_population_v1.json` via [docs/TRAINING.md](docs/TRAINING.md).
2. Quit DeaDBeeF and install both the model file and plugin shared library:
   ```sh
   install -Dm600 models/nextplay_population_v1.json "${XDG_CONFIG_HOME:-$HOME/.config}/deadbeef/nextplay_population_v1.json"
   install -Dm755 target/release/libddb_nextplay.so "$HOME/.local/lib/deadbeef/ddb_nextplay.so"
   ```
3. Restart DeaDBeeF, open a playlist of local audio files (at least 10 seconds per track), select `Playback → Shuffle → NextPlay Radio`, and play a song. Selecting any built-in shuffle mode (including `Off`) disables radio sequencing.
4. Open `Playback → NextPlay → Show Radio Panel` to inspect scan progress and the queued pick (or dock `NextPlay` into your layout via `View → Design Mode`).
5. When a queued NextPlay pick begins playing, rate the transition with `Fit the mood` or `Broke the mood`, or open `Quick 5-Question Calibration` to tune preferences across five actively selected track comparisons.

## Features

- Host-decoded background indexing: decodes audio through DeaDBeeF's native decoder plugins on a background worker thread and resamples to 48 kHz in Rust without linking FFmpeg, Python, or external ML runtimes.
- Structural track analysis (`explicit-v1.5`): extracts a representative interior `body` section alongside 15-second `intro` and `outro` boundary summaries, BS.1770 loudness and loudness range, 4096-point peak-pair dissonance, continuous Krumhansl mode and tonal clarity, onset/tempo dynamics, and frame-level spectral sequences.
- Compact pure-Rust mood predictor: runs an `< 100 KB` MLP and 2D convolutional log-mel residual head (`nextplay_population_v1.json`) to estimate eight audible concept channels, continuous valence and arousal, and out-of-distribution uncertainty.
- Directional lookahead radio: scores asymmetric transitions, 4-track MFCC/dynamics texture continuity, tempo-ratio compatibility, and one-step exit lookahead while enforcing adaptive recording and artist cooldowns whenever DeaDBeeF's play queue is empty.
- Online Bayesian personalization: updates a 4-parameter diagonal Laplace preference profile (mood closeness, sonic handoff smoothness, signed energy trajectory, and acceptance threshold) from 5-question mutual-information calibration and one-tap transition feedback.
- Menu, hotkey, and CLI controls: exposes bindable DeaDBeeF actions (`Toggle Mood Radio`, `Fit`, `Broke`, `Quick 5-Question Calibration`, `Why This Track?`, `Reset Personal Profile`) and `--send-cmd` commands (`on`, `off`, `fit`, `broke`, `status`).

## Standalone CLI and Web Harness

When built with its default `ffmpeg` Cargo feature, `nextplay-mer` also provides a standalone catalog scanner and a loopback continuation backend (optional `fpcalc` adds 60-second Chromaprint variant alignment):

```sh
# Build standalone CLI and scan a music folder into SQLite
cargo build --release -p nextplay-mer
target/release/nextplay-mer scan /path/to/music catalog.sqlite [models/nextplay_population_v1.json]

# Launch the loopback browser harness for calibration and radio testing
target/release/nextplay-mer init session.sqlite catalog.sqlite
python3 scripts/pilot_web.py session.sqlite --binary target/release/nextplay-mer --port 8765
```

Helper utilities in `scripts/` also support streaming raw descriptor sequences to CSV (`scripts/export_sequences.py`) and transactionally rebasing catalog paths when relocating audio directories (`scripts/rebase_data_paths.py`).

## Developing

Building `deadbeef-plugin` on Linux requires Rust with Cargo (Edition 2024), a C compiler, `pkg-config`, GTK3 development files (`gtk+-3.0`), and DeaDBeeF API 1.19 headers (`deadbeef.h` and `gtkui_api.h`, tested against DeaDBeeF 1.10.3). System FFmpeg development headers (`<= 8.0` for `ffmpeg-next 8.1`) and Python 3.11 are only required for the standalone CLI scanner and offline model training.

```sh
# If deadbeef.h and gtkui_api.h are outside /usr/include/deadbeef,
# set their directory before building, for example:
# export DEADBEEF_INCLUDE_DIR=/opt/deadbeef/include/deadbeef

# Build the DeaDBeeF plugin
cargo build --release -p deadbeef-plugin

# Run plugin and pure-Rust core tests and lints (no FFmpeg headers required)
cargo test -p deadbeef-plugin
cargo test -p nextplay-mer --no-default-features
cargo clippy -p deadbeef-plugin --all-targets -- -D warnings
cargo clippy -p nextplay-mer --no-default-features --lib --tests -- -D warnings

# Run offline training and tooling unit tests
python3 -m unittest discover -s scripts -p 'test_*.py'
```

Source distributions include `Cargo.toml`, `Cargo.lock`, `LICENSE`, `README.md`, `docs/`, `src/`, `deadbeef-plugin/`, and `scripts/`. Keep `datasets/`, `models/`, local `.sqlite` databases, checkpoints, and `target/` artifacts out of release archives.

## Documentation

- Model training guide: [docs/TRAINING.md](docs/TRAINING.md)
- System architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Signal and sequencing methodology: [docs/METHODOLOGY.md](docs/METHODOLOGY.md)

## Status

Currently at `0.1.0`, tested on Linux with DeaDBeeF 1.10.3 and GTK3 as a source release requiring locally trained predictor weights. Redistributable weight training corpora and broader multi-listener calibration evaluation remain open.

## License

deadbeef-nextplay is licensed under the BSD 3-Clause License. See [LICENSE](LICENSE) for details.
