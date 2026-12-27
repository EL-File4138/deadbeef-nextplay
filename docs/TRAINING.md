# Train the NextPlay Model

The plugin reads one external file, `nextplay_population_v1.json` (see [ARCHITECTURE.md](ARCHITECTURE.md) and [METHODOLOGY.md](METHODOLOGY.md) for the parameter layout and distillation design). The offline trainer uses DEAM artist groups and perceived valence and arousal ratings, `explicit-v1.5` audio features from NextPlay, and layer 7 embeddings from a frozen MusicFM encoder. The plugin runs the resulting predictor in Rust and never loads MusicFM, Python, or the training corpora at runtime.

Review the [DEAM manual](https://cvml.unige.ch/databases/DEAM/manual.pdf), [annotation record](https://doi.org/10.5281/zenodo.11400122), and the terms for the audio and MusicFM files before use. The original DEAM materials specify noncommercial terms; the annotation mirror lists CC BY 4.0. Training a local copy does not establish permission to redistribute the resulting weights.

Run the commands below from the project root in one shell. Training writes `models/nextplay_population_v1.json` and reports under `datasets/deam/`. Back up previous outputs before rerunning.

## Prepare the Tools

Install Git, Python 3.11 with `venv` and `pip`, Rust with Cargo, a C compiler, `pkg-config`, Clang/libclang, and FFmpeg (`<= 8.0` headers for `ffmpeg-next 8.1`) with its command-line tools and development libraries. The scanner can also use `fpcalc` if installed. Allow space for the audio, Python packages, a 1.3 GB checkpoint, and roughly 2.6 GB for the catalog.

```sh
cargo build --release -p nextplay-mer
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.11.0 torchaudio==2.11.0 numpy==2.4.6 transformers==5.16.1 einops==0.8.2
d=datasets/deam
mkdir -p "$d" datasets/phase2/checkpoints
```

The reference run used CUDA 12.8 builds of PyTorch and torchaudio. Both extraction and temporal training use CUDA when available and otherwise fall back to the CPU. Float weights can vary slightly across hardware and numerical libraries.

## Prepare DEAM

Obtain the [DEAM audio, metadata, and annotations](https://cvml.unige.ch/databases/DEAM/) separately. For annotations you can also run `python scripts/fetch_deam_annotations.py datasets/deam` and unpack `DEAM_Annotations.zip` under `datasets/deam/annotations/`. Arrange the extracted files as follows:

```text
datasets/deam/
  audio/MEMD_audio/<song_id>.mp3
  metadata/metadata/metadata_2013.csv
  metadata/metadata/metadata_2014.csv
  metadata/metadata/metadata_2015.csv
  annotations/annotations/annotations averaged per song/song_level/
    static_annotations_averaged_songs_1_2000.csv
    static_annotations_averaged_songs_2000_2058.csv
```

Use the same absolute audio path for labels and scanning. The split holds out complete artist groups. Check for 1,802 tracks, with 1,470 training rows and 332 test rows.

```sh
audio="$PWD/$d/audio/MEMD_audio"
ratings="$d/annotations/annotations/annotations averaged per song/song_level"
python scripts/prepare_deam_groups.py "$d"/metadata/metadata/metadata_*.csv "$d/groups.csv"
python scripts/prepare_deam_labels.py "$ratings"/static_annotations_*.csv \
  "$d/groups.csv" "$audio" "$d/deam-labels.csv"
python -c 'import csv, collections; print(collections.Counter(r["split"] for r in csv.DictReader(open("datasets/deam/deam-labels.csv"))))'
target/release/nextplay-mer scan "$audio" "$d/deam-v15-catalog.sqlite"
```

## Extract Teacher Embeddings

Keep the Git checkout in place: the extractor records its revision. Download `pretrained_fma.pt` and `fma_stats.json` from [this MusicFM revision](https://huggingface.co/minzwon/MusicFM/tree/4513b38bc25ad1d227b1980819b9691ba97f4d87) into `datasets/phase2/checkpoints/`. Verify both files before loading the checkpoint.

```sh
git clone https://github.com/minzwon/musicfm.git datasets/phase2/musicfm
git -C datasets/phase2/musicfm checkout --detach b83ebedb401bcef639b26b05c0c8bee1dc2dfe71
sha256sum -c <<'EOF'
68392eee13d34c2941b3761934abb6b1e67b2e9df498695bda2ea5c1087d4b96  datasets/phase2/checkpoints/pretrained_fma.pt
5416e468018bae68c6231d4cbb2b11f0d11c04e6437881505ae427a3f8344904  datasets/phase2/checkpoints/fma_stats.json
EOF
```

Once both checks report `OK`, extract one embedding per catalog `body` window. You can rerun this command after an interruption. If you change the input files or paths, start with fresh catalog and embedding databases.

```sh
python scripts/extract_musicfm_embeddings.py "$d/deam-v15-catalog.sqlite" \
  "$d/deam-musicfm-body-v15.sqlite" --layer 7 --minimum-duration 10
```

## Train, Verify, and Install

Pass `--temporal` to include the temporal residual model in cross-validation. Training uses DEAM alone. The trainer writes its selection report to `datasets/deam/student-selection-v15.json` and exports a held-out reference archive.

```sh
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python scripts/train_population_head.py --temporal
target/release/nextplay-mer scan "$audio" "$d/deam-v15-catalog.sqlite" models/nextplay_population_v1.json
```

The second scan refreshes `population_predictions` even when zero newly decoded tracks are added. Verify that Rust loaded the exported weights, scored the full catalog, and matched Python within `1e-5`:

```sh
python - <<'PY'
import json, sqlite3
from pathlib import Path
model = json.loads(Path('models/nextplay_population_v1.json').read_text())
db = sqlite3.connect('file:datasets/deam/deam-v15-catalog.sqlite?mode=ro', uri=True)
count, = db.execute('SELECT count(*) FROM population_predictions WHERE weights_sha256=?',
                    (model['weights_sha256'],)).fetchone()
assert count == 1802, count
print(model['student']['selected'], count, 'tracks scored')
import numpy as np
ref = np.load('datasets/deam/head-reference.npz')
rows = {path: values[:10] for path, digest, *values in db.execute(
    'SELECT * FROM population_predictions') if digest == model['weights_sha256']}
outputs = np.array([rows[path] for path in ref['paths']])
np.testing.assert_allclose(outputs, ref['student'], atol=1e-5)
print(len(outputs), 'held-out predictions agree with Python')
PY
```

Follow [Quick Start](../README.md#quick-start) to install the plugin library and your JSON file. Only those two files are needed for playback. Keep the training data and intermediate artifacts private.

## Evaluate Cross-Artist Retrieval and Relocate Datasets

To measure pairwise Spearman correlation and mean valence/arousal distance among the five and ten nearest tracks by other artists on the held-out DEAM split:

```sh
python scripts/evaluate_emotion_metric.py --population deam
```

The default report gives absolute scores and leaves `passed` null. The original paired comparisons require a private historical diagonal metric. If you have that file, add `--baseline PATH` to calculate gains against both historical baselines and their leave-one-artist-out 95% jackknife intervals.

For zero-shot evaluation, use `--population pmemo` after preparing `datasets/pmemo/pmemo-labels.csv` with `scripts/prepare_pmemo_labels.py`, extracting `pmemo-musicfm-body-v15.sqlite`, and scanning `pmemo-v15-catalog.sqlite` with the same JSON model. Keep all three files in `datasets/pmemo/`.

If you move `datasets/` to another path, rebase stored absolute audio paths transactionally before resuming scans or evaluations (run without `--write` first to check affected row counts):

```sh
python scripts/rebase_data_paths.py datasets/deam/deam-v15-catalog.sqlite /old/datasets/deam /new/datasets/deam --write
python scripts/rebase_data_paths.py datasets/deam/deam-labels.csv /old/datasets/deam /new/datasets/deam --write
```
