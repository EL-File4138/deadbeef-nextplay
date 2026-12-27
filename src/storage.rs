use std::{collections::HashSet, path::Path};

use rusqlite::{Connection, params};

use crate::{catalog::TrackRecord, concepts::ConceptValue};

pub struct CatalogDatabase {
    connection: Connection,
}

impl CatalogDatabase {
    pub fn open(path: &Path) -> rusqlite::Result<Self> {
        let connection = Connection::open(path)?;
        connection.execute_batch(
            "PRAGMA foreign_keys = ON;
             PRAGMA journal_mode = WAL;
             CREATE TABLE IF NOT EXISTS tracks (
                 path TEXT PRIMARY KEY NOT NULL,
                 id TEXT NOT NULL,
                 fingerprint TEXT NOT NULL,
                  acoustic_signature TEXT,
                 duplicate_of TEXT,
                 feature_version TEXT NOT NULL,
                 decoder_backend TEXT NOT NULL,
                 working_format TEXT NOT NULL,
                 sample_rate INTEGER NOT NULL,
                 source_channels INTEGER NOT NULL,
                 duration_seconds REAL NOT NULL,
                 updated_at INTEGER NOT NULL DEFAULT (unixepoch())
             );
             CREATE INDEX IF NOT EXISTS tracks_fingerprint ON tracks(fingerprint);
             CREATE TABLE IF NOT EXISTS track_summaries (
                 track_path TEXT NOT NULL REFERENCES tracks(path) ON DELETE CASCADE,
                 role TEXT NOT NULL CHECK(role IN ('body','intro','outro')),
                 start_seconds REAL NOT NULL, duration_seconds REAL NOT NULL,
                 loudness REAL, brightness REAL, tempo REAL, pulse REAL, chroma_f32le BLOB NOT NULL,
                 PRIMARY KEY(track_path,role)
             );
             CREATE TABLE IF NOT EXISTS windows (
                 track_path TEXT NOT NULL REFERENCES tracks(path) ON DELETE CASCADE,
                 start_seconds REAL NOT NULL,
                 duration_seconds REAL NOT NULL,
                 PRIMARY KEY (track_path, start_seconds)
             );
             CREATE TABLE IF NOT EXISTS concepts (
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
              CREATE TABLE IF NOT EXISTS descriptor_sequences (
                  track_path TEXT NOT NULL,
                  window_start_seconds REAL NOT NULL,
                  name TEXT NOT NULL,
                  method TEXT NOT NULL,
                  hop_seconds REAL NOT NULL,
                  offset_seconds REAL NOT NULL,
                  dimensions INTEGER NOT NULL CHECK(dimensions > 0),
                  dtype TEXT NOT NULL,
                  data BLOB NOT NULL,
                  PRIMARY KEY(track_path, window_start_seconds, name),
                  FOREIGN KEY(track_path, window_start_seconds)
                    REFERENCES windows(track_path, start_seconds) ON DELETE CASCADE
              );",
        )?;
        let has_measurement_quality: bool = connection.query_row(
            "SELECT COUNT(*) > 0 FROM pragma_table_info('concepts') WHERE name = 'measurement_quality'",
            [],
            |row| row.get(0),
        )?;
        if !has_measurement_quality {
            connection.execute(
                "ALTER TABLE concepts ADD COLUMN measurement_quality REAL",
                [],
            )?;
        }
        let has_acoustic_signature: bool = connection.query_row(
            "SELECT COUNT(*) > 0 FROM pragma_table_info('tracks') WHERE name = 'acoustic_signature'",
            [],
            |row| row.get(0),
        )?;
        if !has_acoustic_signature {
            connection.execute("ALTER TABLE tracks ADD COLUMN acoustic_signature TEXT", [])?;
        }
        connection.execute(
            "CREATE INDEX IF NOT EXISTS tracks_acoustic_signature ON tracks(acoustic_signature)",
            [],
        )?;
        for (name, kind) in [
            ("artist", "TEXT"),
            ("title", "TEXT"),
            ("chromaprint_60s", "BLOB"),
        ] {
            if !connection.query_row(
                "SELECT EXISTS(SELECT 1 FROM pragma_table_info('tracks') WHERE name=?1)",
                [name],
                |r| r.get::<_, bool>(0),
            )? {
                connection.execute(&format!("ALTER TABLE tracks ADD COLUMN {name} {kind}"), [])?;
            }
        }
        Ok(Self { connection })
    }

    /// Paths already analyzed by the current extractor version can be skipped on resume.
    pub fn current_paths(&self) -> rusqlite::Result<HashSet<String>> {
        let mut statement = self
            .connection
            .prepare("SELECT path FROM tracks WHERE feature_version = ?1 AND artist IS NOT NULL AND title IS NOT NULL")?;
        statement
            .query_map([crate::concepts::FEATURE_VERSION], |row| row.get(0))?
            .collect()
    }

    /// Personal evaluation uses only identities supported by a full alignment.
    pub fn evaluation_tracks(&self) -> rusqlite::Result<Vec<crate::catalog::EvaluationTrack>> {
        let mut stmt = self.connection.prepare(
            "SELECT path, artist, chromaprint_60s FROM tracks WHERE feature_version=?1
             AND artist IS NOT NULL AND length(chromaprint_60s) % 4 = 0 ORDER BY path",
        )?;
        let rows = stmt
            .query_map([crate::concepts::FEATURE_VERSION], |row| {
                let bytes: Vec<u8> = row.get(2)?;
                let frames = bytes
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect();
                Ok((row.get(0)?, row.get(1)?, frames))
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(crate::catalog::evaluation_groups(rows))
    }

    /// Refresh predictions even on a resumed scan with no newly decoded tracks.
    pub fn predict(&mut self, model: &crate::model::Model) -> rusqlite::Result<()> {
        use crate::model::{SCALARS, WIDTH, summarize};
        let tx = self.connection.transaction()?;
        tx.execute_batch(
            "CREATE TABLE IF NOT EXISTS population_predictions(
          track_path TEXT PRIMARY KEY REFERENCES tracks(path) ON DELETE CASCADE,
          weights_sha256 TEXT NOT NULL, loudness REAL, dynamics REAL, rhythmic_activity REAL,
          pulse_clarity REAL, brightness REAL, roughness REAL, harmonic_mode REAL,
          tonal_movement REAL, valence REAL, arousal REAL, uncertainty REAL);",
        )?;
        {
            let mut paths=tx.prepare("SELECT path FROM tracks JOIN track_summaries ON path=track_path WHERE role='body' AND feature_version=?1")?;
            let mut scalars = tx.prepare("SELECT name,value FROM concepts WHERE track_path=?1")?;
            let mut seq=tx.prepare("SELECT name,data FROM descriptor_sequences WHERE track_path=?1 AND name IN ('mfcc','mfcc_delta',?2,?3) AND dtype='f32le'")?;
            let (a, b) = if model.band_rhythm {
                ("log_mel", "log_mel")
            } else {
                ("chroma", "tonal_centroid")
            };
            let mut save = tx.prepare(
                "INSERT OR REPLACE INTO population_predictions VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            )?;
            for path in paths.query_map([crate::concepts::FEATURE_VERSION], |r| {
                r.get::<_, String>(0)
            })? {
                let path = path?;
                let mut raw = [f64::NAN; WIDTH];
                let mut rows = scalars.query([&path])?;
                while let Some(row) = rows.next()? {
                    let name: String = row.get(0)?;
                    if let Some(i) = SCALARS.iter().position(|&s| s == name) {
                        raw[i] = row.get::<_, Option<f64>>(1)?.unwrap_or(f64::NAN);
                    }
                }
                let mut rows = seq.query(params![path, a, b])?;
                let mut mel = None;
                while let Some(row) = rows.next()? {
                    let name: String = row.get(0)?;
                    let data: Vec<u8> = row.get(1)?;
                    summarize(
                        &mut raw,
                        &name,
                        &data,
                        model.energy_changes,
                        model.peak_energy,
                    )?;
                    if model.blended_mfcc && name == "log_mel" {
                        mel = Some(data);
                    }
                }
                if let Some(data) = &mel {
                    crate::model::blend_mfcc(&mut raw, data);
                }
                let (v, u) = model
                    .predict(&raw, mel.as_deref().unwrap_or_default())
                    .ok_or(rusqlite::Error::InvalidQuery)?;
                save.execute(params![
                    path,
                    model.weights_sha256,
                    v[0],
                    v[1],
                    v[2],
                    v[3],
                    v[4],
                    v[5],
                    v[6],
                    v[7],
                    v[8],
                    v[9],
                    u
                ])?;
            }
        }
        tx.commit()
    }

    /// Atomically replaces one track and all its derived records.
    pub fn write_track(&mut self, record: &TrackRecord) -> rusqlite::Result<()> {
        self.write_decoded(record, "ffmpeg")
    }
    pub fn write_decoded(&mut self, record: &TrackRecord, backend: &str) -> rusqlite::Result<()> {
        let path = record.path.to_string_lossy();
        let transaction = self.connection.transaction()?;
        transaction.execute("DELETE FROM tracks WHERE path = ?1", [&path])?;
        transaction.execute(
            "INSERT INTO tracks (
                 path, id, fingerprint, acoustic_signature, duplicate_of, feature_version, decoder_backend,
                 working_format, sample_rate, source_channels, duration_seconds, updated_at, artist, title, chromaprint_60s
               ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?13, 'f32le-channel-preserving', ?7, ?8, ?9, unixepoch(), ?10, ?11, ?12)",
            params![
                path,
                record.id,
                record.fingerprint,
                record.acoustic_signature,
                record.duplicate_of,
                crate::concepts::FEATURE_VERSION,
                record.sample_rate,
                record.channels,
                record.duration_seconds,
                record.artist, record.title,
                record.chromaprint.as_ref().map(|frames| frames.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()),
                backend,
            ],
        )?;
        for (role, window) in &record.summaries {
            let mut chroma = [0f32; 12];
            if let Some(seq) = window
                .sequences
                .iter()
                .find(|s| s.name == crate::descriptors::SEQUENCE_CHROMA)
            {
                for frame in seq.values.chunks_exact(12) {
                    for (sum, value) in chroma.iter_mut().zip(frame) {
                        *sum += value;
                    }
                }
                let total = chroma.iter().sum::<f32>().max(1e-9);
                chroma.iter_mut().for_each(|v| *v /= total);
            }
            transaction.execute(
                "INSERT INTO track_summaries VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
                params![
                    path,
                    role,
                    window.start_seconds,
                    window.duration_seconds,
                    window.loudness_dbfs.value,
                    window.brightness_hz.value,
                    window.tempo_bpm.value,
                    window.pulse_clarity.value,
                    chroma
                        .into_iter()
                        .flat_map(f32::to_le_bytes)
                        .collect::<Vec<_>>()
                ],
            )?;
            if *role != "body" {
                continue;
            }
            transaction.execute(
                "INSERT INTO windows (track_path, start_seconds, duration_seconds) VALUES (?1, ?2, ?3)",
                params![path, window.start_seconds, window.duration_seconds],
            )?;
            for (name, concept) in [
                ("loudness_dbfs", &window.loudness_dbfs),
                ("dynamics_db", &window.dynamics_db),
                (
                    "rhythmic_activity_onsets_per_second",
                    &window.rhythmic_activity_onsets_per_second,
                ),
                ("tempo_bpm", &window.tempo_bpm),
                ("beat_path_bpm", &window.beat_path_bpm),
                (
                    "beat_path_interval_consistency",
                    &window.beat_path_interval_consistency,
                ),
                ("pulse_clarity", &window.pulse_clarity),
                ("brightness_hz", &window.brightness_hz),
                ("roughness", &window.roughness),
                ("mode", &window.mode),
                ("tonal_clarity", &window.tonal_clarity),
                ("tonal_movement", &window.tonal_movement),
                ("rms", &window.rms),
                ("zcr", &window.zcr),
                ("crest_factor", &window.crest_factor),
                ("spectral_spread_hz", &window.spectral_spread_hz),
                ("spectral_rolloff_hz", &window.spectral_rolloff_hz),
                ("spectral_flatness", &window.spectral_flatness),
                ("spectral_slope", &window.spectral_slope),
                ("spectral_contrast", &window.spectral_contrast),
                ("chroma_concentration", &window.chroma_concentration),
            ] {
                self::write_concept(&transaction, &path, window.start_seconds, name, concept)?;
            }
            for (name, concept) in &window.extra_scalars {
                write_concept(&transaction, &path, window.start_seconds, name, concept)?;
            }
            for sequence in &window.sequences {
                let bytes: Vec<u8> = sequence
                    .values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect();
                let offset = if sequence.name == "recurrence_novelty" {
                    4.0
                } else {
                    0.0
                };
                transaction.execute(
                    "INSERT INTO descriptor_sequences VALUES (?1,?2,?3,?4,?5,?6,?7,'f32le',?8)",
                    params![
                        path,
                        window.start_seconds,
                        sequence.name,
                        sequence.method,
                        sequence.hop_seconds,
                        offset,
                        sequence.dimensions as i64,
                        bytes
                    ],
                )?;
            }
        }
        transaction.commit()
    }
}

fn write_concept(
    transaction: &rusqlite::Transaction<'_>,
    path: &str,
    window_start_seconds: f64,
    name: &str,
    concept: &ConceptValue,
) -> rusqlite::Result<()> {
    transaction.execute(
        "INSERT INTO concepts (track_path, window_start_seconds, name, value, measurement_quality, method)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            path,
            window_start_seconds,
            name,
            concept.value,
            concept.measurement_quality,
            concept.method
        ],
    )?;
    Ok(())
}
