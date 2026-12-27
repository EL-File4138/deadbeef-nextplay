use std::path::PathBuf;
#[cfg(feature = "ffmpeg")]
use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::Path,
};

#[cfg(feature = "ffmpeg")]
use crate::{audio, concepts};
use crate::{concepts::WindowConcepts, dsp};

#[derive(Debug, Clone)]
pub struct TrackRecord {
    pub id: String,
    pub path: PathBuf,
    pub artist: String,
    pub title: String,
    pub chromaprint: Option<Vec<u32>>,
    pub fingerprint: String,
    pub acoustic_signature: String,
    pub duplicate_of: Option<String>,
    pub sample_rate: u32,
    pub channels: u16,
    pub duration_seconds: f64,
    pub summaries: Vec<(&'static str, WindowConcepts)>,
}

pub fn fingerprint(bytes: &[u8]) -> String {
    let hash = bytes.iter().fold(0xcbf29ce484222325u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    });
    format!("fnv1a64:{hash:016x}")
}

/// A compact, codec-tolerant candidate key for cross-catalog overlap review.
/// It is not a recording identity and never removes or merges records by itself.
pub fn acoustic_signature(samples: &[f32]) -> String {
    const FRAME_SIZE: usize = 2_048;
    const FRAME_COUNT: usize = 16;
    const BANDS: usize = 64;
    if samples.len() < FRAME_SIZE {
        return "spectral-shape-simhash-v1:unavailable".to_owned();
    }
    let mut bands = [0.0; BANDS];
    for frame_index in 0..FRAME_COUNT {
        let start = frame_index * (samples.len() - FRAME_SIZE) / (FRAME_COUNT - 1);
        let spectrum = dsp::power_spectrum(&samples[start..], FRAME_SIZE).expect("validated frame");
        for (band, value) in bands.iter_mut().enumerate() {
            let lower = 1 + band * (spectrum.len() - 1) / BANDS;
            let upper = 1 + (band + 1) * (spectrum.len() - 1) / BANDS;
            *value += spectrum[lower..upper].iter().sum::<f64>();
        }
    }
    let mut sorted = bands;
    sorted.sort_by(f64::total_cmp);
    let median = (sorted[31] + sorted[32]) / 2.0;
    let hash = bands.iter().enumerate().fold(0u64, |hash, (index, value)| {
        hash | (u64::from(*value >= median) << index)
    });
    format!("spectral-shape-simhash-v1:{hash:016x}")
}

// Keep raw frames for offset-tolerant comparisons across encodings. fpcalc can
// return a nonzero EOF status for short clips despite emitting a fingerprint.
#[cfg(feature = "ffmpeg")]
fn chromaprint(path: &Path) -> Option<Vec<u32>> {
    let output = std::process::Command::new("fpcalc")
        .args(["-raw", "-plain", "-length", "60"])
        .arg(path)
        .output()
        .ok()?;
    std::str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .split(',')
        .map(str::parse)
        .collect::<Result<Vec<_>, _>>()
        .ok()
}

// Match the historical pilot's aligned error thresholds, including the final
// partial block. A short coincidental match must not join two recordings.
pub fn same_recording(a: &[u32], b: &[u32]) -> bool {
    if a.len().min(b.len()) < 160 {
        return false;
    }
    (-16_i32..=16).any(|offset| {
        let a = &a[offset.max(0) as usize..];
        let b = &b[(-offset).max(0) as usize..];
        let n = a.len().min(b.len());
        if n < 160 {
            return false;
        }
        let mut errors = 0;
        for (x, y) in a[..n].chunks(40).zip(b[..n].chunks(40)) {
            let bits = x
                .iter()
                .zip(y)
                .map(|(i, j)| (i ^ j).count_ones() as usize)
                .sum::<usize>();
            if bits * 100 >= 15 * 32 * x.len() {
                return false;
            }
            errors += bits;
        }
        errors * 10 < 32 * n
    })
}

#[derive(Debug)]
pub struct EvaluationTrack {
    pub path: String,
    pub artist: String,
    pub recording_group: usize,
    /// Partition only by this component: a variant can connect two artist names.
    pub split_group: usize,
}

pub(crate) fn evaluation_groups(rows: Vec<(String, String, Vec<u32>)>) -> Vec<EvaluationTrack> {
    let mut tracks = Vec::new();
    let mut frames = Vec::new();
    for (path, artist, fingerprint) in rows {
        if artist.is_empty() || fingerprint.len() < 160 {
            continue;
        }
        let i = tracks.len();
        tracks.push(EvaluationTrack {
            path,
            artist,
            recording_group: i,
            split_group: i,
        });
        frames.push(fingerprint);
        for j in 0..i {
            let matched = same_recording(&frames[i], &frames[j]);
            if !matched && tracks[i].artist != tracks[j].artist {
                continue;
            }
            let (from, to) = (tracks[i].split_group, tracks[j].split_group);
            let (r, s) = (tracks[i].recording_group, tracks[j].recording_group);
            for track in &mut tracks {
                if track.split_group == from {
                    track.split_group = to;
                }
                if matched && track.recording_group == r {
                    track.recording_group = s;
                }
            }
        }
    }
    tracks
}

#[cfg(feature = "ffmpeg")]
fn media_paths(
    root: &Path,
    known: &mut HashMap<String, String>,
    completed_paths: &HashSet<String>,
    visitor: &mut impl FnMut(Result<TrackRecord, String>),
) -> io::Result<()> {
    let mut paths = fs::read_dir(root)?.collect::<Result<Vec<_>, _>>()?;
    paths.sort_by_key(|entry| entry.path());
    for batch in paths.chunks(4) {
        std::thread::scope(|scope| -> io::Result<()> {
            let mut jobs = Vec::new();
            for entry in batch {
                let path = entry.path();
                if path.is_dir() {
                    media_paths(&path, known, completed_paths, visitor)?;
                } else if path.is_file()
                    && !completed_paths.contains(&path.to_string_lossy().into_owned())
                {
                    jobs.push(scope.spawn(move || {
                        let bytes = fs::read(&path)
                            .map_err(|error| format!("{}: {error}", path.display()))?;
                        let hash = fingerprint(&bytes);
                        let id = format!("track:{}", &hash[8..]);
                        let (audio, artist, title) = audio::decode_tagged(&path)
                            .map_err(|error| format!("{}: {error}", path.display()))?;
                        let chromaprint = chromaprint(&path);
                        if chromaprint.is_none() {
                            eprintln!(
                                "warning: {}: no Chromaprint; excluded from personal evaluation",
                                path.display()
                            );
                        }
                        Ok(TrackRecord {
                            id,
                            artist,
                            title,
                            chromaprint,
                            path,
                            fingerprint: hash,
                            acoustic_signature: acoustic_signature(&audio.samples),
                            duplicate_of: None,
                            sample_rate: audio.sample_rate,
                            channels: audio.source_channels,
                            duration_seconds: audio.duration_seconds(),
                            summaries: concepts::summaries(&audio),
                        })
                    }));
                }
            }
            for job in jobs {
                let mut record = job.join().expect("catalog worker panicked");
                if let Ok(track) = &mut record {
                    track.duplicate_of = known.insert(track.fingerprint.clone(), track.id.clone());
                }
                visitor(record);
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[cfg(feature = "ffmpeg")]
pub fn scan(
    root: &Path,
    completed_paths: &HashSet<String>,
    mut visitor: impl FnMut(Result<TrackRecord, String>),
) -> io::Result<()> {
    let mut known = HashMap::new();
    media_paths(root, &mut known, completed_paths, &mut visitor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn artist_and_aligned_variants_cannot_cross_splits() {
        let frames: Vec<_> = (0..200_u32).map(|v| v.wrapping_mul(2654435761)).collect();
        let rows = evaluation_groups(vec![
            ("a".into(), "one".into(), vec![0; 200]),
            ("b".into(), "one".into(), frames.clone()),
            (
                "c".into(),
                "two".into(),
                frames[5..].iter().map(|v| v ^ 1).collect(),
            ),
            ("d".into(), "three".into(), vec![u32::MAX; 200]),
            ("e".into(), "four".into(), vec![]),
        ]);
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].split_group, rows[2].split_group);
        assert_ne!(rows[0].recording_group, rows[1].recording_group);
        assert_eq!(rows[1].recording_group, rows[2].recording_group);
        assert_ne!(rows[0].split_group, rows[3].split_group);
    }

    #[test]
    fn fingerprint_is_stable() {
        assert_eq!(fingerprint(b"abc"), "fnv1a64:e71fa2190541574b");
    }

    #[test]
    fn acoustic_signature_ignores_amplitude() {
        let signal: Vec<f32> = (0..8_192)
            .map(|index| (std::f64::consts::TAU * 440.0 * index as f64 / 8_192.0).sin() as f32)
            .collect();
        let quieter: Vec<f32> = signal.iter().map(|sample| sample * 0.1).collect();
        let hash = |samples: &[f32]| {
            u64::from_str_radix(&acoustic_signature(samples)[26..], 16).expect("signature hash")
        };
        assert!((hash(&signal) ^ hash(&quieter)).count_ones() <= 3);
    }
}
