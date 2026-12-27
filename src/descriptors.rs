//! Raw DSP descriptor sequences for one analysis window.
//!
//! # Timing
//! Every frame-based sequence is aligned to its window: frame `t` begins
//! `t * hop_seconds` into the window. Window-level descriptors (the tempogram
//! and the modulation DFT) contain exactly one frame and set `hop_seconds` to
//! the full window duration. `recurrence_novelty` frames are pooled once per
//! second and start at second [`RECURRENCE_KERNEL_HALF`], because the
//! checkerboard kernel needs full context on both sides.
//!
//! # Layout
//! `values` is frame-major: `values[t * dimensions + d]` is feature `d` of
//! frame `t`. `values.len()` is always a multiple of `dimensions` and may be
//! zero when the window is too short for the descriptor. All stored values are
//! finite; unavailable content is an empty `values` vector or a `None`
//! `extra_scalars` entry, never NaN.
//!
//! # Memory
//! The extractor retains only per-frame band features (O(frames x bands) f32,
//! bounded by the window length) plus one transient FFT spectrum. Nothing
//! quadratic in the sample count is materialized; the recurrence matrix is
//! computed on once-per-second pooled chroma.

use std::f64::consts::{PI, TAU};

use crate::concepts::ConceptValue;
use crate::dsp;

/// Analysis FFT size (Hann window, 1024 samples).
pub const FFT_SIZE: usize = 1024;
/// Frame hop for all FFT-rate sequences, in samples.
pub const FFT_HOP: usize = 512;
/// Number of mel filterbank bands.
pub const MEL_BANDS: usize = 40;
/// Number of retained MFCC coefficients (DCT-II of the log-mel energies).
pub const MFCC_COUNT: usize = 13;
/// Spectral shape layout: [centroid_hz, spread_hz, skew, excess kurtosis, frame power dBFS].
pub const SPECTRAL_SHAPE_DIMENSIONS: usize = 5;
/// Log-spaced tempo bins between [`TEMPO_BPM_MIN`] and [`TEMPO_BPM_MAX`] BPM.
pub const TEMPOGRAM_BINS: usize = 96;
pub const TEMPO_BPM_MIN: f64 = 30.0;
pub const TEMPO_BPM_MAX: f64 = 300.0;
/// Log-spaced modulation-frequency bins between 0.5 Hz and 16 Hz.
pub const MODULATION_BINS: usize = 32;
pub const MODULATION_HZ_MIN: f64 = 0.5;
pub const MODULATION_HZ_MAX: f64 = 16.0;
/// Chroma analysis window in samples (171 ms at 48 kHz).
pub const CHROMA_FRAME_SIZE: usize = 8_192;
/// Chroma frame hop in samples (non-overlapping).
pub const CHROMA_HOP: usize = 8_192;
pub const CHROMA_PITCH_CLASSES: usize = 12;
/// Harte tonal centroid dimensions (three fifths/thirds circle pairs).
pub const TONAL_CENTROID_DIMENSIONS: usize = 6;
/// Recurrence features pool chroma frames into [`RECURRENCE_POOL_SECONDS`].
pub const RECURRENCE_POOL_SECONDS: f64 = 1.0;
/// Half-width of the checkerboard novelty kernel in pooled seconds.
pub const RECURRENCE_KERNEL_HALF: usize = 4;

const LOG_ENERGY_FLOOR: f64 = 1e-10;

pub const SEQUENCE_MFCC: &str = "mfcc";
pub const SEQUENCE_MFCC_DELTA: &str = "mfcc_delta";
pub const SEQUENCE_MFCC_DELTA2: &str = "mfcc_delta2";
pub const SEQUENCE_LOG_MEL: &str = "log_mel";
pub const SEQUENCE_BARK_ENERGY: &str = "bark_band_energy";
pub const SEQUENCE_BARK_FLUX: &str = "bark_flux";
pub const SEQUENCE_SPECTRAL_SHAPE: &str = "spectral_shape";
pub const SEQUENCE_ONSET_ENVELOPE: &str = "onset_envelope";
pub const SEQUENCE_CHROMA: &str = "chroma";
pub const SEQUENCE_TONAL_CENTROID: &str = "tonal_centroid";
pub const SEQUENCE_TEMPOGRAM: &str = "tempogram";
pub const SEQUENCE_MODULATION_DFT: &str = "modulation_dft";
pub const SEQUENCE_RECURRENCE_NOVELTY: &str = "recurrence_novelty";

pub const METHOD_MFCC: &str = "mel-log-dct2-mfcc-v1";
pub const METHOD_MFCC_DELTA: &str = "mel-log-dct2-delta-v1";
pub const METHOD_MFCC_DELTA2: &str = "mel-log-dct2-delta2-v1";
pub const METHOD_LOG_MEL: &str = "mel-band-log-energy-v1";
pub const METHOD_BARK_ENERGY: &str = "bark-band-digital-energy-v1";
pub const METHOD_BARK_FLUX: &str = "bark-band-rectified-log-flux-v1";
pub const METHOD_SPECTRAL_SHAPE: &str = "spectral-shape-moments-v1";
pub const METHOD_ONSET_ENVELOPE: &str = "mel-flux-onset-envelope-v1";
pub const METHOD_CHROMA: &str = "whitened-log-peak-chroma-v2";
pub const METHOD_TONAL_CENTROID: &str = "harte-six-dim-tonal-centroid-v1";
pub const METHOD_TEMPOGRAM: &str = "onset-autocorrelation-tempogram-v1";
pub const METHOD_MODULATION_DFT: &str = "mel-envelope-modulation-dft-v1";
pub const METHOD_RECURRENCE_NOVELTY: &str = "chroma-recurrence-checkerboard-v1";
pub const METHOD_ONSET_PEAK_IOI: &str = "onset-peak-ioi-v1";

pub const SCALAR_FRAME_POWER_DB_MEAN: &str = "frame_power_dbfs_mean";
pub const SCALAR_SPECTRAL_SKEW_MEAN: &str = "spectral_skew_mean";
pub const SCALAR_SPECTRAL_KURTOSIS_MEAN: &str = "spectral_kurtosis_mean";
pub const SCALAR_ONSET_PEAK_RATE: &str = "onset_peak_rate";
pub const SCALAR_IOI_MEAN: &str = "ioi_mean_seconds";
pub const SCALAR_IOI_STD: &str = "ioi_std_seconds";
pub const SCALAR_IOI_CV: &str = "ioi_variability_cv";
pub const SCALAR_TEMPOGRAM_PEAK_BPM: &str = "tempogram_peak_bpm";
pub const SCALAR_TEMPOGRAM_STRENGTH: &str = "tempogram_strength";
pub const SCALAR_MODULATION_PEAK: &str = "modulation_dft_peak_ratio";
pub const SCALAR_NOVELTY_RATE: &str = "novelty_rate";
pub const SCALAR_RECURRENCE_MEDIAN_SIMILARITY: &str = "recurrence_median_similarity";

/// A fixed-dimension descriptor time series belonging to one analysis window.
///
/// See the module documentation for the exact timing and layout contract.
#[derive(Debug, Clone)]
pub struct DescriptorSequence {
    pub name: String,
    pub method: &'static str,
    pub hop_seconds: f64,
    pub dimensions: usize,
    /// Frame-major storage: `values[t * dimensions + d]`.
    pub values: Vec<f32>,
}

/// Everything `concepts::analyze_window` attaches beyond its fixed scalars.
#[derive(Debug, Clone)]
pub struct DescriptorBundle {
    /// One entry per descriptor; always the same set of names and dimensions
    /// for a given sample rate, with empty `values` when unavailable.
    pub sequences: Vec<DescriptorSequence>,
    /// Named summary scalars derived from the sequences (IOI statistics,
    /// tempogram peak, modulation peak, novelty and recurrence health).
    pub extra_scalars: Vec<(String, ConceptValue)>,
}

struct MelFilterbank {
    bands: Vec<Vec<(usize, f64)>>,
}

impl MelFilterbank {
    fn apply(&self, power: &[f64]) -> [f64; MEL_BANDS] {
        let mut energies = [0.0; MEL_BANDS];
        for (band, taps) in self.bands.iter().enumerate() {
            energies[band] = taps.iter().map(|(bin, weight)| power[*bin] * weight).sum();
        }
        energies
    }
}

/// Triangular mel filterbank over `bins` one-sided FFT bins (librosa-style
/// spacing derived from the standard 2595 log10 mel formula).
fn mel_filterbank(bins: usize, sample_rate: u32) -> MelFilterbank {
    let nyquist = f64::from(sample_rate) / 2.0;
    let hz = |mel: f64| 700.0 * (10f64.powf(mel / 2595.0) - 1.0);
    let mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).log10();
    let top_mel = mel(nyquist);
    let points: Vec<f64> = (0..MEL_BANDS + 2)
        .map(|index| hz(top_mel * index as f64 / (MEL_BANDS + 1) as f64))
        .collect();
    let bin_hz = nyquist / (bins - 1) as f64;
    let bands = points
        .windows(3)
        .map(|edges| {
            let mut taps = Vec::new();
            for bin in 0..bins {
                let frequency = bin as f64 * bin_hz;
                let weight = if frequency < edges[0] || frequency > edges[2] {
                    0.0
                } else if frequency <= edges[1] {
                    if edges[1] > edges[0] {
                        (frequency - edges[0]) / (edges[1] - edges[0])
                    } else {
                        1.0
                    }
                } else if edges[2] > edges[1] {
                    (edges[2] - frequency) / (edges[2] - edges[1])
                } else {
                    1.0
                };
                if weight > 0.0 {
                    taps.push((bin, weight));
                }
            }
            taps
        })
        .collect();
    MelFilterbank { bands }
}

/// Bin edges of consecutive Bark bands over the full Nyquist range. The
/// inverse scale is Traunmüller's 600*sinh(bark/6) approximation.
fn bark_edges(bins: usize, sample_rate: u32) -> Vec<usize> {
    let nyquist = f64::from(sample_rate) / 2.0;
    let bin_hz = nyquist / (bins - 1) as f64;
    let mut edges = vec![0];
    for bark in 1..=25 {
        let frequency = 600.0 * (bark as f64 / 6.0).sinh();
        if frequency >= nyquist {
            break;
        }
        edges.push(((frequency / bin_hz).round() as usize).clamp(1, bins - 1));
    }
    edges.push(bins - 1);
    edges.dedup();
    edges
}

fn log_space(min: f64, max: f64, count: usize) -> Vec<f64> {
    (0..count)
        .map(|index| {
            let fraction = if count <= 1 {
                0.0
            } else {
                index as f64 / (count - 1) as f64
            };
            min * (max / min).powf(fraction)
        })
        .collect()
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    match values.len() {
        0 => 0.0,
        length if length % 2 == 1 => values[length / 2],
        length => (values[length / 2 - 1] + values[length / 2]) / 2.0,
    }
}

fn scalar(
    name: &str,
    value: Option<f64>,
    quality: f32,
    method: &'static str,
) -> (String, ConceptValue) {
    (
        name.to_owned(),
        ConceptValue {
            value,
            measurement_quality: if value.is_some() { quality } else { 0.0 },
            method,
        },
    )
}

fn finite(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

/// First spectral-moment set over frequency for one frame, skipping DC.
/// Layout: [centroid_hz, spread_hz, skew, excess kurtosis, frame power dBFS].
fn spectral_shape(power: &[f64], bin_hz: f64, frame: &[f32]) -> [f64; SPECTRAL_SHAPE_DIMENSIONS] {
    let total: f64 = power[1..].iter().sum();
    let mean_square = frame
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        / frame.len().max(1) as f64;
    let power_dbfs = 10.0 * (mean_square + 1e-12).log10();
    if total <= 0.0 {
        return [0.0, 0.0, 0.0, 0.0, power_dbfs];
    }
    // power[1..] starts at FFT bin 1; every moment must use the true bin
    // frequency (index + 1), not the slice position.
    let spectrum: Vec<(f64, f64)> = power[1..]
        .iter()
        .enumerate()
        .map(|(index, power)| ((index + 1) as f64 * bin_hz, *power))
        .collect();
    let centroid = spectrum
        .iter()
        .map(|(frequency, power)| frequency * power)
        .sum::<f64>()
        / total;
    let central = |exponent: i32| {
        spectrum
            .iter()
            .map(|(frequency, power)| (frequency - centroid).powi(exponent) * power)
            .sum::<f64>()
            / total
    };
    let variance = central(2);
    let third = central(3);
    let fourth = central(4);
    let deviation = variance.sqrt();
    let skew = if deviation > 1e-12 {
        third / deviation.powi(3)
    } else {
        0.0
    };
    let kurtosis = if variance > 1e-24 {
        fourth / (variance * variance) - 3.0
    } else {
        0.0
    };
    [centroid, deviation, skew, kurtosis, power_dbfs]
}

/// Orthonormal DCT-II of the log-mel energies, keeping the first
/// [`MFCC_COUNT`] coefficients (coefficient 0 carries the overall energy).
fn dct_coefficients(log_mel: &[f64; MEL_BANDS], table: &[f64]) -> [f32; MFCC_COUNT] {
    let mut output = [0.0; MFCC_COUNT];
    for (coefficient, value) in output.iter_mut().enumerate() {
        let scale = if coefficient == 0 {
            1.0 / (MEL_BANDS as f64).sqrt()
        } else {
            (2.0 / MEL_BANDS as f64).sqrt()
        };
        let sum: f64 = (0..MEL_BANDS)
            .map(|band| log_mel[band] * table[coefficient * MEL_BANDS + band])
            .sum();
        *value = finite((scale * sum) as f32);
    }
    output
}

/// Regression delta along the frame axis with replicated edges. For a
/// constant series the delta is identically zero.
pub(crate) fn delta(values: &[f32], dimensions: usize) -> Vec<f32> {
    const HALF_WINDOW: usize = 2;
    let frames = values.len() / dimensions;
    let mut output = vec![0.0; values.len()];
    if frames == 0 {
        return output;
    }
    let normalization = 2.0 * (1..=HALF_WINDOW).map(|step| step * step).sum::<usize>() as f64;
    for frame in 0..frames {
        for dimension in 0..dimensions {
            let mut sum = 0.0;
            for step in 1..=HALF_WINDOW {
                let past = values[frame.saturating_sub(step) * dimensions + dimension];
                let future = values[(frame + step).min(frames - 1) * dimensions + dimension];
                sum += step as f64 * f64::from(future - past);
            }
            output[frame * dimensions + dimension] =
                ((sum / normalization) as f32).clamp(-1e6, 1e6);
        }
    }
    output
}

fn onset_peaks(onset: &[f32]) -> Vec<usize> {
    if onset.len() < 3 {
        return Vec::new();
    }
    let values: Vec<f64> = onset.iter().map(|value| f64::from(*value)).collect();
    let count = values.len() as f64;
    let mean = values.iter().sum::<f64>() / count;
    let deviation = (values
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / count)
        .sqrt();
    let mut sorted = values.clone();
    sorted.sort_by(f64::total_cmp);
    let median = sorted[sorted.len() / 2];
    // The median rule rejects noise on dense envelopes; the mean-plus-deviation
    // rule keeps sparse click-like envelopes where the median is zero.
    let threshold = (1.5 * median).max(mean + deviation);
    if threshold <= 0.0 {
        return Vec::new();
    }
    (1..onset.len() - 1)
        .filter(|&index| {
            f64::from(onset[index]) > threshold
                && onset[index] > onset[index - 1]
                && onset[index] >= onset[index + 1]
        })
        .collect()
}

/// (mean, standard deviation, coefficient of variation) of the inter-onset
/// intervals, in seconds, between consecutive detected onset peaks.
fn ioi_statistics(
    peaks: &[usize],
    frames_per_second: f64,
) -> (Option<f64>, Option<f64>, Option<f64>) {
    let intervals: Vec<f64> = peaks
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as f64 / frames_per_second)
        .collect();
    let Some(mean) =
        (!intervals.is_empty()).then(|| intervals.iter().sum::<f64>() / intervals.len() as f64)
    else {
        return (None, None, None);
    };
    let variance = intervals
        .iter()
        .map(|interval| (interval - mean).powi(2))
        .sum::<f64>()
        / intervals.len() as f64;
    let deviation = variance.sqrt();
    let variability = (mean > 0.0).then_some(deviation / mean);
    (Some(mean), Some(deviation), variability)
}

/// Normalized autocorrelation of the mean-removed onset envelope at
/// log-spaced BPM bins. Returns (values, peak bpm, peak strength).
fn tempogram(onset: &[f32], frames_per_second: f64) -> (Vec<f32>, Option<f64>, Option<f64>) {
    let length = onset.len();
    if length < 8 {
        return (Vec::new(), None, None);
    }
    let mean = onset.iter().map(|value| f64::from(*value)).sum::<f64>() / length as f64;
    let centered: Vec<f64> = onset.iter().map(|value| f64::from(*value) - mean).collect();
    let mut values = vec![0.0; TEMPOGRAM_BINS];
    let mut best: Option<(f64, f64)> = None;
    for (bin, bpm) in log_space(TEMPO_BPM_MIN, TEMPO_BPM_MAX, TEMPOGRAM_BINS)
        .into_iter()
        .enumerate()
    {
        let lag = (frames_per_second * 60.0 / bpm).round() as usize;
        if lag == 0 || lag >= length {
            continue;
        }
        let (mut dot, mut left, mut right) = (0.0, 0.0, 0.0);
        for index in 0..length - lag {
            dot += centered[index] * centered[index + lag];
            left += centered[index] * centered[index];
            right += centered[index + lag] * centered[index + lag];
        }
        if left <= 0.0 || right <= 0.0 {
            continue;
        }
        let strength = (dot / (left * right).sqrt()).clamp(0.0, 1.0);
        values[bin] = strength as f32;
        if best.is_none_or(|(_, current)| strength > current) {
            best = Some((bpm, strength));
        }
    }
    match best {
        Some((bpm, strength)) if strength > 0.0 => (values, Some(bpm), Some(strength)),
        _ => (values, None, None),
    }
}

/// Per-band DFT magnitude of the Hann-windowed, mean-removed log-mel energy
/// envelopes at log-spaced modulation frequencies. Values are normalized by
/// the L1 norm of each band's windowed envelope, making them scale-invariant.
/// Layout is band-major: `values[band * MODULATION_BINS + bin]`. Also returns
/// the peak mean-over-bands magnitude as a summary strength.
fn modulation_spectrum(
    log_mel: &[f32],
    frames: usize,
    frames_per_second: f64,
) -> (Vec<f32>, Option<f64>) {
    if frames < 4 {
        return (Vec::new(), None);
    }
    let frequencies = log_space(MODULATION_HZ_MIN, MODULATION_HZ_MAX, MODULATION_BINS);
    let window: Vec<f64> = (0..frames)
        .map(|index| 0.5 - 0.5 * (TAU * index as f64 / (frames - 1) as f64).cos())
        .collect();
    let mut values = vec![0.0; MEL_BANDS * MODULATION_BINS];
    let mut per_bin_mean = vec![0.0; MODULATION_BINS];
    for band in 0..MEL_BANDS {
        let envelope: Vec<f64> = (0..frames)
            .map(|frame| f64::from(log_mel[frame * MEL_BANDS + band]))
            .collect();
        let mean = envelope.iter().sum::<f64>() / frames as f64;
        let windowed: Vec<f64> = envelope
            .iter()
            .zip(&window)
            .map(|(value, weight)| (value - mean) * weight)
            .collect();
        let norm: f64 = windowed.iter().map(|value| value.abs()).sum();
        if norm <= 0.0 {
            continue;
        }
        for (bin, frequency) in frequencies.iter().enumerate() {
            let (mut real, mut imaginary) = (0.0, 0.0);
            for (index, value) in windowed.iter().enumerate() {
                let angle = TAU * frequency * index as f64 / frames_per_second;
                real += value * angle.cos();
                imaginary -= value * angle.sin();
            }
            let magnitude = ((real * real + imaginary * imaginary).sqrt() / norm).clamp(0.0, 1.0);
            values[band * MODULATION_BINS + bin] = magnitude as f32;
            per_bin_mean[bin] += magnitude / MEL_BANDS as f64;
        }
    }
    let strength = per_bin_mean
        .into_iter()
        .fold(None, |best: Option<f64>, value| {
            Some(best.map_or(value, |current| current.max(value)))
        })
        .filter(|value| *value > 0.0);
    (values, strength)
}

/// Once-per-second pooled chroma vectors over the full pooled timeline.
/// Seconds with zero chroma energy (silence) map to `None` so they are
/// excluded from recurrence statistics instead of masquerading as similarity
/// zero.
fn pooled_chroma(chroma: &[f32], hop_seconds: f64) -> Vec<Option<[f64; CHROMA_PITCH_CLASSES]>> {
    let frames = chroma.len() / CHROMA_PITCH_CLASSES;
    let mut pools: Vec<[f64; CHROMA_PITCH_CLASSES]> = Vec::new();
    let mut counts: Vec<usize> = Vec::new();
    for frame in 0..frames {
        let second = (frame as f64 * hop_seconds / RECURRENCE_POOL_SECONDS) as usize;
        if second >= pools.len() {
            pools.push([0.0; CHROMA_PITCH_CLASSES]);
            counts.push(0);
        }
        for (pool, value) in pools[second].iter_mut().enumerate() {
            *value += f64::from(chroma[frame * CHROMA_PITCH_CLASSES + pool]);
        }
        counts[second] += 1;
    }
    pools
        .iter()
        .zip(&counts)
        .map(|(pool, count)| {
            let mut vector = *pool;
            for value in &mut vector {
                *value /= (*count).max(1) as f64;
            }
            let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
            (norm > 0.0).then(|| {
                vector
                    .iter()
                    .map(|value| value / norm)
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap_or([0.0; CHROMA_PITCH_CLASSES])
            })
        })
        .collect()
}

/// Checkerboard-kernel novelty over the pooled-chroma cosine-similarity
/// matrix, plus the median off-diagonal similarity and the novelty peak rate
/// per measurable second of the curve. The output curve keeps one entry per
/// pooled second (offset by [`RECURRENCE_KERNEL_HALF`]); centers whose kernel
/// window touches a silent second emit 0.0 and are excluded from the peak
/// rate.
fn recurrence_features(chroma: &[f32], hop_seconds: f64) -> (Vec<f32>, Option<f64>, Option<f64>) {
    let pooled = pooled_chroma(chroma, hop_seconds);
    let count = pooled.len();
    if count < 2 {
        return (Vec::new(), None, None);
    }
    let mut matrix = vec![0.0; count * count];
    for left in 0..count {
        let Some(left_vector) = pooled.get(left).copied().flatten() else {
            continue;
        };
        for right in 0..count {
            let Some(right_vector) = pooled.get(right).copied().flatten() else {
                continue;
            };
            matrix[left * count + right] = left_vector
                .iter()
                .zip(right_vector)
                .map(|(left, right)| left * right)
                .sum::<f64>()
                .clamp(0.0, 1.0);
        }
    }
    let mut off_diagonal: Vec<f64> = (0..count)
        .flat_map(|left| {
            (0..count)
                .filter(|right| {
                    *right != left && pooled[left].is_some() && pooled[*right].is_some()
                })
                .map(|right| matrix[left * count + right])
                .collect::<Vec<_>>()
        })
        .collect();
    let median_similarity = (!off_diagonal.is_empty()).then(|| median(&mut off_diagonal));
    let half = RECURRENCE_KERNEL_HALF;
    if count < 2 * half {
        return (Vec::new(), median_similarity, None);
    }
    let kernel_area = (2 * half * 2 * half) as f64;
    let mut measurable = 0usize;
    let novelty: Vec<f32> = (half..=count - half)
        .map(|center| {
            if !(center - half..center + half).all(|second| pooled[second].is_some()) {
                return 0.0;
            }
            measurable += 1;
            let mut sum = 0.0;
            for left in center - half..center + half {
                for right in center - half..center + half {
                    let sign = if (left < center) == (right < center) {
                        1.0
                    } else {
                        -1.0
                    };
                    sum += sign * matrix[left * count + right];
                }
            }
            finite((sum / kernel_area) as f32)
        })
        .collect();
    let mut values: Vec<f64> = novelty.iter().map(|value| f64::from(*value)).collect();
    let threshold = 1.5 * median(&mut values);
    let peaks = novelty
        .iter()
        .enumerate()
        .filter(|(index, value)| {
            f64::from(**value) > threshold
                && **value > 0.0
                && (*index == 0 || novelty[index - 1] < **value)
                && (*index + 1 == novelty.len() || novelty[index + 1] <= **value)
        })
        .count() as f64;
    let rate = (measurable > 0).then(|| peaks / measurable as f64);
    (novelty, median_similarity, rate)
}

/// Compress relative to the local octave envelope and discount odd partials
/// supported by a stronger fundamental before folding into pitch classes.
pub(crate) fn chroma(
    samples: &[f32],
    sample_rate: u32,
    size: usize,
) -> Option<[f64; CHROMA_PITCH_CLASSES]> {
    if size == 0 || samples.len() < size {
        return None;
    }
    let mut result = [0.0; CHROMA_PITCH_CLASSES];
    let peaks: Vec<_> = dsp::peaks(samples, size, sample_rate)
        .into_iter()
        .filter(|(f, _)| (55.0..1050.0).contains(f))
        .collect();
    let maximum = peaks.iter().map(|p| p.1).fold(0., f64::max);
    for &(f, amp) in &peaks {
        let midi = (69. + 12. * (f / 440.).log2()).round() as usize;
        let mut envelope = maximum * 0.25;
        let mut weight = 1.;
        for &(g, other) in &peaks {
            if (0.707..1.414).contains(&(g / f)) {
                envelope += other;
            }
            if other > amp && [3., 5.].iter().any(|h| (g * h / f - 1.).abs() < 0.015) {
                weight = 0.15;
            }
        }
        result[midi % 12] += weight * (10. * amp / envelope).ln_1p();
    }
    let sum = result.iter().sum::<f64>();
    (sum > 0.0).then_some(result.map(|value| value / sum))
}

/// Harte six-dimensional tonal centroid of a normalized chroma vector.
/// Published mapping: consecutive (sin, cos) pairs on three circles - the
/// circle of fifths (7/6·pi per semitone, radius 1), the circle of minor
/// thirds (3/2·pi, radius 1) and the circle of major thirds (2/3·pi,
/// radius 0.5).
pub(crate) fn tonal_centroid(
    chroma: &[f64; CHROMA_PITCH_CLASSES],
) -> [f64; TONAL_CENTROID_DIMENSIONS] {
    const CIRCLES: [(f64, f64); 3] = [(7.0 / 6.0, 1.0), (3.0 / 2.0, 1.0), (2.0 / 3.0, 0.5)];
    let mut centroid = [0.0; TONAL_CENTROID_DIMENSIONS];
    for (pitch_class, energy) in chroma.iter().enumerate() {
        for (dimension, (multiple, radius)) in CIRCLES.iter().enumerate() {
            let angle = PI * multiple * pitch_class as f64;
            centroid[dimension * 2] += radius * energy * angle.sin();
            centroid[dimension * 2 + 1] += radius * energy * angle.cos();
        }
    }
    centroid
}

fn mean_dimension(values: &[f32], dimensions: usize, dimension: usize) -> Option<f64> {
    let frames = values.len() / dimensions;
    if frames == 0 {
        return None;
    }
    Some(
        values
            .iter()
            .skip(dimension)
            .step_by(dimensions)
            .map(|value| f64::from(*value))
            .sum::<f64>()
            / frames as f64,
    )
}

/// Extracts every raw DSP descriptor sequence and summary scalar for one
/// window of mono samples.
pub fn extract(samples: &[f32], sample_rate: u32, duration_seconds: f64) -> DescriptorBundle {
    let frames_per_second = f64::from(sample_rate) / FFT_HOP as f64;
    let bins = FFT_SIZE / 2 + 1;
    let filterbank = mel_filterbank(bins, sample_rate);
    let edges = bark_edges(bins, sample_rate);
    let bark_bands = edges.len() - 1;
    let dct_table: Vec<f64> = (0..MFCC_COUNT)
        .flat_map(|coefficient| {
            (0..MEL_BANDS).map(move |band| {
                (PI * coefficient as f64 * (band as f64 + 0.5) / MEL_BANDS as f64).cos()
            })
        })
        .collect();

    let mut log_mel_flat: Vec<f32> = Vec::new();
    let mut bark_flat: Vec<f32> = Vec::new();
    let mut shape_flat: Vec<f32> = Vec::new();
    let mut mfcc_flat: Vec<f32> = Vec::new();
    let mut start = 0;
    while start + FFT_SIZE <= samples.len() {
        if let Some(power) = dsp::power_spectrum(&samples[start..start + FFT_SIZE], FFT_SIZE) {
            let mel = filterbank.apply(&power);
            let log_mel: [f64; MEL_BANDS] = mel.map(|energy| (energy + LOG_ENERGY_FLOOR).ln());
            let mut bark = vec![0.0; bark_bands];
            for (band, value) in bark.iter_mut().enumerate() {
                let end = if band + 2 == edges.len() {
                    bins
                } else {
                    edges[band + 1]
                };
                *value = power[edges[band]..end].iter().sum();
            }
            let frame = &samples[start..start + FFT_SIZE];
            let shape = spectral_shape(&power, f64::from(sample_rate) / FFT_SIZE as f64, frame);
            let mfcc = dct_coefficients(&log_mel, &dct_table);
            log_mel_flat.extend(log_mel.iter().map(|value| finite(*value as f32)));
            bark_flat.extend(bark.iter().map(|value| finite(*value as f32)));
            shape_flat.extend(shape.iter().map(|value| finite(*value as f32)));
            mfcc_flat.extend(mfcc.iter().copied());
        }
        start += FFT_HOP;
    }
    let frames = log_mel_flat.len() / MEL_BANDS;
    let frame_hop = FFT_HOP as f64 / f64::from(sample_rate);

    // Rectified log-difference flux: mel bands sum into the onset envelope,
    // Bark bands keep their per-band flux.
    let mut onset = vec![0.0; frames];
    for frame in 1..frames {
        onset[frame] = (0..MEL_BANDS)
            .map(|band| {
                let current = log_mel_flat[frame * MEL_BANDS + band];
                let previous = log_mel_flat[(frame - 1) * MEL_BANDS + band];
                (current - previous).max(0.0)
            })
            .sum();
    }
    let mut bark_flux = vec![0.0; frames * bark_bands];
    for frame in 1..frames {
        for band in 0..bark_bands {
            let current = (bark_flat[frame * bark_bands + band] + LOG_ENERGY_FLOOR as f32).ln();
            let previous =
                (bark_flat[(frame - 1) * bark_bands + band] + LOG_ENERGY_FLOOR as f32).ln();
            bark_flux[frame * bark_bands + band] = finite((current - previous).max(0.0));
        }
    }
    let mfcc_delta = delta(&mfcc_flat, MFCC_COUNT);
    let mfcc_delta2 = delta(&mfcc_delta, MFCC_COUNT);
    let (tempogram_values, tempo_peak, tempo_strength) = tempogram(&onset, frames_per_second);
    let (modulation_values, modulation_strength) =
        modulation_spectrum(&log_mel_flat, frames, frames_per_second);

    // Chroma at the slower chroma rate drives the tonal and recurrence paths.
    // Silent frames are stored as all-zero rows so the frame index keeps
    // mapping to wall time; consumers treat zero rows as unavailable.
    let chroma_hop = CHROMA_HOP as f64 / f64::from(sample_rate);
    let mut chroma_flat: Vec<f32> = Vec::new();
    let mut tonal_flat: Vec<f32> = Vec::new();
    for frame in samples.chunks(CHROMA_FRAME_SIZE) {
        if frame.len() < CHROMA_FRAME_SIZE {
            break;
        }
        let chroma = chroma(frame, sample_rate, CHROMA_FRAME_SIZE).unwrap_or([0.0; 12]);
        chroma_flat.extend(chroma.iter().map(|value| finite(*value as f32)));
        tonal_flat.extend(
            tonal_centroid(&chroma)
                .iter()
                .map(|value| finite(*value as f32)),
        );
    }
    let (novelty, median_similarity, novelty_rate) = recurrence_features(&chroma_flat, chroma_hop);

    let peaks = onset_peaks(&onset);
    let (ioi_mean, ioi_std, ioi_cv) = ioi_statistics(&peaks, frames_per_second);
    let frame_quality = dsp::support(samples);
    let recurrence_quality = chroma_flat
        .chunks_exact(12)
        .filter(|c| c.iter().any(|&v| v > 0.))
        .count() as f32
        / (chroma_flat.len() / 12).max(1) as f32;
    let duration_guard = duration_seconds.max(1.0);
    let mut extra_scalars = Vec::with_capacity(12);
    for (name, value) in [
        (
            SCALAR_FRAME_POWER_DB_MEAN,
            mean_dimension(&shape_flat, SPECTRAL_SHAPE_DIMENSIONS, 4),
        ),
        (
            SCALAR_SPECTRAL_SKEW_MEAN,
            mean_dimension(&shape_flat, SPECTRAL_SHAPE_DIMENSIONS, 2),
        ),
        (
            SCALAR_SPECTRAL_KURTOSIS_MEAN,
            mean_dimension(&shape_flat, SPECTRAL_SHAPE_DIMENSIONS, 3),
        ),
    ] {
        extra_scalars.push(scalar(name, value, frame_quality, METHOD_SPECTRAL_SHAPE));
    }
    extra_scalars.push(scalar(
        SCALAR_ONSET_PEAK_RATE,
        (!peaks.is_empty()).then_some(peaks.len() as f64 / duration_guard),
        frame_quality,
        METHOD_ONSET_PEAK_IOI,
    ));
    for (name, value) in [
        (SCALAR_IOI_MEAN, ioi_mean),
        (SCALAR_IOI_STD, ioi_std),
        (SCALAR_IOI_CV, ioi_cv),
    ] {
        extra_scalars.push(scalar(name, value, frame_quality, METHOD_ONSET_PEAK_IOI));
    }
    extra_scalars.push(scalar(
        SCALAR_TEMPOGRAM_PEAK_BPM,
        tempo_peak,
        frame_quality,
        METHOD_TEMPOGRAM,
    ));
    extra_scalars.push(scalar(
        SCALAR_TEMPOGRAM_STRENGTH,
        tempo_strength,
        frame_quality,
        METHOD_TEMPOGRAM,
    ));
    extra_scalars.push(scalar(
        SCALAR_MODULATION_PEAK,
        modulation_strength,
        frame_quality,
        METHOD_MODULATION_DFT,
    ));
    extra_scalars.push(scalar(
        SCALAR_NOVELTY_RATE,
        novelty_rate,
        recurrence_quality,
        METHOD_RECURRENCE_NOVELTY,
    ));
    extra_scalars.push(scalar(
        SCALAR_RECURRENCE_MEDIAN_SIMILARITY,
        median_similarity,
        recurrence_quality,
        METHOD_RECURRENCE_NOVELTY,
    ));

    let mut sequences = vec![
        DescriptorSequence {
            name: SEQUENCE_MFCC.to_owned(),
            method: METHOD_MFCC,
            hop_seconds: frame_hop,
            dimensions: MFCC_COUNT,
            values: mfcc_flat,
        },
        DescriptorSequence {
            name: SEQUENCE_MFCC_DELTA.to_owned(),
            method: METHOD_MFCC_DELTA,
            hop_seconds: frame_hop,
            dimensions: MFCC_COUNT,
            values: mfcc_delta,
        },
        DescriptorSequence {
            name: SEQUENCE_MFCC_DELTA2.to_owned(),
            method: METHOD_MFCC_DELTA2,
            hop_seconds: frame_hop,
            dimensions: MFCC_COUNT,
            values: mfcc_delta2,
        },
        DescriptorSequence {
            name: SEQUENCE_LOG_MEL.to_owned(),
            method: METHOD_LOG_MEL,
            hop_seconds: frame_hop,
            dimensions: MEL_BANDS,
            values: log_mel_flat,
        },
        DescriptorSequence {
            name: SEQUENCE_BARK_ENERGY.to_owned(),
            method: METHOD_BARK_ENERGY,
            hop_seconds: frame_hop,
            dimensions: bark_bands,
            values: bark_flat,
        },
        DescriptorSequence {
            name: SEQUENCE_BARK_FLUX.to_owned(),
            method: METHOD_BARK_FLUX,
            hop_seconds: frame_hop,
            dimensions: bark_bands,
            values: bark_flux,
        },
        DescriptorSequence {
            name: SEQUENCE_SPECTRAL_SHAPE.to_owned(),
            method: METHOD_SPECTRAL_SHAPE,
            hop_seconds: frame_hop,
            dimensions: SPECTRAL_SHAPE_DIMENSIONS,
            values: shape_flat,
        },
        DescriptorSequence {
            name: SEQUENCE_ONSET_ENVELOPE.to_owned(),
            method: METHOD_ONSET_ENVELOPE,
            hop_seconds: frame_hop,
            dimensions: 1,
            values: onset.into_iter().map(finite).collect(),
        },
        DescriptorSequence {
            name: SEQUENCE_CHROMA.to_owned(),
            method: METHOD_CHROMA,
            hop_seconds: chroma_hop,
            dimensions: CHROMA_PITCH_CLASSES,
            values: chroma_flat,
        },
        DescriptorSequence {
            name: SEQUENCE_TONAL_CENTROID.to_owned(),
            method: METHOD_TONAL_CENTROID,
            hop_seconds: chroma_hop,
            dimensions: TONAL_CENTROID_DIMENSIONS,
            values: tonal_flat,
        },
        DescriptorSequence {
            name: SEQUENCE_TEMPOGRAM.to_owned(),
            method: METHOD_TEMPOGRAM,
            hop_seconds: duration_seconds,
            dimensions: TEMPOGRAM_BINS,
            values: tempogram_values.into_iter().map(finite).collect(),
        },
        DescriptorSequence {
            name: SEQUENCE_MODULATION_DFT.to_owned(),
            method: METHOD_MODULATION_DFT,
            hop_seconds: duration_seconds,
            dimensions: MEL_BANDS * MODULATION_BINS,
            values: modulation_values.into_iter().map(finite).collect(),
        },
        DescriptorSequence {
            name: SEQUENCE_RECURRENCE_NOVELTY.to_owned(),
            method: METHOD_RECURRENCE_NOVELTY,
            hop_seconds: RECURRENCE_POOL_SECONDS,
            dimensions: 1,
            values: novelty,
        },
    ];
    sequences.shrink_to_fit();
    DescriptorBundle {
        sequences,
        extra_scalars,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_RATE: u32 = 48_000;

    fn sine(frequency: f64, seconds: f64) -> Vec<f32> {
        (0..(seconds * SAMPLE_RATE as f64) as usize)
            .map(|index| (TAU * frequency * index as f64 / SAMPLE_RATE as f64).sin() as f32 * 0.5)
            .collect()
    }

    fn sequence<'bundle>(
        bundle: &'bundle DescriptorBundle,
        name: &str,
    ) -> &'bundle DescriptorSequence {
        bundle
            .sequences
            .iter()
            .find(|sequence| sequence.name == name)
            .unwrap_or_else(|| panic!("missing sequence {name}"))
    }

    fn assert_finite(bundle: &DescriptorBundle) {
        for sequence in &bundle.sequences {
            assert_eq!(sequence.values.len() % sequence.dimensions, 0);
            assert!(
                sequence.values.iter().all(|value| value.is_finite()),
                "non-finite value in {}",
                sequence.name
            );
        }
        for (name, concept) in &bundle.extra_scalars {
            assert!(
                concept.value.is_none_or(|value| value.is_finite()),
                "{name}"
            );
        }
    }

    #[test]
    fn delta_is_zero_for_constant_series_and_signed_for_a_ramp() {
        let constant = vec![3.0_f32; 5 * 2];
        assert!(delta(&constant, 2).iter().all(|value| *value == 0.0));
        let ramp: Vec<f32> = (0..20).map(|index| index as f32).collect();
        let deltas = delta(&ramp, 1);
        // Frames at least HALF_WINDOW away from an edge regress the true
        // slope; the first and last frames use replicated neighbors, so they
        // shrink toward the interior by design.
        assert!(
            deltas[2..18]
                .iter()
                .all(|value| (*value - 1.0).abs() < 1e-6)
        );
        assert!(deltas[0] > 0.0 && deltas[0] < 1.0);
        assert!(deltas[19] > 0.0 && deltas[19] < 1.0);
    }

    #[test]
    fn log_mel_energy_peaks_in_the_band_containing_the_tone() {
        let samples = sine(1_000.0, 1.0);
        let bundle = extract(&samples, SAMPLE_RATE, 1.0);
        let log_mel = sequence(&bundle, SEQUENCE_LOG_MEL);
        let frames = log_mel.values.len() / MEL_BANDS;
        assert!(frames >= 90);
        let mut mean = [0.0; MEL_BANDS];
        for frame in 0..frames {
            for (band, mean_band) in mean.iter_mut().enumerate() {
                *mean_band += f64::from(log_mel.values[frame * MEL_BANDS + band]);
            }
        }
        let observed = mean
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .unwrap()
            .0;
        let filterbank = mel_filterbank(FFT_SIZE / 2 + 1, SAMPLE_RATE);
        let bin_hz = f64::from(SAMPLE_RATE) / FFT_SIZE as f64;
        let tone_bin = (1_000.0 / bin_hz).round() as usize;
        let expected = filterbank
            .bands
            .iter()
            .enumerate()
            .max_by(|left, right| {
                let weight = |taps: &Vec<(usize, f64)>| {
                    taps.iter()
                        .find(|(bin, _)| *bin == tone_bin)
                        .map(|(_, weight)| *weight)
                        .unwrap_or(0.0)
                };
                weight(left.1).total_cmp(&weight(right.1))
            })
            .unwrap()
            .0;
        assert_eq!(observed, expected, "1 kHz tone landed in band {observed}");
    }

    #[test]
    fn bark_digital_energy_separates_low_and_high_tones() {
        let band_peak = |samples: &[f32]| {
            let bundle = extract(samples, SAMPLE_RATE, 1.0);
            let bark = sequence(&bundle, SEQUENCE_BARK_ENERGY);
            let bands = bark.dimensions;
            let frames = bark.values.len() / bands;
            let mut mean = vec![0.0; bands];
            for frame in 0..frames {
                for (band, mean_band) in mean.iter_mut().enumerate() {
                    *mean_band += f64::from(bark.values[frame * bands + band]);
                }
            }
            mean.iter()
                .enumerate()
                .max_by(|left, right| left.1.total_cmp(right.1))
                .unwrap()
                .0
        };
        let low = band_peak(&sine(100.0, 1.0));
        let high = band_peak(&sine(4_000.0, 1.0));
        assert!(low <= 2, "100 Hz peaked in band {low}");
        assert!(high >= 15, "4 kHz peaked in band {high}");
        assert!(high > low);
    }

    #[test]
    fn silence_produces_finite_descriptors_and_no_rhythmic_claims() {
        let bundle = extract(&vec![0.0; SAMPLE_RATE as usize * 2], SAMPLE_RATE, 2.0);
        assert_finite(&bundle);
        let names: Vec<_> = bundle.sequences.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names.len(), 13);
        for name in [
            SCALAR_IOI_MEAN,
            SCALAR_IOI_STD,
            SCALAR_IOI_CV,
            SCALAR_TEMPOGRAM_PEAK_BPM,
            SCALAR_TEMPOGRAM_STRENGTH,
            SCALAR_NOVELTY_RATE,
        ] {
            let entry = bundle
                .extra_scalars
                .iter()
                .find(|(key, _)| key == name)
                .unwrap_or_else(|| panic!("missing scalar {name}"));
            assert!(entry.1.value.is_none(), "silence claimed {name}");
        }
        let mfcc = sequence(&bundle, SEQUENCE_MFCC);
        assert!(mfcc.values.len() / MFCC_COUNT >= 90);
    }

    #[test]
    fn short_input_is_safe() {
        let bundle = extract(&vec![0.25; 100], SAMPLE_RATE, 0.0);
        assert_finite(&bundle);
        assert!(
            bundle
                .sequences
                .iter()
                .all(|sequence| sequence.values.is_empty())
        );
        assert!(
            bundle
                .extra_scalars
                .iter()
                .all(|(_, concept)| concept.value.is_none())
        );
    }

    #[test]
    fn click_track_yields_ioi_tempogram_and_modulation_peaks() {
        let sample_rate = 8_000_u32;
        let mut samples = vec![0.0; sample_rate as usize * 10];
        for index in (0..samples.len()).step_by(sample_rate as usize / 2) {
            for (offset, sample) in samples[index..].iter_mut().take(32).enumerate() {
                *sample = 1.0 - offset as f32 / 32.0;
            }
        }
        let bundle = extract(&samples, sample_rate, 10.0);
        assert_finite(&bundle);
        let scalar = |name: &str| {
            bundle
                .extra_scalars
                .iter()
                .find(|(key, _)| key == name)
                .unwrap_or_else(|| panic!("missing scalar {name}"))
                .1
                .value
        };
        let ioi_mean = scalar(SCALAR_IOI_MEAN).unwrap();
        assert!((0.45..0.55).contains(&ioi_mean), "ioi mean={ioi_mean}");
        let cv = scalar(SCALAR_IOI_CV).unwrap();
        assert!(cv < 0.3, "ioi cv={cv}");
        let bpm = scalar(SCALAR_TEMPOGRAM_PEAK_BPM).unwrap();
        assert!((105.0..=135.0).contains(&bpm), "tempogram peak={bpm}");
        let modulation = sequence(&bundle, SEQUENCE_MODULATION_DFT);
        assert_eq!(modulation.dimensions, MEL_BANDS * MODULATION_BINS);
        let bins = log_space(MODULATION_HZ_MIN, MODULATION_HZ_MAX, MODULATION_BINS);
        let nearest = |frequency: f64| {
            bins.iter()
                .enumerate()
                .min_by(|left, right| {
                    (left.1 - frequency)
                        .abs()
                        .total_cmp(&(right.1 - frequency).abs())
                })
                .unwrap()
                .0
        };
        let band_mean = |bin: usize| {
            (0..MEL_BANDS)
                .map(|band| f64::from(modulation.values[band * MODULATION_BINS + bin]))
                .sum::<f64>()
                / MEL_BANDS as f64
        };
        assert!(
            band_mean(nearest(2.0)) > band_mean(nearest(0.5)),
            "2 Hz click rate not dominant in the modulation DFT"
        );
    }

    #[test]
    fn recurrence_novelty_peaks_at_the_chroma_change() {
        let sample_rate = 8_000_u32;
        let half = sample_rate as usize * 10;
        let mut samples = vec![0.0; half * 2];
        for (index, sample) in samples.iter_mut().enumerate() {
            let time = index as f64 / sample_rate as f64;
            let frequency = if index < half { 440.0 } else { 554.37 };
            *sample = (TAU * frequency * time).sin() as f32 * 0.4;
        }
        let bundle = extract(&samples, sample_rate, 20.0);
        assert_finite(&bundle);
        let novelty = sequence(&bundle, SEQUENCE_RECURRENCE_NOVELTY);
        assert!(novelty.values.len() >= 8, "novelty={:?}", novelty.values);
        let peak = novelty
            .values
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .unwrap()
            .0;
        // Pooled second 0 of the curve is window second RECURRENCE_KERNEL_HALF;
        // the chroma change sits near window second 10.
        let curve_start = RECURRENCE_KERNEL_HALF as f64;
        let peak_second = curve_start + peak as f64;
        assert!(
            (8.0..=13.0).contains(&peak_second),
            "novelty peaked at second {peak_second}"
        );
        let similarity = bundle
            .extra_scalars
            .iter()
            .find(|(key, _)| key == SCALAR_RECURRENCE_MEDIAN_SIMILARITY)
            .unwrap()
            .1
            .value;
        assert!(similarity.is_some_and(|value| (0.0..=1.0).contains(&value)));
        let maximum = novelty.values.iter().cloned().fold(f32::MIN, f32::max);
        let minimum = novelty.values.iter().cloned().fold(f32::MAX, f32::min);
        assert!(f64::from(maximum) > 3.0 * f64::from(minimum));
    }

    #[test]
    fn spectral_shape_moments_use_true_bin_frequencies() {
        // Unit test on synthetic spectra: bin_hz is normalized to 1.0, so the
        // index of each nonzero entry IS its true frequency. The slice starts
        // at FFT bin 1, and every central moment must account for that offset.
        let frame = vec![0.0_f32; FFT_SIZE];
        let mut single = vec![0.0; FFT_SIZE / 2 + 1];
        single[10] = 1.0;
        let shape = spectral_shape(&single, 1.0, &frame);
        assert!((shape[0] - 10.0).abs() < 1e-9, "centroid={}", shape[0]);
        assert!(shape[1].abs() < 1e-9, "spread={}", shape[1]);
        assert!(shape[2].abs() < 1e-9, "skew={}", shape[2]);
        assert!(shape[3].abs() < 1e-9, "kurtosis={}", shape[3]);
        let mut pair = vec![0.0; FFT_SIZE / 2 + 1];
        pair[10] = 0.5;
        pair[14] = 0.5;
        let shape = spectral_shape(&pair, 1.0, &frame);
        assert!((shape[0] - 12.0).abs() < 1e-9, "centroid={}", shape[0]);
        // Two bins at +-2 around the mean: variance 4. Using slice positions
        // (bins 9 and 13 around mean 11) would give variance 5 instead.
        assert!((shape[1] - 2.0).abs() < 1e-9, "spread={}", shape[1]);
        assert!(shape[2].abs() < 1e-9, "skew={}", shape[2]);
        // A two-point distribution has kurtosis 1, i.e. excess -2.
        assert!((shape[3] + 2.0).abs() < 1e-9, "kurtosis={}", shape[3]);
    }

    #[test]
    fn tonal_centroid_third_circles_project_onto_their_own_pairs() {
        // Published Harte mapping: frequencies [7/6, 3/2, 2/3]*pi with radii
        // [1, 1, 0.5]. Pitch classes a major third apart coincide on the
        // 3/2-pi circle; classes a minor third apart coincide on the 2/3-pi
        // circle, which carries the 0.5 radius.
        let magnitude = |centroid: &[f64; TONAL_CENTROID_DIMENSIONS], pair: usize| {
            (centroid[pair] * centroid[pair] + centroid[pair + 1] * centroid[pair + 1]).sqrt()
        };
        let uniform = |classes: &[usize]| {
            let mut chroma = [0.0; CHROMA_PITCH_CLASSES];
            for &class in classes {
                chroma[class] = 1.0 / classes.len() as f64;
            }
            chroma
        };
        // Major-thirds cluster {0,4,8} collapses onto the 3/2-pi pair.
        let major = tonal_centroid(&uniform(&[0, 4, 8]));
        assert!((magnitude(&major, 2) - 1.0).abs() < 1e-9);
        assert!(magnitude(&major, 4) < 1e-9);
        // Minor-thirds cluster {0,3,6,9} collapses onto the final 2/3-pi
        // pair, scaled by its 0.5 radius.
        let minor = tonal_centroid(&uniform(&[0, 3, 6, 9]));
        assert!((magnitude(&minor, 4) - 0.5).abs() < 1e-9);
        assert!(magnitude(&minor, 2) < 1e-9);
    }

    #[test]
    fn singleton_pitch_class_reveals_the_published_circle_radii() {
        let mut chroma = [0.0; CHROMA_PITCH_CLASSES];
        chroma[0] = 1.0;
        let centroid = tonal_centroid(&chroma);
        let magnitude = |pair: usize| {
            (centroid[pair] * centroid[pair] + centroid[pair + 1] * centroid[pair + 1]).sqrt()
        };
        assert!((magnitude(0) - 1.0).abs() < 1e-9);
        assert!((magnitude(2) - 1.0).abs() < 1e-9);
        assert!(
            (magnitude(4) - 0.5).abs() < 1e-9,
            "third pair magnitude is not 0.5"
        );
    }

    #[test]
    fn chroma_sequence_preserves_the_timeline_across_silent_frames() {
        let sample_rate = 8_000_u32;
        let tone = |frequency: f64, seconds: f64, amplitude: f32| {
            (0..(seconds * sample_rate as f64) as usize)
                .map(|index| {
                    (TAU * frequency * index as f64 / sample_rate as f64).sin() as f32 * amplitude
                })
                .collect::<Vec<f32>>()
        };
        let mut samples = vec![0.0; sample_rate as usize * 10];
        samples.extend(tone(440.0, 10.0, 0.4));
        samples.extend(tone(554.37, 10.0, 0.4));
        let bundle = extract(&samples, sample_rate, 30.0);
        assert_finite(&bundle);

        // 10 s of silence at the top: those chroma frames must still exist as
        // all-zero rows (288 000 / 8 192 = 29 non-overlapping frames total).
        let chroma = sequence(&bundle, SEQUENCE_CHROMA);
        assert_eq!(chroma.values.len() / CHROMA_PITCH_CLASSES, 29);
        let frame = |index: usize| &chroma.values[index * 12..(index + 1) * 12];
        assert!(frame(0).iter().all(|value| *value == 0.0));
        // Frame 8 ([8.19, 9.22) s) is the last fully silent one; frame 9
        // straddles the 10 s boundary and already contains the 440 Hz tone.
        assert!(frame(8).iter().all(|value| *value == 0.0));
        assert!(frame(10).iter().any(|value| *value > 0.0));
        let tonal = sequence(&bundle, SEQUENCE_TONAL_CENTROID);
        assert_eq!(tonal.values.len() / TONAL_CENTROID_DIMENSIONS, 29);

        // Recurrence: silent seconds are unavailable, not similarity zero.
        let similarity = bundle
            .extra_scalars
            .iter()
            .find(|(key, _)| key == SCALAR_RECURRENCE_MEDIAN_SIMILARITY)
            .unwrap()
            .1
            .value;
        assert!(similarity.is_some_and(|value| (0.0..=1.0).contains(&value)));
        // Pooled seconds: 0-8 silent, 9 straddles the 10 s boundary, 10-18 the
        // 440 Hz tone, 19 straddles the 20 s boundary (a mixed vector), and
        // 20-28 the 554 Hz tone (chroma hop is 1.024 s at this rate). The
        // curve keeps one entry per pooled second from
        // RECURRENCE_KERNEL_HALF on: centers whose kernel touches a silent
        // second emit 0.0, and the checkerboard peaks once the right half is
        // fully post-change at center 20, i.e. curve index 20 - 4 = 16.
        let novelty = sequence(&bundle, SEQUENCE_RECURRENCE_NOVELTY);
        assert_eq!(novelty.values.len(), 29 - 2 * RECURRENCE_KERNEL_HALF + 1);
        assert_eq!(novelty.values[0], 0.0);
        assert_eq!(novelty.values[5], 0.0);
        let peak = novelty
            .values
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .unwrap()
            .0;
        assert_eq!(peak, 16, "novelty curve: {:?}", novelty.values);
        // Peak rate is measured per measurable second, not per silent second.
        let rate = bundle
            .extra_scalars
            .iter()
            .find(|(key, _)| key == SCALAR_NOVELTY_RATE)
            .unwrap()
            .1
            .value;
        assert!(rate.is_some_and(|value| value > 0.0));
    }

    #[test]
    fn mixed_signal_sequences_have_consistent_layout_and_timing() {
        let samples: Vec<f32> = sine(440.0, 3.0)
            .iter()
            .zip(sine(2_500.0, 3.0))
            .map(|(left, right)| left * 0.6 + right * 0.4)
            .collect();
        let bundle = extract(&samples, SAMPLE_RATE, 3.0);
        assert_finite(&bundle);
        let fft_hop_seconds = FFT_HOP as f64 / SAMPLE_RATE as f64;
        for name in [
            SEQUENCE_MFCC,
            SEQUENCE_MFCC_DELTA,
            SEQUENCE_MFCC_DELTA2,
            SEQUENCE_LOG_MEL,
            SEQUENCE_BARK_ENERGY,
            SEQUENCE_BARK_FLUX,
            SEQUENCE_SPECTRAL_SHAPE,
            SEQUENCE_ONSET_ENVELOPE,
        ] {
            let sequence = sequence(&bundle, name);
            assert!(
                (sequence.hop_seconds - fft_hop_seconds).abs() < 1e-12,
                "{name}"
            );
            let frames = sequence.values.len() / sequence.dimensions;
            assert!(frames >= 250, "{name} produced {frames} frames");
        }
        // All FFT-rate sequences must share the same frame count.
        let mfcc_frames = sequence(&bundle, SEQUENCE_MFCC).values.len() / MFCC_COUNT;
        for name in [
            SEQUENCE_MFCC_DELTA,
            SEQUENCE_MFCC_DELTA2,
            SEQUENCE_LOG_MEL,
            SEQUENCE_BARK_ENERGY,
            SEQUENCE_BARK_FLUX,
            SEQUENCE_SPECTRAL_SHAPE,
            SEQUENCE_ONSET_ENVELOPE,
        ] {
            let sequence = sequence(&bundle, name);
            assert_eq!(
                sequence.values.len() / sequence.dimensions,
                mfcc_frames,
                "{name}"
            );
        }
        let tempogram = sequence(&bundle, SEQUENCE_TEMPOGRAM);
        assert_eq!(tempogram.dimensions, TEMPOGRAM_BINS);
        assert_eq!(tempogram.values.len(), TEMPOGRAM_BINS);
        let modulation = sequence(&bundle, SEQUENCE_MODULATION_DFT);
        assert_eq!(modulation.values.len(), MEL_BANDS * MODULATION_BINS);
    }
}
