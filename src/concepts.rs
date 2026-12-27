use crate::audio::{AnalysisChannelLayout, AudioBuffer};
use crate::descriptors::{self, DescriptorSequence, tonal_centroid};
use crate::dsp;

/// v1.3 replaces the bogus temporal scalars (a 3-coefficient DCT of the log
/// spectrum branded "mfcc_*", and energy derivatives branded
/// "tempogram/ioi/modulation/novelty") with real descriptor sequences and
/// `extra_scalars`. Rows stored under earlier versions are incompatible and
/// must be re-analyzed.
pub const FEATURE_VERSION: &str = "explicit-v1.5";
pub const WINDOW_SECONDS: u32 = 30;

#[derive(Debug, Clone)]
pub struct ConceptValue {
    pub value: Option<f64>,
    /// Extractor health signal, not a probability or semantic interpretation.
    pub measurement_quality: f32,
    pub method: &'static str,
}

#[derive(Debug, Clone)]
pub struct WindowConcepts {
    pub start_seconds: f64,
    pub duration_seconds: f64,
    pub loudness_dbfs: ConceptValue,
    pub dynamics_db: ConceptValue,
    pub rhythmic_activity_onsets_per_second: ConceptValue,
    pub tempo_bpm: ConceptValue,
    pub beat_path_bpm: ConceptValue,
    pub beat_path_interval_consistency: ConceptValue,
    pub pulse_clarity: ConceptValue,
    pub brightness_hz: ConceptValue,
    pub roughness: ConceptValue,
    pub mode: ConceptValue,
    pub tonal_clarity: ConceptValue,
    pub tonal_movement: ConceptValue,
    pub rms: ConceptValue,
    pub zcr: ConceptValue,
    pub crest_factor: ConceptValue,
    pub spectral_spread_hz: ConceptValue,
    pub spectral_rolloff_hz: ConceptValue,
    pub spectral_flatness: ConceptValue,
    pub spectral_slope: ConceptValue,
    pub spectral_contrast: ConceptValue,
    pub chroma_concentration: ConceptValue,
    /// Named summary scalars beyond the fixed fields (frame energy, spectral
    /// skew/kurtosis means, IOI statistics, tempogram peak, modulation peak,
    /// novelty rate, recurrence similarity). Names are stable identifiers
    /// documented in `crate::descriptors`.
    pub extra_scalars: Vec<(String, ConceptValue)>,
    /// Raw DSP descriptor sequences for this window (MFCCs and deltas,
    /// log-mel and Bark band energies, spectral shape, onset envelope,
    /// chroma, tonal centroid, tempogram, modulation DFT, recurrence
    /// novelty). Timing and layout are documented on `DescriptorSequence`.
    pub sequences: Vec<DescriptorSequence>,
}

fn unavailable(method: &'static str) -> ConceptValue {
    ConceptValue {
        value: None,
        measurement_quality: 0.0,
        method,
    }
}

fn frame_statistics(samples: &[f32], sample_rate: u32) -> [ConceptValue; 9] {
    if samples.is_empty() {
        return [
            unavailable("rms-v1"),
            unavailable("zero-crossing-rate-v1"),
            unavailable("crest-factor-v1"),
            unavailable("spectral-spread-hz-v1"),
            unavailable("spectral-rolloff-hz-v1"),
            unavailable("spectral-flatness-v1"),
            unavailable("spectral-slope-v1"),
            unavailable("spectral-contrast-v1"),
            unavailable("chroma-concentration-v1"),
        ];
    }
    let support = dsp::support(samples);
    let rms = (samples
        .iter()
        .map(|x| f64::from(*x) * f64::from(*x))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt();
    let peak = samples
        .iter()
        .map(|x| f64::from(x.abs()))
        .fold(0.0, f64::max);
    let zcr = samples
        .windows(2)
        .filter(|w| w[0].is_sign_negative() != w[1].is_sign_negative())
        .count() as f64
        / samples.len() as f64;
    let Some(spectrum) = mean_spectrum(samples, sample_rate) else {
        return [
            ConceptValue {
                value: Some(rms),
                measurement_quality: support,
                method: "rms-v1",
            },
            ConceptValue {
                value: Some(zcr),
                measurement_quality: support,
                method: "zero-crossing-rate-v1",
            },
            ConceptValue {
                value: (peak > 0.0).then_some(peak / rms.max(1e-12)),
                measurement_quality: support,
                method: "crest-factor-v1",
            },
            unavailable("spectral-spread-hz-v1"),
            unavailable("spectral-rolloff-hz-v1"),
            unavailable("spectral-flatness-v1"),
            unavailable("spectral-slope-v1"),
            unavailable("spectral-contrast-v1"),
            unavailable("chroma-concentration-v1"),
        ];
    };
    let total: f64 = spectrum.iter().map(|(_, p)| *p).sum();
    if total <= 0.0 {
        return [
            ConceptValue {
                value: Some(rms),
                measurement_quality: support,
                method: "rms-v1",
            },
            ConceptValue {
                value: Some(zcr),
                measurement_quality: support,
                method: "zero-crossing-rate-v1",
            },
            ConceptValue {
                value: (peak > 0.0).then_some(peak / rms.max(1e-12)),
                measurement_quality: support,
                method: "crest-factor-v1",
            },
            unavailable("spectral-spread-hz-v1"),
            unavailable("spectral-rolloff-hz-v1"),
            unavailable("spectral-flatness-v1"),
            unavailable("spectral-slope-v1"),
            unavailable("spectral-contrast-v1"),
            unavailable("chroma-concentration-v1"),
        ];
    }
    let mean = spectrum.iter().map(|(f, p)| f * p).sum::<f64>() / total;
    let spread = (spectrum
        .iter()
        .map(|(f, p)| (f - mean).powi(2) * p)
        .sum::<f64>()
        / total)
        .sqrt();
    let mut cumulative = 0.0;
    let rolloff = spectrum
        .iter()
        .find_map(|(f, p)| {
            cumulative += p;
            (cumulative >= total * 0.85).then_some(*f)
        })
        .unwrap_or(mean);
    let log_mean =
        spectrum.iter().map(|(_, p)| (p + 1e-15).ln()).sum::<f64>() / spectrum.len() as f64;
    let arithmetic = spectrum.iter().map(|(_, p)| p + 1e-15).sum::<f64>() / spectrum.len() as f64;
    let flatness = (log_mean.exp() / arithmetic).clamp(0.0, 1.0);
    let slope = spectrum
        .iter()
        .map(|(f, p)| (f - mean) * (p - total / spectrum.len() as f64))
        .sum::<f64>()
        / spectrum
            .iter()
            .map(|(f, _)| (f - mean).powi(2))
            .sum::<f64>()
            .max(1e-12);
    let values = [
        (rms, "rms-v1"),
        (zcr, "zero-crossing-rate-v1"),
        (peak / rms.max(1e-12), "crest-factor-v1"),
        (spread, "spectral-spread-hz-v1"),
        (rolloff, "spectral-rolloff-hz-v1"),
        (flatness, "spectral-flatness-v1"),
        (slope, "spectral-slope-v1"),
    ];
    let mut result = [
        unavailable("rms-v1"),
        unavailable("zero-crossing-rate-v1"),
        unavailable("crest-factor-v1"),
        unavailable("spectral-spread-hz-v1"),
        unavailable("spectral-rolloff-hz-v1"),
        unavailable("spectral-flatness-v1"),
        unavailable("spectral-slope-v1"),
        unavailable("spectral-contrast-v1"),
        unavailable("chroma-concentration-v1"),
    ];
    for (index, (value, method)) in values.into_iter().enumerate() {
        result[index] = ConceptValue {
            value: Some(value),
            measurement_quality: support,
            method,
        };
    }
    result[7] = ConceptValue {
        value: Some(spectral_contrast(&spectrum)),
        measurement_quality: support,
        method: "spectral-contrast-v1",
    };
    result[8] = ConceptValue {
        value: mean_chroma(samples, sample_rate).map(|chroma| {
            let sum: f64 = chroma.iter().sum();
            chroma
                .iter()
                .map(|value| (value / sum.max(1e-12)).powi(2))
                .sum()
        }),
        measurement_quality: support,
        method: "chroma-concentration-v1",
    };
    result
}

fn spectral_contrast(spectrum: &[(f64, f64)]) -> f64 {
    if spectrum.is_empty() {
        return 0.0;
    }
    let midpoint = spectrum.len() / 2;
    let hi = spectrum[midpoint..]
        .iter()
        .map(|(_, p)| *p)
        .fold(0.0, f64::max);
    let lo = spectrum[..midpoint]
        .iter()
        .map(|(_, p)| *p)
        .fold(f64::INFINITY, f64::min);
    (hi.max(1e-15) / lo.max(1e-15)).log10()
}

/// Average Hann power spectrum over up to 64 frames spread evenly across the
/// whole window, so the derived summaries describe the window instead of its
/// first 10.7 milliseconds.
fn mean_spectrum(samples: &[f32], sample_rate: u32) -> Option<Vec<(f64, f64)>> {
    const N: usize = 512;
    let frame_count = samples.len() / N;
    if frame_count == 0 {
        return None;
    }
    let stride = (frame_count / 64).max(1);
    let mut total = vec![0.0; N / 2 + 1];
    let mut used = 0;
    let mut index = 0;
    while index + N <= samples.len() {
        if let Some(power) = dsp::power_spectrum(&samples[index..index + N], N) {
            for (accumulator, power) in total.iter_mut().zip(power) {
                *accumulator += power;
            }
            used += 1;
        }
        index += stride * N;
    }
    if used == 0 {
        return None;
    }
    let bin_hz = sample_rate as f64 / N as f64;
    Some(
        total
            .into_iter()
            .enumerate()
            .skip(1)
            .map(|(bin, power)| (bin as f64 * bin_hz, power / used as f64))
            .collect(),
    )
}

/// Average normalized chroma over up to 8 frames spread evenly across the
/// window, so concentration is not a single-frame snapshot.
fn mean_chroma(samples: &[f32], sample_rate: u32) -> Option<[f64; 12]> {
    const FRAME: usize = 4_096;
    if samples.len() < FRAME {
        return None;
    }
    let count = samples.len() / FRAME;
    let stride = (count / 8).max(1);
    let mut mean = [0.0; 12];
    let mut used = 0;
    let mut index = 0;
    while index + FRAME <= samples.len() {
        if let Some(chroma) =
            descriptors::chroma(&samples[index..index + FRAME], sample_rate, FRAME)
        {
            for (accumulator, value) in mean.iter_mut().zip(chroma) {
                *accumulator += value;
            }
            used += 1;
        }
        index += stride * FRAME;
    }
    (used > 0).then(|| mean.map(|value| value / used as f64))
}

fn lufs(energy: f64) -> f64 {
    -0.691 + 10.0 * energy.max(1e-15).log10()
}

fn biquad(samples: &[f32], coefficients: [f64; 5]) -> Vec<f64> {
    let [b0, b1, b2, a1, a2] = coefficients;
    let (mut x1, mut x2, mut y1, mut y2) = (0.0, 0.0, 0.0, 0.0);
    samples
        .iter()
        .map(|sample| {
            let x0 = f64::from(*sample);
            let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
            (x2, x1, y2, y1) = (x1, x0, y1, y0);
            y0
        })
        .collect()
}

fn k_weighted(samples: &[f32]) -> Vec<f64> {
    // BS.1770's 48 kHz pre-filter and RLB high-pass, derived independently from
    // the published transfer-function parameters.
    let shelf = [
        1.535_124_859_586_97,
        -2.691_696_189_406_38,
        1.198_392_810_852_85,
        -1.690_659_293_182_41,
        0.732_480_774_215_85,
    ];
    let high_pass = [1.0, -2.0, 1.0, -1.990_047_454_833_98, 0.990_072_250_366_21];
    let shelf_filtered = biquad(samples, shelf);
    let shelf_filtered: Vec<f32> = shelf_filtered
        .into_iter()
        .map(|sample| sample as f32)
        .collect();
    biquad(&shelf_filtered, high_pass)
}

fn loudness_blocks(
    channels: &[&[f32]],
    weights: &[f64],
    sample_rate: u32,
    block_seconds: u32,
) -> Vec<f64> {
    let block = sample_rate as usize * block_seconds as usize;
    let hop = sample_rate as usize * (block_seconds as usize / 4).max(1);
    if channels.is_empty() || channels.iter().any(|channel| channel.len() < block) {
        return Vec::new();
    }
    let filtered: Vec<_> = channels.iter().map(|channel| k_weighted(channel)).collect();
    (0..=filtered[0].len() - block)
        .step_by(hop)
        .map(|start| {
            filtered
                .iter()
                .zip(weights)
                .map(|channel| {
                    channel.0[start..start + block]
                        .iter()
                        .map(|sample| sample * sample)
                        .sum::<f64>()
                        / block as f64
                        * channel.1
                })
                .sum()
        })
        .collect()
}

fn gated_energy(blocks: &[f64], relative_gate_lu: f64) -> Option<f64> {
    let absolute: Vec<_> = blocks
        .iter()
        .copied()
        .filter(|energy| lufs(*energy) > -70.0)
        .collect();
    if absolute.is_empty() {
        return None;
    }
    let preliminary = absolute.iter().sum::<f64>() / absolute.len() as f64;
    let threshold = lufs(preliminary) + relative_gate_lu;
    let relative: Vec<_> = absolute
        .into_iter()
        .filter(|energy| lufs(*energy) > threshold)
        .collect();
    (!relative.is_empty()).then(|| relative.iter().sum::<f64>() / relative.len() as f64)
}

fn loudness_features(
    channels: &[&[f32]],
    channel_layout: AnalysisChannelLayout,
    sample_rate: u32,
) -> (ConceptValue, ConceptValue) {
    let weights: &[f64] = match channel_layout {
        AnalysisChannelLayout::Mono => &[1.0],
        AnalysisChannelLayout::Stereo => &[1.0, 1.0],
        AnalysisChannelLayout::FivePointOne => &[1.0, 1.0, 1.0, 0.0, 1.41, 1.41],
        AnalysisChannelLayout::SevenPointOne => &[1.0, 1.0, 1.0, 0.0, 1.41, 1.41, 1.41, 1.41],
        AnalysisChannelLayout::Unsupported => &[],
    };
    if sample_rate != 48_000 || channels.len() != weights.len() {
        return (
            unavailable("bs1770-integrated-lufs-v1"),
            unavailable("ebu3342-lra-v1"),
        );
    }
    // Four hundred milliseconds with 100 millisecond hops cannot be represented by
    // an integer-second block helper.
    let block = sample_rate as usize * 2 / 5;
    let hop = block / 4;
    let filtered: Vec<_> = channels.iter().map(|channel| k_weighted(channel)).collect();
    let integrated_blocks: Vec<_> = if filtered.iter().all(|channel| channel.len() >= block) {
        (0..=filtered[0].len() - block)
            .step_by(hop)
            .map(|start| {
                filtered
                    .iter()
                    .zip(weights)
                    .map(|channel| {
                        channel.0[start..start + block]
                            .iter()
                            .map(|sample| sample * sample)
                            .sum::<f64>()
                            / block as f64
                            * channel.1
                    })
                    .sum()
            })
            .collect()
    } else {
        Vec::new()
    };
    let integrated = gated_energy(&integrated_blocks, -10.0).map(lufs);
    let short_blocks = loudness_blocks(channels, weights, sample_rate, 3);
    // EBU Tech 3342: the relative gate derives from the mean energy of the
    // absolute-gated 3 s blocks. Gating against the integrated loudness would
    // bias the threshold, because the integrated value already applies its own
    // -10 LU relative gate over 400 ms blocks.
    let gated_blocks: Vec<f64> = short_blocks
        .iter()
        .copied()
        .filter(|energy| lufs(*energy) > -70.0)
        .collect();
    let lra = if gated_blocks.is_empty() {
        None
    } else {
        let mean_energy = gated_blocks.iter().sum::<f64>() / gated_blocks.len() as f64;
        let threshold = lufs(mean_energy) - 20.0;
        let mut values: Vec<f64> = gated_blocks
            .iter()
            .copied()
            .map(lufs)
            .filter(|loudness| *loudness > threshold)
            .collect();
        (values.len() >= 2).then(|| percentile(&mut values, 0.95) - percentile(&mut values, 0.10))
    };
    let quality = if integrated.is_some() {
        integrated_blocks
            .iter()
            .filter(|&&e| lufs(e) > -70.)
            .count() as f32
            / integrated_blocks.len() as f32
    } else {
        0.0
    };
    (
        ConceptValue {
            value: integrated,
            measurement_quality: quality,
            method: "bs1770-integrated-lufs-v1",
        },
        ConceptValue {
            value: lra,
            measurement_quality: if lra.is_some() {
                gated_blocks.len() as f32 / short_blocks.len() as f32
            } else {
                0.0
            },
            method: "ebu3342-lra-v1",
        },
    )
}

fn percentile(values: &mut [f64], fraction: f64) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    values[((values.len() - 1) as f64 * fraction).round() as usize]
}

fn spectral_centroid(samples: &[f32], sample_rate: u32) -> Option<f64> {
    let spectrum = mean_spectrum(samples, sample_rate)?;
    let total: f64 = spectrum.iter().map(|(_, power)| *power).sum();
    (total > 0.0).then(|| {
        spectrum
            .iter()
            .map(|(frequency, power)| frequency * power)
            .sum::<f64>()
            / total
    })
}

fn spectral_flux(samples: &[f32]) -> Vec<f64> {
    const FRAME: usize = 512;
    let mut previous: Option<Vec<f64>> = None;
    let mut flux = Vec::new();
    for frame in samples.chunks(FRAME) {
        let Some(mut current) = dsp::power_spectrum(frame, FRAME) else {
            break;
        };
        let sum = current.iter().sum::<f64>();
        if sum > 0.0 {
            for value in &mut current {
                *value /= sum;
            }
        }
        if let Some(previous) = &previous {
            flux.push(
                current
                    .iter()
                    .zip(previous)
                    .map(|(current, previous)| (current - previous).max(0.0))
                    .sum(),
            );
        }
        previous = Some(current);
    }
    flux
}

fn rhythmic_activity(samples: &[f32], duration_seconds: f64) -> ConceptValue {
    let flux = spectral_flux(samples);
    if flux.len() < 3 {
        return unavailable("spectral-flux-peak-rate-v1");
    }
    let mut sorted = flux.clone();
    sorted.sort_by(|left, right| left.total_cmp(right));
    let threshold = sorted[sorted.len() / 2] * 1.5;
    let events = flux
        .windows(3)
        .filter(|triple| triple[1] > threshold && triple[1] > triple[0] && triple[1] >= triple[2])
        .count();
    ConceptValue {
        value: Some(events as f64 / duration_seconds.max(1.0)),
        measurement_quality: dsp::support(samples),
        method: "spectral-flux-peak-rate-v1",
    }
}

fn tempo_bpm(samples: &[f32], sample_rate: u32, duration_seconds: f64) -> ConceptValue {
    if duration_seconds < 3.0 {
        return unavailable("spectral-flux-tempo-candidate-v1");
    }
    let onset = spectral_flux(samples);
    let frames_per_second = sample_rate as f64 / 512.0;
    let min_lag = (frames_per_second * 60.0 / 240.0).ceil() as usize;
    let max_lag = (frames_per_second * 60.0 / 40.0).floor() as usize;
    let mut best: Option<(usize, f64)> = None;
    for lag in min_lag..=max_lag {
        if onset.len() < lag * 2 {
            continue;
        }
        let (mut dot, mut left, mut right) = (0.0, 0.0, 0.0);
        for index in lag..onset.len() {
            dot += onset[index] * onset[index - lag];
            left += onset[index] * onset[index];
            right += onset[index - lag] * onset[index - lag];
        }
        if left > 0.0 && right > 0.0 {
            let periodicity = dot / (left * right).sqrt();
            if best.is_none_or(|(_, current)| periodicity > current) {
                best = Some((lag, periodicity));
            }
        }
    }
    match best {
        Some((lag, periodicity)) if periodicity > 0.0 => ConceptValue {
            value: Some(60.0 * frames_per_second / lag as f64),
            measurement_quality: periodicity.clamp(0., 1.) as f32,
            method: "spectral-flux-tempo-candidate-v1",
        },
        _ => unavailable("spectral-flux-tempo-candidate-v1"),
    }
}

fn beat_path(
    samples: &[f32],
    sample_rate: u32,
    duration_seconds: f64,
) -> (ConceptValue, ConceptValue) {
    let tempo = tempo_bpm(samples, sample_rate, duration_seconds);
    let Some(tempo_bpm) = tempo.value else {
        return (
            unavailable("spectral-flux-dynamic-programming-beat-rate-v1"),
            unavailable("spectral-flux-dynamic-programming-interval-consistency-v1"),
        );
    };
    let onset = spectral_flux(samples);
    let frames_per_second = sample_rate as f64 / 512.0;
    let expected_interval = frames_per_second * 60.0 / tempo_bpm;
    if onset.len() < expected_interval as usize * 2 {
        return (
            unavailable("spectral-flux-dynamic-programming-beat-rate-v1"),
            unavailable("spectral-flux-dynamic-programming-interval-consistency-v1"),
        );
    }
    let maximum = onset.iter().copied().fold(0.0_f64, f64::max);
    if maximum == 0.0 {
        return (
            unavailable("spectral-flux-dynamic-programming-beat-rate-v1"),
            unavailable("spectral-flux-dynamic-programming-interval-consistency-v1"),
        );
    }
    let onset: Vec<_> = onset.into_iter().map(|value| value / maximum).collect();
    let mut scores = onset.clone();
    let mut predecessor = vec![None; onset.len()];
    for current in 0..onset.len() {
        let minimum = (current as f64 - expected_interval * 1.5).max(0.0) as usize;
        let maximum = (current as f64 - expected_interval * 0.5).max(0.0) as usize;
        for prior in minimum..=maximum.min(current) {
            if prior >= current {
                continue;
            }
            let interval = (current - prior) as f64;
            let transition = -4.0 * (interval / expected_interval).ln().powi(2);
            let candidate = scores[prior] + onset[current] + transition;
            if candidate > scores[current] {
                scores[current] = candidate;
                predecessor[current] = Some(prior);
            }
        }
    }
    let mut current = scores
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.total_cmp(right.1))
        .map(|(index, _)| index)
        .unwrap_or(0);
    let mut beats = vec![current];
    while let Some(prior) = predecessor[current] {
        beats.push(prior);
        current = prior;
    }
    beats.reverse();
    if beats.len() < 2 {
        return (
            unavailable("spectral-flux-dynamic-programming-beat-rate-v1"),
            unavailable("spectral-flux-dynamic-programming-interval-consistency-v1"),
        );
    }
    let intervals: Vec<_> = beats
        .windows(2)
        .map(|pair| (pair[1] - pair[0]) as f64)
        .collect();
    let mean_interval = intervals.iter().sum::<f64>() / intervals.len() as f64;
    let consistency = intervals
        .iter()
        .map(|interval| (-(interval / mean_interval - 1.0).abs()).exp())
        .sum::<f64>()
        / intervals.len() as f64;
    let quality = consistency as f32 * tempo.measurement_quality;
    (
        ConceptValue {
            value: Some(60.0 * frames_per_second / mean_interval),
            measurement_quality: quality,
            method: "spectral-flux-dynamic-programming-beat-rate-v1",
        },
        ConceptValue {
            value: Some(consistency),
            measurement_quality: quality,
            method: "spectral-flux-dynamic-programming-interval-consistency-v1",
        },
    )
}

fn pulse_clarity(samples: &[f32], sample_rate: u32, duration_seconds: f64) -> ConceptValue {
    if duration_seconds < 3.0 {
        return unavailable("spectral-flux-autocorrelation-v1");
    }
    let onset = spectral_flux(samples);
    let frames_per_second = sample_rate as f64 / 512.0;
    let min_lag = (frames_per_second * 0.3).ceil() as usize;
    let max_lag = (frames_per_second * 1.5).floor() as usize;
    let mut best = 0.0_f64;
    for lag in min_lag..=max_lag {
        if onset.len() < lag * 2 {
            continue;
        }
        let (mut dot, mut left, mut right) = (0.0, 0.0, 0.0);
        for index in lag..onset.len() {
            dot += onset[index] * onset[index - lag];
            left += onset[index] * onset[index];
            right += onset[index - lag] * onset[index - lag];
        }
        if left > 0.0 && right > 0.0 {
            best = best.max(dot / (left * right).sqrt());
        }
    }
    ConceptValue {
        value: Some(best),
        measurement_quality: best.clamp(0., 1.) as f32,
        method: "spectral-flux-autocorrelation-v1",
    }
}

fn roughness(samples: &[f32], sample_rate: u32, _: f64) -> ConceptValue {
    if samples.len() < 4096 {
        return unavailable("spectral-peak-pair-dissonance-v2");
    }
    let frame_count = (samples.len() / 4096).clamp(1, 32);
    let mut total = 0.0;
    let mut used = 0;
    for index in 0..frame_count {
        let offset = index * (samples.len() - 4096) / (frame_count - 1).max(1);
        let mut peaks = dsp::peaks(&samples[offset..], 4096, sample_rate);
        peaks.sort_by(|left, right| right.1.total_cmp(&left.1));
        peaks.truncate(20);
        let energy = peaks.iter().map(|(_, amp)| amp).sum::<f64>();
        if energy == 0.0 {
            continue;
        }
        let mut frame_roughness = 0.0;
        for (left_index, (left_frequency, left_power)) in peaks.iter().enumerate() {
            for (right_frequency, right_power) in peaks.iter().skip(left_index + 1) {
                let difference = (left_frequency - right_frequency).abs();
                let scale = 0.24 / (0.021 * left_frequency.min(*right_frequency) + 19.0);
                let dissonance =
                    (-3.5 * scale * difference).exp() - (-5.75 * scale * difference).exp();
                frame_roughness += dissonance * left_power.min(*right_power);
            }
        }
        total += frame_roughness / energy;
        used += 1;
    }
    if used == 0 {
        unavailable("spectral-peak-pair-dissonance-v2")
    } else {
        ConceptValue {
            value: Some(total / used as f64),
            measurement_quality: used as f32 / frame_count as f32,
            method: "spectral-peak-pair-dissonance-v2",
        }
    }
}

fn centered_correlation(left: &[f64; 12], right: &[f64; 12]) -> f64 {
    let left_mean = left.iter().sum::<f64>() / left.len() as f64;
    let right_mean = right.iter().sum::<f64>() / right.len() as f64;
    let dot = left
        .iter()
        .zip(right)
        .map(|(left, right)| (left - left_mean) * (right - right_mean))
        .sum::<f64>();
    let left_norm = left
        .iter()
        .map(|value| (value - left_mean).powi(2))
        .sum::<f64>()
        .sqrt();
    let right_norm = right
        .iter()
        .map(|value| (value - right_mean).powi(2))
        .sum::<f64>()
        .sqrt();
    if left_norm == 0.0 || right_norm == 0.0 {
        0.0
    } else {
        dot / (left_norm * right_norm)
    }
}

fn key_similarity(chroma: &[f64; 12], profile: &[f64; 12], root: usize) -> f64 {
    let mut rotated = [0.0; 12];
    for (index, value) in profile.iter().enumerate() {
        rotated[(index + root) % 12] = *value;
    }
    centered_correlation(chroma, &rotated)
}

fn harmonic_change_rate(frames: &[Option<[f64; 12]>], duration_seconds: f64) -> ConceptValue {
    if frames.iter().filter(|frame| frame.is_some()).count() < 3 {
        return unavailable("tonal-centroid-hcdf-peak-rate-v1");
    }
    // Silent seconds have no centroid; the timeline keeps one entry per frame
    // and the HCDF is zero wherever an endpoint is silent instead of
    // collapsing silent frames out of the sequence.
    let centroids: Vec<Option<[f64; 6]>> = frames
        .iter()
        .map(|frame| frame.as_ref().map(tonal_centroid))
        .collect();
    let hcdf: Vec<f64> = centroids
        .windows(3)
        .map(|window| match (window[0], window[2]) {
            (Some(left), Some(right)) => right
                .iter()
                .zip(left)
                .map(|(right, left)| (right - left).powi(2))
                .sum::<f64>()
                .sqrt(),
            _ => 0.0,
        })
        .collect();
    let mut sorted = hcdf.clone();
    sorted.sort_by(|left, right| left.total_cmp(right));
    let threshold = sorted[sorted.len() / 2] * 1.5;
    let peaks = hcdf
        .windows(3)
        .filter(|triple| triple[1] > threshold && triple[1] > triple[0] && triple[1] >= triple[2])
        .count();
    ConceptValue {
        value: Some(peaks as f64 / duration_seconds.max(1.0)),
        measurement_quality: frames.iter().flatten().count() as f32 / frames.len() as f32,
        method: "tonal-centroid-hcdf-peak-rate-v1",
    }
}

fn tonal_features(
    samples: &[f32],
    sample_rate: u32,
    duration_seconds: f64,
) -> (ConceptValue, ConceptValue, ConceptValue) {
    const MAJOR: [f64; 12] = [
        6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88,
    ];
    const MINOR: [f64; 12] = [
        6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17,
    ];
    let hop = sample_rate as usize;
    // Silent seconds carry no chroma; they are kept as `None` so the frame
    // index still maps to wall time instead of collapsing the timeline.
    let frames: Vec<Option<[f64; 12]>> = samples
        .chunks(hop)
        .map(|frame| descriptors::chroma(frame, sample_rate, 4_096))
        .collect();
    let available: Vec<&[f64; 12]> = frames.iter().filter_map(|frame| frame.as_ref()).collect();
    let mut average = [0.0; 12];
    for frame in &available {
        for (total, value) in average.iter_mut().zip(*frame) {
            *total += value;
        }
    }
    for value in &mut average {
        *value /= available.len().max(1) as f64;
    }
    let best = |profile| {
        (0..12)
            .map(|root| key_similarity(&average, profile, root))
            .fold(0., f64::max)
    };
    let (major, minor) = (best(&MAJOR), best(&MINOR));
    let support = available.len() as f64 / frames.len().max(1) as f64;
    let concentration = (average.iter().map(|x| (x - 1. / 12.).powi(2)).sum::<f64>() * 12.)
        .sqrt()
        .min(1.);
    let clarity = major.max(minor).min(1.) * support * concentration;
    (
        ConceptValue {
            value: Some(((major - minor) * clarity).clamp(-1., 1.)),
            measurement_quality: clarity as f32,
            method: "krumhansl-template-mode-v2",
        },
        ConceptValue {
            value: Some(clarity),
            measurement_quality: support as f32,
            method: "tonal-clarity-v1",
        },
        harmonic_change_rate(&frames, duration_seconds),
    )
}

fn analyze_window(samples: &[f32], sample_rate: u32, start_seconds: f64) -> WindowConcepts {
    let duration_seconds = samples.len() as f64 / sample_rate as f64;
    if samples.is_empty() {
        return WindowConcepts {
            start_seconds,
            duration_seconds,
            loudness_dbfs: unavailable("bs1770-integrated-lufs-v1"),
            dynamics_db: unavailable("ebu3342-lra-v1"),
            rhythmic_activity_onsets_per_second: unavailable("spectral-flux-peak-rate-v1"),
            tempo_bpm: unavailable("spectral-flux-tempo-candidate-v1"),
            beat_path_bpm: unavailable("spectral-flux-dynamic-programming-beat-rate-v1"),
            beat_path_interval_consistency: unavailable(
                "spectral-flux-dynamic-programming-interval-consistency-v1",
            ),
            pulse_clarity: unavailable("spectral-flux-autocorrelation-v1"),
            brightness_hz: unavailable("spectral-centroid-hz-v2"),
            roughness: unavailable("spectral-peak-pair-dissonance-v2"),
            mode: unavailable("krumhansl-template-mode-v2"),
            tonal_clarity: unavailable("tonal-clarity-v1"),
            tonal_movement: unavailable("tonal-centroid-hcdf-peak-rate-v1"),
            rms: unavailable("rms-v1"),
            zcr: unavailable("zero-crossing-rate-v1"),
            crest_factor: unavailable("crest-factor-v1"),
            spectral_spread_hz: unavailable("spectral-spread-hz-v1"),
            spectral_rolloff_hz: unavailable("spectral-rolloff-hz-v1"),
            spectral_flatness: unavailable("spectral-flatness-v1"),
            spectral_slope: unavailable("spectral-slope-v1"),
            spectral_contrast: unavailable("spectral-contrast-v1"),
            chroma_concentration: unavailable("chroma-concentration-v1"),
            extra_scalars: Vec::new(),
            sequences: Vec::new(),
        };
    }
    let centroid = spectral_centroid(samples, sample_rate);
    let stats = frame_statistics(samples, sample_rate);
    let (mode, tonal_clarity, tonal_movement) =
        tonal_features(samples, sample_rate, duration_seconds);
    let (beat_path_bpm, beat_path_interval_consistency) =
        beat_path(samples, sample_rate, duration_seconds);
    let bundle = descriptors::extract(samples, sample_rate, duration_seconds);
    WindowConcepts {
        start_seconds,
        duration_seconds,
        loudness_dbfs: unavailable("bs1770-integrated-lufs-v1"),
        dynamics_db: unavailable("ebu3342-lra-v1"),
        rhythmic_activity_onsets_per_second: rhythmic_activity(samples, duration_seconds),
        tempo_bpm: tempo_bpm(samples, sample_rate, duration_seconds),
        beat_path_bpm,
        beat_path_interval_consistency,
        pulse_clarity: pulse_clarity(samples, sample_rate, duration_seconds),
        brightness_hz: ConceptValue {
            value: centroid,
            measurement_quality: if centroid.is_some() {
                stats[0].measurement_quality
            } else {
                0.0
            },
            method: "spectral-centroid-hz-v2",
        },
        roughness: roughness(samples, sample_rate, duration_seconds),
        mode,
        tonal_clarity,
        tonal_movement,
        rms: stats[0].clone(),
        zcr: stats[1].clone(),
        crest_factor: stats[2].clone(),
        spectral_spread_hz: stats[3].clone(),
        spectral_rolloff_hz: stats[4].clone(),
        spectral_flatness: stats[5].clone(),
        spectral_slope: stats[6].clone(),
        spectral_contrast: stats[7].clone(),
        chroma_concentration: stats[8].clone(),
        extra_scalars: bundle.extra_scalars,
        sequences: bundle.sequences,
    }
}

fn excerpt(audio: &AudioBuffer, start: usize, end: usize) -> WindowConcepts {
    let mut concepts = analyze_window(
        &audio.samples[start..end],
        audio.sample_rate,
        start as f64 / audio.sample_rate as f64,
    );
    let channel_window: Vec<_> = audio
        .channel_samples
        .iter()
        .filter_map(|channel| channel.get(start..end))
        .collect();
    (concepts.loudness_dbfs, concepts.dynamics_db) =
        loudness_features(&channel_window, audio.channel_layout, audio.sample_rate);
    concepts
}

fn ranges(len: usize, rate: usize) -> Vec<(usize, usize)> {
    let mut ranges = vec![];
    let mut start = 0;
    while start < len {
        let end = (start + WINDOW_SECONDS as usize * rate).min(len);
        ranges.push((start, end));
        if end == len {
            break;
        }
        start += 15 * rate;
    }
    ranges
}

pub fn analyze(audio: &AudioBuffer) -> Vec<WindowConcepts> {
    ranges(audio.samples.len(), audio.sample_rate as usize)
        .into_iter()
        .map(|(a, b)| excerpt(audio, a, b))
        .collect()
}

fn body_range(samples: &[f32], rate: usize) -> (usize, usize) {
    let len = samples.len();
    let margin = if len >= 45 * rate {
        (15 * rate).min((len - 30 * rate) / 2)
    } else {
        0
    };
    // Mean log energy rewards sustained signal over isolated transients.
    ranges(len - 2 * margin, rate)
        .into_iter()
        .map(|(a, b)| (a + margin, b + margin))
        .max_by(|&(a, b), &(c, d)| {
            let score = |x: usize, y: usize| {
                samples[x..y]
                    .chunks(rate)
                    .map(|s| {
                        (1e-9
                            + s.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / s.len() as f64)
                            .ln()
                    })
                    .sum::<f64>()
                    / (y - x).div_ceil(rate) as f64
            };
            score(a, b).total_cmp(&score(c, d))
        })
        .unwrap_or((0, 0))
}

pub fn summaries(audio: &AudioBuffer) -> Vec<(&'static str, WindowConcepts)> {
    let rate = audio.sample_rate as usize;
    let len = audio.samples.len();
    let edge = len.min(15 * rate);
    let (a, b) = body_range(&audio.samples, rate);
    let body = excerpt(audio, a, b);
    let boundary = |start: usize| {
        let mut window = if (start, start + edge) == (a, b) {
            body.clone()
        } else {
            excerpt(audio, start, start + edge)
        };
        window
            .sequences
            .retain(|seq| seq.name == descriptors::SEQUENCE_CHROMA);
        window
    };
    let intro = boundary(0);
    let outro = boundary(len - edge);
    vec![("body", body), ("intro", intro), ("outro", outro)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tonal_evidence_at_48khz() {
        let tones = |partials: &[(f64, f64)]| {
            (0..48000)
                .map(|i| {
                    let t = std::f64::consts::TAU * i as f64 / 48000.;
                    partials.iter().map(|(f, a)| a * (f * t).sin()).sum::<f64>() as f32
                })
                .collect::<Vec<_>>()
        };
        for (third, sign) in [(329.63, 1.), (311.13, -1.)] {
            let samples = tones(&[(261.63, 0.3), (third, 0.3), (392., 0.3)]);
            let (mode, clarity, _) = tonal_features(&samples, 48000, 1.);
            let signed = mode.value.unwrap() * sign;
            assert!(signed > 0. && signed < 1., "{signed}");
            assert!((0.5..=1.).contains(&clarity.value.unwrap()));
        }
        let bass = tones(&[(110., 0.5), (330., 0.25), (550., 0.15)]);
        let chroma = descriptors::chroma(&bass, 48000, 8192).unwrap();
        assert!(chroma[9] > 4. * chroma[4] && chroma[9] > 4. * chroma[1]);
        let silence = vec![0.; 48000];
        let (mode, clarity, _) = tonal_features(&silence, 48000, 1.);
        assert_eq!((mode.value, clarity.value), (Some(0.), Some(0.)));
        assert_eq!(frame_statistics(&silence, 48000)[0].measurement_quality, 0.);
        assert!((dsp::support(&[silence, bass].concat()) - 0.5).abs() < 0.02);
    }

    #[test]
    fn resolves_critical_band_at_48khz() {
        let score = |second: f64| {
            let samples: Vec<_> = (0..48000)
                .map(|i| {
                    let t = std::f64::consts::TAU * i as f64 / 48000.;
                    ((440. * t).sin() + (second * t).sin()) as f32 * 0.4
                })
                .collect();
            roughness(&samples, 48000, 1.).value.unwrap()
        };
        let beating = score(465.);
        assert!(
            beating > score(0.) + 0.03 && beating > score(880.) + 0.03,
            "{beating}"
        );
    }

    #[test]
    fn splits_audio_into_thirty_second_windows() {
        let audio = AudioBuffer {
            sample_rate: 10,
            source_channels: 1,
            samples: vec![0.25; 301],
            channel_samples: vec![vec![0.25; 301]],
            channel_layout: AnalysisChannelLayout::Mono,
        };
        let windows = analyze(&audio);
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[1].start_seconds, 15.0);
        assert_eq!(windows[1].duration_seconds, 15.1);
        let mut song = vec![0.; 900];
        song[300..600].fill(0.5);
        assert_eq!(body_range(&song, 10), (300, 600));
        assert_eq!(body_range(&song[..110], 10), (0, 110));
        assert_eq!(body_range(&song[..450], 10), (75, 375));
        assert!(windows[0].loudness_dbfs.value.is_none());
    }

    #[test]
    fn measures_full_scale_997_hz_tone_near_minus_three_lufs() {
        let sample_rate = 48_000;
        let samples: Vec<f32> = (0..sample_rate as usize * 3)
            .map(|index| {
                (std::f64::consts::TAU * 997.0 * index as f64 / sample_rate as f64).sin() as f32
            })
            .collect();
        let audio = AudioBuffer {
            sample_rate,
            source_channels: 1,
            samples: samples.clone(),
            channel_samples: vec![samples],
            channel_layout: AnalysisChannelLayout::Mono,
        };
        let loudness = analyze(&audio)[0].loudness_dbfs.value.unwrap();
        assert!((-3.2..-2.8).contains(&loudness), "loudness={loudness}");
    }

    #[test]
    fn excludes_lfe_from_five_point_one_loudness() {
        let samples = vec![1.0; 48_000 * 3];
        let channels = [
            vec![0.0; samples.len()],
            vec![0.0; samples.len()],
            vec![0.0; samples.len()],
            samples,
            vec![0.0; 48_000 * 3],
            vec![0.0; 48_000 * 3],
        ];
        let references: Vec<_> = channels.iter().map(Vec::as_slice).collect();
        let (loudness, _) =
            loudness_features(&references, AnalysisChannelLayout::FivePointOne, 48_000);
        assert!(loudness.value.is_none());
    }

    #[test]
    fn extracts_periodic_pulse_and_roughness() {
        let sample_rate = 8_000;
        let mut samples = vec![0.0; sample_rate as usize * 5];
        for index in (0..samples.len()).step_by(sample_rate as usize / 2) {
            for (offset, sample) in samples[index..].iter_mut().take(32).enumerate() {
                *sample = 1.0 - offset as f32 / 32.0;
            }
        }
        let pulse = pulse_clarity(&samples, sample_rate, 5.0);
        assert!(
            pulse.value.is_some_and(|value| value > 0.5),
            "pulse={:?}",
            pulse.value
        );

        let rough_samples: Vec<f32> = (0..sample_rate as usize)
            .map(|index| {
                let time = index as f64 / sample_rate as f64;
                ((std::f64::consts::TAU * 440.0 * time).sin()
                    + (std::f64::consts::TAU * 450.0 * time).sin()) as f32
                    / 2.0
            })
            .collect();
        let rough = roughness(&rough_samples, sample_rate, 1.0);
        assert!(rough.value.is_some());
    }

    #[test]
    fn spectral_descriptors_distinguish_frequency_and_peak_pairs() {
        let sample_rate = 8_192;
        let tone = |frequency: f64| -> Vec<f32> {
            (0..sample_rate as usize)
                .map(|index| {
                    (std::f64::consts::TAU * frequency * index as f64 / sample_rate as f64).sin()
                        as f32
                })
                .collect()
        };
        let low = tone(512.0);
        let high = tone(2_048.0);
        let close_pair: Vec<f32> = low
            .iter()
            .zip(tone(528.0))
            .map(|(left, right)| (left + right) / 2.0)
            .collect();
        assert!(spectral_centroid(&high, sample_rate) > spectral_centroid(&low, sample_rate));
        assert!(
            roughness(&close_pair, sample_rate, 1.0).value
                > roughness(&low, sample_rate, 1.0).value
        );
        assert!(spectral_centroid(&vec![0.0; 512], sample_rate).is_none());
        assert!(roughness(&vec![0.0; 512], sample_rate, 1.0).value.is_none());
    }

    #[test]
    fn estimates_a_120_bpm_click_track() {
        let sample_rate = 8_000;
        let mut samples = vec![0.0; sample_rate as usize * 8];
        for index in (0..samples.len()).step_by(sample_rate as usize / 2) {
            for (offset, sample) in samples[index..].iter_mut().take(32).enumerate() {
                *sample = 1.0 - offset as f32 / 32.0;
            }
        }
        let tempo = tempo_bpm(&samples, sample_rate, 8.0).value.unwrap();
        assert!((115.0..=125.0).contains(&tempo), "tempo={tempo}");
    }

    #[test]
    fn tracks_a_regular_120_bpm_beat_path() {
        let sample_rate = 8_000;
        let mut samples = vec![0.0; sample_rate as usize * 8];
        for index in (0..samples.len()).step_by(sample_rate as usize / 2) {
            for (offset, sample) in samples[index..].iter_mut().take(32).enumerate() {
                *sample = 1.0 - offset as f32 / 32.0;
            }
        }
        let (rate, consistency) = beat_path(&samples, sample_rate, 8.0);
        assert!(
            rate.value
                .is_some_and(|value| (115.0..=125.0).contains(&value))
        );
        assert!(consistency.value.is_some_and(|value| value > 0.9));
    }

    #[test]
    fn identifies_a_major_triad_as_major() {
        let sample_rate = 8_000;
        let samples: Vec<f32> = (0..sample_rate as usize * 3)
            .map(|index| {
                let time = index as f64 / sample_rate as f64;
                ((std::f64::consts::TAU * 261.63 * time).sin()
                    + (std::f64::consts::TAU * 329.63 * time).sin()
                    + (std::f64::consts::TAU * 392.00 * time).sin()) as f32
                    / 3.0
            })
            .collect();
        let (mode, _, movement) = tonal_features(&samples, sample_rate, 3.0);
        assert!(mode.value.is_some_and(|value| value > 0.0));
        assert!(movement.value.is_some_and(|value| value < 0.05));
    }

    #[test]
    fn spectral_summaries_average_across_the_whole_window() {
        let sample_rate = 8_000;
        let half = sample_rate as usize * 2;
        let mut samples = vec![0.0; half * 2];
        for (index, sample) in samples.iter_mut().enumerate() {
            let time = index as f64 / sample_rate as f64;
            *sample = if index < half {
                (std::f64::consts::TAU * 200.0 * time).sin()
            } else {
                (std::f64::consts::TAU * 2_000.0 * time).sin()
            } as f32
                / 2.0;
        }
        let window = analyze_window(&samples, sample_rate, 0.0);
        // The window opens with a 200 Hz tone; a first-frame-only summary
        // would report ~200 Hz. The whole-window average must see the 2 kHz half.
        let brightness = window.brightness_hz.value.unwrap();
        assert!(brightness > 800.0, "brightness={brightness}");
        let spread = window.spectral_spread_hz.value.unwrap();
        assert!(spread > 300.0, "spread={spread}");
    }

    #[test]
    fn windows_carry_descriptor_sequences_and_extra_scalars() {
        let sample_rate = 48_000;
        let samples: Vec<f32> = (0..sample_rate as usize * 3)
            .map(|index| {
                (std::f64::consts::TAU * 440.0 * index as f64 / sample_rate as f64).sin() as f32
                    * 0.5
            })
            .collect();
        let audio = AudioBuffer {
            sample_rate,
            source_channels: 1,
            samples: samples.clone(),
            channel_samples: vec![samples],
            channel_layout: AnalysisChannelLayout::Mono,
        };
        let windows = analyze(&audio);
        assert_eq!(windows.len(), 1);
        let window = &windows[0];
        let expected: &[&str] = &[
            descriptors::SEQUENCE_MFCC,
            descriptors::SEQUENCE_MFCC_DELTA,
            descriptors::SEQUENCE_MFCC_DELTA2,
            descriptors::SEQUENCE_LOG_MEL,
            descriptors::SEQUENCE_BARK_ENERGY,
            descriptors::SEQUENCE_BARK_FLUX,
            descriptors::SEQUENCE_SPECTRAL_SHAPE,
            descriptors::SEQUENCE_ONSET_ENVELOPE,
            descriptors::SEQUENCE_CHROMA,
            descriptors::SEQUENCE_TONAL_CENTROID,
            descriptors::SEQUENCE_TEMPOGRAM,
            descriptors::SEQUENCE_MODULATION_DFT,
            descriptors::SEQUENCE_RECURRENCE_NOVELTY,
        ];
        assert_eq!(window.sequences.len(), expected.len());
        for name in expected {
            let sequence = window
                .sequences
                .iter()
                .find(|sequence| &sequence.name == name)
                .unwrap_or_else(|| panic!("missing sequence {name}"));
            assert_eq!(sequence.values.len() % sequence.dimensions, 0, "{name}");
            assert!(
                sequence.values.iter().all(|value| value.is_finite()),
                "{name}"
            );
            assert!(sequence.hop_seconds > 0.0, "{name}");
            assert!(!sequence.method.is_empty(), "{name}");
        }
        let mfcc = window
            .sequences
            .iter()
            .find(|sequence| sequence.name == descriptors::SEQUENCE_MFCC)
            .unwrap();
        assert_eq!(mfcc.dimensions, 13);
        assert_eq!(
            mfcc.values.len() / 13,
            (sample_rate as usize * 3 - 1_024) / 512 + 1
        );

        for name in [
            descriptors::SCALAR_FRAME_POWER_DB_MEAN,
            descriptors::SCALAR_SPECTRAL_SKEW_MEAN,
            descriptors::SCALAR_SPECTRAL_KURTOSIS_MEAN,
            descriptors::SCALAR_ONSET_PEAK_RATE,
            descriptors::SCALAR_TEMPOGRAM_PEAK_BPM,
            descriptors::SCALAR_MODULATION_PEAK,
            descriptors::SCALAR_RECURRENCE_MEDIAN_SIMILARITY,
        ] {
            let entry = window
                .extra_scalars
                .iter()
                .find(|(key, _)| key == name)
                .unwrap_or_else(|| panic!("missing extra scalar {name}"));
            assert!(
                entry.1.value.is_none_or(|value| value.is_finite()),
                "{name}"
            );
            assert!(!entry.1.method.is_empty(), "{name}");
        }
    }

    #[test]
    fn major_triad_projects_onto_the_unit_radius_thirds_circle() {
        let sample_rate = 48_000_u32;
        let samples: Vec<f32> = (0..sample_rate as usize * 3)
            .map(|index| {
                let time = index as f64 / sample_rate as f64;
                ((std::f64::consts::TAU * 261.63 * time).sin()
                    + (std::f64::consts::TAU * 329.63 * time).sin()
                    + (std::f64::consts::TAU * 415.30 * time).sin()) as f32
                    / 3.0
            })
            .collect();
        let window = analyze_window(&samples, sample_rate, 0.0);
        let tonal = window
            .sequences
            .iter()
            .find(|sequence| sequence.name == descriptors::SEQUENCE_TONAL_CENTROID)
            .unwrap();
        let frames = tonal.values.len() / descriptors::TONAL_CENTROID_DIMENSIONS;
        assert!(frames > 0);
        // Published Harte mapping [7/6, 3/2, 2/3]*pi with radii [1, 1, 0.5]:
        // a C-E-G# cluster (classes 0, 4, 8) coincides on the 3/2-pi
        // minor-thirds circle (radius 1), so pair (dims 2, 3) collapses onto
        // its cosine axis with magnitude near 1, while the final 2/3-pi pair
        // (radius 0.5) averages the triad to nearly zero.
        let mean = |dimension: usize| {
            tonal
                .values
                .iter()
                .skip(dimension)
                .step_by(descriptors::TONAL_CENTROID_DIMENSIONS)
                .map(|value| f64::from(*value))
                .sum::<f64>()
                / frames as f64
        };
        assert!(mean(3) > 0.6, "unit-circle cosine={}", mean(3));
        assert!(mean(2).abs() < 0.3, "unit-circle sine={}", mean(2));
        let final_magnitude = (mean(4) * mean(4) + mean(5) * mean(5)).sqrt();
        assert!(
            final_magnitude < 0.15,
            "final pair magnitude={final_magnitude}"
        );
    }

    #[test]
    fn lra_relative_gate_uses_mean_gated_block_energy() {
        let sample_rate = 48_000_u32;
        let loud: Vec<f32> = (0..sample_rate as usize * 2)
            .map(|index| {
                (std::f64::consts::TAU * 1_000.0 * index as f64 / sample_rate as f64).sin() as f32
            })
            .collect();
        let quiet_amplitude = (10f64.powf(-25.0 / 20.0) * std::f64::consts::SQRT_2) as f32;
        let quiet: Vec<f32> = (0..sample_rate as usize * 6)
            .map(|index| {
                (std::f64::consts::TAU * 1_000.0 * index as f64 / sample_rate as f64).sin() as f32
                    * quiet_amplitude
            })
            .collect();
        let samples = [loud, quiet].concat();
        let (loudness, lra) =
            loudness_features(&[&samples], AnalysisChannelLayout::Mono, sample_rate);
        assert!(loudness.value.is_some());
        let lra = lra.value.unwrap_or_else(|| panic!("lra unavailable"));
        // Gating against the integrated loudness (about -4 LUFS, so a -24 LUFS
        // threshold) would exclude every quiet 3 s block (-25.7 LUFS) and
        // collapse the spread to ~3 LU. The Tech 3342 gate is the mean
        // absolute-gated block energy (about -11.4 LUFS, threshold -31.4),
        // which keeps the quiet blocks and yields LRA around 20 LU.
        assert!(lra > 15.0, "lra={lra}");
    }
}
