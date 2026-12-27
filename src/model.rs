//! Fixed layout exported by scripts/train_population_head.py. No tensor runtime.
pub(crate) const SCALARS: [&str; 28] = [
    "loudness_dbfs",
    "dynamics_db",
    "rhythmic_activity_onsets_per_second",
    "pulse_clarity",
    "brightness_hz",
    "roughness",
    "mode",
    "tonal_movement",
    "tonal_clarity",
    "tempo_bpm",
    "beat_path_bpm",
    "beat_path_interval_consistency",
    "zcr",
    "crest_factor",
    "spectral_spread_hz",
    "spectral_rolloff_hz",
    "spectral_flatness",
    "spectral_slope",
    "spectral_contrast",
    "chroma_concentration",
    "tempogram_strength",
    "tempogram_peak_bpm",
    "modulation_dft_peak_ratio",
    "novelty_rate",
    "ioi_variability_cv",
    "recurrence_median_similarity",
    "spectral_skew_mean",
    "spectral_kurtosis_mean",
];
pub const WIDTH: usize = 85;
const H: usize = 64;
const COUNT: usize = 3 * WIDTH + H * WIDTH + 3 * H + 10 * H + 10;
const FILTERS: usize = 9 * (2 * 8 + 8 * 12 + 12 * 16) + 8 + 12 + 16;
const RESIDUAL: usize = FILTERS + 2 * (WIDTH + 32 + 1);
const DUAL_RESIDUAL: usize = RESIDUAL + FILTERS + 2 * 32;

pub struct Model {
    pub(crate) band_rhythm: bool,
    pub(crate) energy_changes: bool,
    pub(crate) peak_energy: bool,
    pub(crate) blended_mfcc: bool,
    params: Vec<f64>,
    pub weights_sha256: String,
}

impl Model {
    /// Accept only the offline exporter's fixed JSON layout.
    pub fn parse(text: &str) -> Result<Self, &'static str> {
        let (header, tail) = text
            .trim()
            .split_once(",\"parameters\":[")
            .ok_or("missing parameters")?;
        let hash = header
            .split_once("\"weights_sha256\": \"")
            .and_then(|(_, v)| v.strip_suffix('"'))
            .ok_or("missing provenance")?;
        if !header.contains("\"version\": \"explicit-v1.5\"")
            || hash.len() != 64
            || !hash.bytes().all(|v| v.is_ascii_hexdigit())
            || text.len() >= 100000
        {
            return Err("invalid population model");
        }
        let mut params = tail
            .strip_suffix("]}")
            .ok_or("invalid parameters")?
            .split(',')
            .map(str::parse::<f64>)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| "invalid number")?;
        let residual = if header.contains("\"selected\": \"dual_temporal\"") {
            if !header.contains("\"parameter_scale\": 1000000}") {
                return Err("invalid fixed-point scale");
            }
            DUAL_RESIDUAL
        } else if header.contains("\"selected\": \"temporal\"") {
            RESIDUAL
        } else {
            0
        };
        if params.len() != COUNT + residual
            || residual != 0 && !header.contains("\"seq.blended32_40_mfcc_std_00\"")
            || params.iter().any(|v| !v.is_finite() || v.abs() > 1e20)
            || params[2 * WIDTH..3 * WIDTH].iter().any(|v| *v < 1e-10)
        {
            return Err("invalid model shape or scale");
        }
        if residual == DUAL_RESIDUAL {
            for value in &mut params[3 * WIDTH..] {
                *value /= 1_000_000.;
            }
        }
        Ok(Self {
            band_rhythm: header.contains("\"seq.band_rhythm_00\""),
            energy_changes: header.contains("energy_change_00\""),
            peak_energy: header.contains("\"seq.peak_energy_change_00\""),
            blended_mfcc: header.contains("\"seq.blended32_40_mfcc_std_00\""),
            params,
            weights_sha256: hash.into(),
        })
    }

    pub fn predict(&self, raw: &[f64; WIDTH], mel: &[u8]) -> Option<([f64; 10], f64)> {
        let p = &self.params;
        let mut x = [0.; WIDTH];
        let mut squared = 0.;
        for (i, v) in x.iter_mut().enumerate() {
            let value = if raw[i].is_finite() { raw[i] } else { p[i] };
            let z = (value - p[WIDTH + i]) / p[2 * WIDTH + i];
            squared += z * z;
            *v = z.clamp(-5., 5.);
        }
        // Diagonal Mahalanobis radius in training-standardized input space.
        let uncertainty = (squared / WIDTH as f64).sqrt();
        let (w, rest) = p[3 * WIDTH..].split_at(H * WIDTH);
        let mut hidden: [f64; H] =
            std::array::from_fn(|i| rest[i] + dot(&w[i * WIDTH..][..WIDTH], &x));
        let mean = hidden.iter().sum::<f64>() / H as f64;
        let std = (hidden.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / H as f64 + 1e-5).sqrt();
        for (i, v) in hidden.iter_mut().enumerate() {
            let z = (*v - mean) / std * rest[H + i] + rest[2 * H + i];
            *v = z / (1. + (-z).exp());
        }
        let (w, b) = rest[3 * H..].split_at(10 * H);
        let mut out: [f64; 10] = std::array::from_fn(|i| b[i] + dot(&w[i * H..][..H], &hidden));
        if p.len() > COUNT {
            let banks = if p.len() == COUNT + DUAL_RESIDUAL {
                2
            } else {
                1
            };
            let (filters, beta) = p[COUNT..].split_at(banks * FILTERS);
            let mut h = Vec::with_capacity(32 * banks);
            for bank in filters.chunks_exact(FILTERS) {
                h.extend(temporal_features(bank, mel)?);
            }
            let bias = WIDTH + h.len();
            for (value, row) in out[8..].iter_mut().zip(beta.chunks_exact(bias + 1)) {
                *value += dot(&x, &row[..WIDTH]) + dot(&h, &row[WIDTH..bias]) + row[bias];
            }
        }
        Some((out, uncertainty))
    }
}

fn temporal_features(mut params: &[f64], mel: &[u8]) -> Option<[f64; 32]> {
    let blocks = mel.len() / 640;
    if blocks == 0 || !mel.len().is_multiple_of(160) {
        return None;
    }
    // Match the training crop, cycling short bodies after four-frame pooling.
    let (mut height, mut width, mut channels) = (32, 672, 2);
    let mut x = vec![0.; channels * height * width];
    for band in 0..height {
        let offset = band * width;
        for t in 0..width {
            let mut sum = 0f32;
            for i in 0..4 {
                let j = (t % blocks) * 640 + i * 160 + band * 4;
                sum += f32::from_le_bytes(mel[j..j + 4].try_into().ok()?);
            }
            x[offset + t] = (sum / 4.).clamp(-12., 10.) as f64;
        }
        let mean = x[offset..offset + width].iter().sum::<f64>() / width as f64;
        for j in offset..offset + width {
            x[height * width + j] = (x[j] - mean) / 2.;
            x[j] = (x[j] + 2.) / 4.;
        }
    }
    for outputs in [8, 12, 16] {
        let (weights, tail) = params.split_at(outputs * channels * 9);
        let (bias, tail) = tail.split_at(outputs);
        params = tail;
        let plane = height * width;
        let mut next = vec![0.; outputs * plane / 4];
        let mut sums = vec![0.; plane];
        for (o, &b) in bias.iter().enumerate() {
            sums.fill(b);
            // Accumulate one kernel tap at a time across contiguous time samples.
            for c in 0..channels {
                for dy in 0..3_usize {
                    for dx in 0..3_usize {
                        let k = weights[(o * channels + c) * 9 + dy * 3 + dx];
                        let left = 1_usize.saturating_sub(dx);
                        let len = width - dx.abs_diff(1);
                        for y in 1_usize.saturating_sub(dy)..height - dy.saturating_sub(1) {
                            let dst = y * width + left;
                            let src = c * plane + (y + dy - 1) * width + left + dx - 1;
                            for (v, s) in sums[dst..dst + len].iter_mut().zip(&x[src..src + len]) {
                                *v += k * s;
                            }
                        }
                    }
                }
            }
            for (j, &s) in sums.iter().enumerate() {
                next[o * plane / 4 + j / (2 * width) * (width / 2) + (j % width) / 2] +=
                    0.25 * s / (1. + (-s).exp());
            }
        }
        x = next;
        height /= 2;
        width /= 2;
        channels = outputs;
    }
    let mut h = [0.; 32];
    for (c, plane) in x.chunks_exact(height * width).enumerate() {
        let mut curve = [0.; 84];
        for (i, s) in plane.iter().enumerate() {
            curve[i % width] += s / height as f64;
        }
        h[c] = curve.iter().sum::<f64>() / width as f64;
        h[c + 16] = (curve.iter().map(|s| (s - h[c]).powi(2)).sum::<f64>() / width as f64).sqrt();
    }
    Some(h)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

// Pool the full filterbank with its lower 32 bands to reduce codec sensitivity.
pub(crate) fn blend_mfcc(raw: &mut [f64; WIDTH], data: &[u8]) {
    let basis: [[f64; 32]; 13] = std::array::from_fn(|k| {
        std::array::from_fn(|j| {
            if k == 0 {
                1. / 32_f64.sqrt()
            } else {
                ((j as f64 + 0.5) * k as f64 * std::f64::consts::PI / 32.).cos() / 4.
            }
        })
    });
    let mut c = Vec::new();
    for frame in data.chunks_exact(160) {
        let m: [f64; 32] = std::array::from_fn(|j| {
            f32::from_le_bytes(frame[4 * j..4 * j + 4].try_into().unwrap()) as f64
        });
        c.extend(basis.iter().map(|b| dot(b, &m) as f32));
    }
    let d = crate::descriptors::delta(&c, 13);
    let n = (c.len() / 13) as f64;
    for i in 0..13 {
        let coeff = c.iter().skip(i).step_by(13).map(|&v| f64::from(v));
        let mean = coeff.clone().sum::<f64>() / n;
        let var = coeff.map(|v| (v - mean).powi(2)).sum::<f64>() / n;
        let ms = d
            .iter()
            .skip(i)
            .step_by(13)
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            / n;
        raw[41 + i] = (raw[41 + i] + var.sqrt()) / 2.;
        raw[54 + i] = (raw[54 + i] + ms.sqrt()) / 2.;
    }
}

pub(crate) fn summarize(
    raw: &mut [f64; WIDTH],
    name: &str,
    data: &[u8],
    energy_changes: bool,
    peak_energy: bool,
) -> Result<(), rusqlite::Error> {
    if name == "log_mel" {
        if !data.len().is_multiple_of(160) || data.len() < 96 * 160 {
            return Err(rusqlite::Error::InvalidQuery);
        }
        let mel: Vec<_> = data
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64)
            .collect();
        let mut bands = Vec::new();
        for (i, (a, b)) in [(0, 3), (3, 9), (9, 18), (18, 32)].into_iter().enumerate() {
            if energy_changes {
                let env: Vec<_> = mel
                    .chunks_exact(40)
                    .map(|row| {
                        let band = &row[a..b];
                        if peak_energy {
                            (band.iter().map(|x| (2. * x).exp()).sum::<f64>() / band.len() as f64)
                                .ln()
                                / 2.
                        } else {
                            band.iter().sum::<f64>() / band.len() as f64
                        }
                    })
                    .collect();
                if env.len() <= 188 {
                    return Err(rusqlite::Error::InvalidQuery);
                }
                for (j, lag) in [6, 47, 188].into_iter().enumerate() {
                    let n = (env.len() - lag) as f64;
                    let diff = env[lag..].iter().zip(&env).map(|(x, y)| x - y);
                    let mean = diff.clone().sum::<f64>() / n;
                    raw[29 + j * 4 + i] =
                        (diff.map(|d| (d - mean).powi(2)).sum::<f64>() / n).sqrt();
                }
            }
            let mut flux: Vec<_> = (40..mel.len())
                .step_by(40)
                .map(|t| {
                    (a..b)
                        .map(|j| (mel[t + j] - mel[t + j - 40]).max(0.))
                        .sum::<f64>()
                        / (b - a) as f64
                })
                .collect();
            let n = flux.len();
            let mean = flux.iter().sum::<f64>() / n as f64;
            for f in &mut flux {
                *f -= mean;
            }
            let norm = dot(&flux, &flux).sqrt();
            raw[81 + i] = mean;
            raw[77 + i] = norm / (n as f64).sqrt() / mean.max(1e-8);
            for f in &mut flux {
                *f /= norm.max(1e-8);
            }
            raw[73 + i] = (20..95)
                .map(|lag| dot(&flux[lag..], &flux[..n - lag]))
                .fold(f64::NEG_INFINITY, f64::max);
            bands.push(flux);
        }
        let mut k = 67;
        for (i, band) in bands.iter().enumerate() {
            for other in &bands[i + 1..] {
                raw[k] = dot(band, other);
                k += 1;
            }
        }
        return Ok(());
    }
    let (offset, width) = match name {
        "mfcc" => (28, 13),
        "mfcc_delta" => (54, 13),
        "chroma" => (67, 12),
        "tonal_centroid" => (79, 6),
        _ => return Err(rusqlite::Error::InvalidQuery),
    };
    if !data.len().is_multiple_of(width * 4) {
        return Err(rusqlite::Error::InvalidQuery);
    }
    if data.is_empty() {
        return Ok(());
    }
    let n = (data.len() / (width * 4)) as f64;
    for i in 0..width {
        let values = data
            .chunks_exact(4)
            .skip(i)
            .step_by(width)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()) as f64);
        let mean = if name == "mfcc_delta" {
            0.
        } else {
            values.clone().sum::<f64>() / n
        };
        let deviation = (values.map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt();
        if name == "mfcc" {
            if !energy_changes || i == 0 {
                raw[offset + i] = mean;
            }
            raw[offset + width + i] = deviation;
        } else {
            raw[offset + i] = deviation;
        }
    }
    Ok(())
}

#[test]
fn fallback_and_layer_normalization() {
    assert!(Model::parse("{}").is_err());
    let mut params = vec![0.; COUNT];
    params[2 * WIDTH..3 * WIDTH].fill(1.);
    params[3 * WIDTH + H * WIDTH + 2 * H] = 1.;
    params[3 * WIDTH + H * WIDTH + 3 * H] = 1.;
    let m = Model {
        band_rhythm: false,
        energy_changes: false,
        peak_energy: false,
        blended_mfcc: false,
        params,
        weights_sha256: String::new(),
    };
    let (out, u) = m.predict(&[f64::NAN; WIDTH], &[]).unwrap();
    assert_eq!(u, 0.);
    assert!((out[0] - 0.7310585786).abs() < 1e-9);
}

#[test]
fn dual_filter_scale_and_bias() {
    let mut params = vec![0.; COUNT + DUAL_RESIDUAL];
    params[2 * WIDTH..3 * WIDTH].fill(1.);
    *params.last_mut().unwrap() = 125000.;
    let text = format!(
        r#"{{"version": "explicit-v1.5", "selected": "dual_temporal", "inputs":["seq.blended32_40_mfcc_std_00"], "cv":{{"parameter_scale": 1000000}}, "weights_sha256": "{}","parameters":[{}]}}"#,
        "0".repeat(64),
        params
            .iter()
            .map(f64::to_string)
            .collect::<Vec<_>>()
            .join(",")
    );
    let model = Model::parse(&text).unwrap();
    assert!(model.predict(&[0.; WIDTH], &[]).is_none());
    assert_eq!(model.predict(&[0.; WIDTH], &[0; 640]).unwrap().0[9], 0.125);
    assert!(Model::parse(&text.replace("1000000}", "10000}")).is_err());
}

#[test]
fn temporal_pooling_and_missing_sequences() {
    let mut p = vec![0.; FILTERS];
    p[FILTERS - 16] = 1.;
    assert!(temporal_features(&p, &[]).is_none());
    let h = temporal_features(&p, &[0; 640]).unwrap();
    assert!((h[0] - 0.7310585786).abs() < 1e-9);
    assert!(h[1..].iter().all(|v| v.abs() < 1e-12));
}

#[test]
fn narrow_cepstrum_ignores_high_band_changes() {
    let mut raw = [2.; WIDTH];
    let data: Vec<_> = (0..400)
        .map(|i| if i % 40 >= 32 { i as f32 } else { 0. })
        .flat_map(f32::to_le_bytes)
        .collect();
    blend_mfcc(&mut raw, &data);
    assert_eq!(raw[41..67], [1.; 26]);
}

#[test]
fn periodic_bands_are_synchronous() {
    let mut x = [f64::NAN; WIDTH];
    let data: Vec<_> = (0..400)
        .flat_map(|i| if i % 40 == 1 { [1f32; 40] } else { [0.; 40] })
        .flat_map(f32::to_le_bytes)
        .collect();
    summarize(&mut x, "log_mel", &data, true, true).unwrap();
    let expected = x[29..41].to_vec();
    assert!(expected.iter().all(|v| *v > 0.));
    summarize(&mut x, "mfcc", &[0; 52], true, true).unwrap();
    assert_eq!(x[29..41], expected);
    assert!(x[67..73].iter().all(|v| (*v - 1.).abs() < 1e-10));
    assert!(x[73..77].iter().all(|v| *v > 0.89));
    assert!(summarize(&mut x, "log_mel", &data[1..], true, true).is_err());
}
