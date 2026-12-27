//! Small, dependency-free signal-processing primitives derived from standard definitions.

/// Returns one-sided Hann-windowed power-spectrum bins for a power-of-two frame size.
pub fn power_spectrum(samples: &[f32], size: usize) -> Option<Vec<f64>> {
    if samples.len() < size || !size.is_power_of_two() {
        return None;
    }
    let mut values: Vec<(f64, f64)> = samples
        .iter()
        .take(size)
        .enumerate()
        .map(|(index, sample)| {
            let window =
                0.5 - 0.5 * (std::f64::consts::TAU * index as f64 / (size - 1) as f64).cos();
            (f64::from(*sample) * window, 0.0)
        })
        .collect();

    let mut reversed = 0;
    for index in 1..size {
        let mut bit = size >> 1;
        while reversed & bit != 0 {
            reversed &= !bit;
            bit >>= 1;
        }
        reversed |= bit;
        if index < reversed {
            values.swap(index, reversed);
        }
    }
    let mut width = 2;
    while width <= size {
        let angle = -std::f64::consts::TAU / width as f64;
        let step = (angle.cos(), angle.sin());
        for start in (0..size).step_by(width) {
            let (mut twiddle_re, mut twiddle_im) = (1.0, 0.0);
            for offset in 0..width / 2 {
                let even = values[start + offset];
                let odd = values[start + offset + width / 2];
                let transformed = (
                    twiddle_re * odd.0 - twiddle_im * odd.1,
                    twiddle_re * odd.1 + twiddle_im * odd.0,
                );
                values[start + offset] = (even.0 + transformed.0, even.1 + transformed.1);
                values[start + offset + width / 2] =
                    (even.0 - transformed.0, even.1 - transformed.1);
                (twiddle_re, twiddle_im) = (
                    twiddle_re * step.0 - twiddle_im * step.1,
                    twiddle_re * step.1 + twiddle_im * step.0,
                );
            }
        }
        width *= 2;
    }
    Some(
        values[..=size / 2]
            .iter()
            .map(|(re, im)| re * re + im * im)
            .collect(),
    )
}

pub fn support(samples: &[f32]) -> f32 {
    samples
        .chunks(1024)
        .filter(|frame| frame.iter().any(|x| x.abs() > 0.000316))
        .count() as f32
        / samples.len().div_ceil(1024).max(1) as f32
}

/// Local maxima above -40 dB, with quadratic interpolation in log amplitude.
pub fn peaks(samples: &[f32], size: usize, rate: u32) -> Vec<(f64, f64)> {
    let Some(power) = power_spectrum(samples, size) else {
        return vec![];
    };
    let floor = power.iter().copied().fold(0., f64::max) * 1e-4;
    power
        .windows(3)
        .enumerate()
        .filter_map(|(i, p)| {
            if p[1] <= floor || p[1] <= p[0] || p[1] < p[2] {
                return None;
            }
            let [a, b, c] = [p[0], p[1], p[2]].map(|x| 0.5 * x.max(1e-30).ln());
            let delta = 0.5 * (a - c) / (a - 2. * b + c);
            Some((
                (i as f64 + 1. + delta) * rate as f64 / size as f64,
                (b - 0.25 * (a - c) * delta).exp(),
            ))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spectrum_peak_matches_a_sine_frequency() {
        let sample_rate = 8_192.0;
        let samples: Vec<f32> = (0..512)
            .map(|index| (std::f64::consts::TAU * 512.0 * index as f64 / sample_rate).sin() as f32)
            .collect();
        let spectrum = power_spectrum(&samples, 512).unwrap();
        let peak = spectrum
            .iter()
            .enumerate()
            .max_by(|left, right| left.1.total_cmp(right.1))
            .unwrap()
            .0;
        assert_eq!(peak, 32);
    }
}
