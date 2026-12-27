//! Online diagonal Laplace approximation for a noisy logistic listener.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    // Mood, sound, signed energy trajectory, acceptance threshold.
    pub mean: [f64; 4],
    variance: [f64; 4],
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            mean: [1.2, 1., 0., -1.5],
            variance: [0.64, 0.64, 0.49, 0.64],
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Transition {
    pub axes: [f64; 3],
    pub fixed: f64,
}

fn sigmoid(x: f64) -> f64 {
    1. / (1. + (-x).exp())
}
fn entropy(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1. - 1e-12);
    -p * p.ln() - (1. - p) * (1. - p).ln()
}
impl Transition {
    pub fn score(self, p: &Profile) -> f64 {
        self.fixed
            + self
                .axes
                .iter()
                .zip(p.mean)
                .map(|(x, w)| x * w)
                .sum::<f64>()
    }
    pub fn contrast(self, b: Self) -> Self {
        Self {
            axes: std::array::from_fn(|i| self.axes[i] - b.axes[i]),
            fixed: self.fixed - b.fixed,
        }
    }
    // Integrate the projected Gaussian with five-point Gauss–Hermite quadrature.
    pub fn information(self, p: &Profile) -> f64 {
        let sd = self
            .axes
            .iter()
            .zip(p.variance)
            .map(|(x, v)| x * x * v)
            .sum::<f64>()
            .sqrt();
        let m = self.score(p);
        let mut average = 0.;
        let mut conditional = 0.;
        for (z, w) in [
            (0., 8. / 15.),
            (1.35562618, 0.222075922),
            (-1.35562618, 0.222075922),
            (2.85697001, 0.01125741133333333),
            (-2.85697001, 0.01125741133333333),
        ] {
            let prob = sigmoid(m + z * sd);
            average += w * prob;
            conditional += w * entropy(prob);
        }
        entropy(average) - conditional
    }
}
impl Profile {
    fn observe(&mut self, t: Transition, y: f64, accept: bool, weight: f64) {
        let [a, b, c] = t.axes;
        let x = [a, b, c, if accept { -1. } else { 0. }];
        let m = t.score(self) + x[3] * self.mean[3];
        let v = x
            .iter()
            .zip(self.variance)
            .map(|(d, s)| d * d * s)
            .sum::<f64>();
        let mut z = m;
        for _ in 0..6 {
            let p = sigmoid(z);
            z -= (z - m + weight * v * (p - y)) / (1. + weight * v * p * (1. - p));
        }
        let p = sigmoid(z);
        let h = weight * p * (1. - p);
        for (i, d) in x.into_iter().enumerate() {
            let gain = self.variance[i] * d;
            self.mean[i] += gain * weight * (y - p);
            self.variance[i] -= gain * gain * h / (1. + h * v);
        }
        for w in &mut self.mean[..2] {
            *w = w.max(0.1);
        }
    }
    pub fn pair(&mut self, a: Transition, b: Transition, answer: &str) -> Result<(), &'static str> {
        match answer {
            "A" | "B" => self.observe(a.contrast(b), f64::from(answer == "A"), false, 1.),
            "both" | "neither" => {
                let yes = answer == "both";
                // Average the two update orders so swapping the buttons is immaterial.
                let mut reverse = *self;
                self.feedback(a, yes);
                self.feedback(b, yes);
                reverse.feedback(b, yes);
                reverse.feedback(a, yes);
                for i in 0..4 {
                    self.mean[i] = (self.mean[i] + reverse.mean[i]) / 2.;
                    self.variance[i] = (self.variance[i] + reverse.variance[i]) / 2.;
                }
                if yes {
                    self.observe(a.contrast(b), 0.5, false, 0.2);
                }
            }
            "skip" => (),
            _ => return Err("invalid choice"),
        }
        Ok(())
    }
    pub fn feedback(&mut self, t: Transition, fit: bool) {
        self.observe(t, f64::from(fit), true, 1.);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn separate_threshold() {
        let a = Transition {
            axes: [-1., 0., 0.5],
            fixed: 0.,
        };
        let b = Transition::default();
        let mut p = Profile::default();
        let start = p;
        p.pair(a, b, "skip").unwrap();
        assert_eq!(p, start);
        p.pair(a, b, "A").unwrap();
        assert_eq!(p.mean[3], start.mean[3]);
        assert!(p.mean[2] > 0.);
        for answer in ["both", "neither"] {
            let mut q = start;
            q.pair(a, b, answer).unwrap();
            assert_eq!(q.mean[3] < start.mean[3], answer == "both");
        }
        assert!(a.information(&p) > b.information(&p));
    }
}
