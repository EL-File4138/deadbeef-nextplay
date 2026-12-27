//! Directional sequencing. Identity groups are connected components, so even
//! alternate encodings credited to different artists stay in the same split.
use crate::personal::{Profile, Transition};

#[derive(Default, Clone)]
pub struct Edge {
    pub db: f64,
    pub brightness: f64,
    pub chroma: [f64; 12],
}
#[derive(Default, Clone)]
pub struct Track {
    pub group: usize,
    pub recording: usize,
    pub valence: f64,
    pub arousal: f64,
    pub uncertainty: f64,
    pub tempo: f64,
    pub pulse: f64,
    pub brightness: f64,
    pub roughness: f64,
    pub texture: [f64; 30],
    pub intro: Edge,
    pub outro: Edge,
}
fn tempo_jump(a: f64, b: f64) -> f64 {
    if a.min(b) <= 0. {
        return 0.25;
    }
    let octaves = (a / b).log2();
    (octaves - octaves.round()).abs()
}
impl Track {
    pub fn transition(&self, b: &Self) -> Transition {
        let energy = (b.arousal - self.arousal) / 0.25;
        let mood = ((b.valence - self.valence) / 0.22).powi(2) + energy.powi(2);
        let rhythm = 2. * tempo_jump(self.tempo, b.tempo) + 0.35 * (self.pulse - b.pulse).abs();
        let tone =
            0.3 * ((self.brightness - b.brightness).abs() + (self.roughness - b.roughness).abs());
        let (x, y) = (&self.outro, &b.intro);
        let harmonic = x
            .chroma
            .iter()
            .zip(y.chroma)
            .map(|(a, b)| (a - b).abs())
            .sum::<f64>();
        let boundary = (x.db - y.db).abs() / 16.
            + (x.brightness - y.brightness).abs() / 2500.
            + 0.5 * harmonic;
        let risk = (b.uncertainty - 1.).max(0.).ln_1p();
        Transition {
            axes: [-mood, -(rhythm + tone + boundary), energy],
            fixed: -0.35 * risk,
        }
    }
}
pub fn explanation(t: Transition, p: &Profile) -> String {
    let labels = [
        "mood distance",
        "rhythm, tone and handoff",
        if t.axes[2] >= 0. {
            "energy lift"
        } else {
            "energy drop"
        },
        "uncertainty",
    ];
    let mut parts = [0, 1, 2, 3].map(|i| {
        (
            labels[i],
            if i == 3 {
                t.fixed
            } else {
                t.axes[i] * p.mean[i]
            },
        )
    });
    parts.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    format!(
        "{} {:+.2} · {} {:+.2}",
        parts[0].0, parts[0].1, parts[1].0, parts[1].1
    )
}
pub fn eligible(tracks: &[Track], history: &[usize], pool: &[usize]) -> Vec<(usize, Transition)> {
    candidates(tracks, history, pool, 30, 5)
}

fn candidates(
    tracks: &[Track],
    history: &[usize],
    pool: &[usize],
    recordings: usize,
    artists: usize,
) -> Vec<(usize, Transition)> {
    let Some(&last) = history.last() else {
        return vec![];
    };
    let mut options = vec![];
    for &j in pool {
        let b = &tracks[j];
        if history
            .iter()
            .rev()
            .take(recordings)
            .enumerate()
            .any(|(age, &i)| {
                tracks[i].recording == b.recording || (age < artists && tracks[i].group == b.group)
            })
        {
            continue;
        }
        let t = tracks[last].transition(b);
        if t.axes[0] >= -2. && t.score(&Profile::default()) >= -4.5 && b.uncertainty <= 10. {
            options.push((j, t));
        }
    }
    options
}
pub fn best(options: &[(usize, Transition)], p: &Profile) -> Option<usize> {
    options
        .iter()
        .max_by(|a, b| a.1.score(p).total_cmp(&b.1.score(p)))
        .map(|a| a.0)
}
fn continuity(tracks: &[Track], history: &[usize], j: usize) -> f64 {
    let b = &tracks[j];
    let a = &tracks[*history.last().unwrap()];
    let mut cost = 0.;
    let mut total = 0.;
    for (&i, w) in history.iter().rev().zip([1., 0.7, 0.5, 0.3]) {
        let d = tracks[i]
            .texture
            .iter()
            .zip(b.texture)
            .enumerate()
            .map(|(k, (x, y))| {
                let scale = if k < 24 { 1. / 48. } else { 1. / 12. };
                scale * (x - y).powi(2)
            })
            .sum::<f64>();
        cost += w * d;
        total += w;
    }
    // Keep half-time matches possible, but don't reward repeated 4:1 aliases.
    let jump = if a.tempo.min(b.tempo) > 0. {
        (a.tempo / b.tempo).log2().abs().min(2.)
    } else {
        0.5
    };
    1.6 * cost / total + 0.45 * jump * jump
}

pub fn radio(tracks: &[Track], history: &[usize], pool: &[usize], p: &Profile) -> Option<usize> {
    let options = |h: &[usize]| {
        let mut recordings = (pool.len() / 2).clamp(1, 30);
        let mut artists = (pool.len() / 10).clamp(1, 5);
        loop {
            let picks = candidates(tracks, h, pool, recordings, artists);
            if !picks.is_empty() || (artists == 0 && recordings == 1) {
                break picks;
            }
            // Prefer a different recording by the same artist over a recent repeat.
            if artists > 0 {
                artists -= 1;
            } else {
                recordings = (recordings / 2).max(1);
            }
        }
    };
    let score = |h: &[usize], j, t: Transition| t.score(p) - continuity(tracks, h, j);
    let mut choices: Vec<_> = options(history)
        .into_iter()
        .map(|(j, t)| (j, score(history, j, t)))
        .collect();
    choices.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut path = history.to_vec();
    choices
        .into_iter()
        .take(12)
        .map(|(j, s)| {
            path.push(j);
            let exit = options(&path)
                .into_iter()
                .map(|(k, t)| score(&path, k, t))
                .max_by(f64::total_cmp)
                .unwrap_or(-100.);
            path.pop();
            (j, s + 0.45 * exit)
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|x| x.0)
}

pub fn query(tracks: &[Track], pool: &[usize], p: &Profile) -> Option<[usize; 3]> {
    let mut winner = None;
    let mut high = 1e-6;
    for &x in pool {
        if tracks[x].uncertainty > 5. {
            continue;
        }
        let options = eligible(tracks, &[x], pool);
        for (i, &(a, u)) in options.iter().enumerate() {
            for &(b, v) in &options[..i] {
                if tracks[a].group == tracks[b].group || tracks[a].recording == tracks[b].recording
                {
                    continue;
                }
                let information = u.contrast(v).information(p);
                if information > high {
                    high = information;
                    winner = Some([x, a, b]);
                }
            }
        }
    }
    winner
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn radio_relaxes_only_cooldowns() {
        let mut tracks: Vec<_> = (0..5)
            .map(|recording| Track {
                recording,
                ..Track::default()
            })
            .collect();
        let p = Profile::default();
        let history = [0, 1, 2, 3, 4];
        let pool = [0, 1, 2, 3, 4];
        assert!(matches!(radio(&tracks, &history, &pool, &p), Some(0..=2)));
        assert_eq!(radio(&tracks, &history, &[3, 4], &p), Some(3));
        tracks[0].recording = 4;
        tracks[1].valence = 1.;
        tracks[2].uncertainty = 20.;
        assert_eq!(radio(&tracks, &history, &[0, 1, 2, 4], &p), None);
    }
    #[test]
    fn radio_sustains_a_run_and_checks_the_next_exit() {
        let mut tracks: Vec<_> = (0..5)
            .map(|i| Track {
                group: i,
                recording: i,
                tempo: 50.,
                ..Track::default()
            })
            .collect();
        let p = Profile::default();
        tracks[2].tempo = 200.;
        tracks[3].tempo = 52.;
        assert_eq!(radio(&tracks, &[0, 1], &[2, 3], &p), Some(3));
        tracks[2].tempo = 50.;
        tracks[0].texture = [-1.; 30];
        tracks[2].texture = [1.; 30];
        tracks[3].texture = [-1.; 30];
        assert_eq!(radio(&tracks, &[0, 1], &[2, 3], &p), Some(3));
        tracks[2].texture = tracks[3].texture;
        tracks[4].texture = tracks[3].texture;
        tracks[4].tempo = 56.;
        tracks[2].outro.db = -90.;
        assert_eq!(radio(&tracks, &[0, 1], &[2, 3, 4], &p), Some(3));
    }
    #[test]
    fn directional_and_cooldown() {
        assert_eq!(tempo_jump(80., 160.), 0.);
        let mut tracks = vec![Track::default(); 4];
        tracks[1].group = 1;
        tracks[2].recording = 2;
        tracks[3].group = 3;
        tracks[3].recording = 3;
        tracks[3].outro.db = -12.;
        assert_ne!(
            tracks[0].transition(&tracks[3]).axes,
            tracks[3].transition(&tracks[0]).axes
        );
        assert_eq!(eligible(&tracks, &[0], &[0, 1, 2, 3]).len(), 1);
        tracks[3].uncertainty = 20.;
        assert!(eligible(&tracks, &[0], &[3]).is_empty());
    }
    #[test]
    fn six_noisy_answers_on_disjoint_artists() {
        let mut seed = 7321u64;
        let mut rand = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as f64 / 4294967296.
        };
        let tracks: Vec<_> = (0..150)
            .map(|i| Track {
                group: i,
                recording: i,
                valence: rand() * 0.6,
                arousal: rand() * 0.65,
                tempo: 70. + rand() * 95.,
                brightness: rand() * 4.,
                roughness: rand() * 3.,
                pulse: rand(),
                ..Track::default()
            })
            .collect();
        let held: Vec<_> = (48..150).collect();
        for truth in [
            [3., 0.15, 0., 0.],
            [0.15, 3., 0., 0.],
            [1., 1., 1.8, 0.],
            [1., 1., -1.8, 0.],
        ] {
            let mut listener = Profile::default();
            listener.mean = truth;
            let mut regret = [0.; 2];
            let mut recovered = 0;
            for _ in 0..60 {
                for (arm, total) in regret.iter_mut().enumerate() {
                    let mut p = Profile::default();
                    let mut pool: Vec<_> = (0..48).collect();
                    for _ in 0..6 {
                        let [x, a, b] = if arm == 0 {
                            query(&tracks, &pool, &p).unwrap()
                        } else {
                            loop {
                                let x = pool[(rand() * pool.len() as f64) as usize];
                                let options = eligible(&tracks, &[x], &pool);
                                if options.len() < 2 {
                                    continue;
                                }
                                let a = options[(rand() * options.len() as f64) as usize].0;
                                let b = options[(rand() * options.len() as f64) as usize].0;
                                if a != b {
                                    break [x, a, b];
                                }
                            }
                        };
                        let u = tracks[x].transition(&tracks[a]);
                        let v = tracks[x].transition(&tracks[b]);
                        let chance = 1. / (1. + (-u.contrast(v).score(&listener)).exp());
                        p.pair(u, v, if rand() < chance { "A" } else { "B" })
                            .unwrap();
                        pool.retain(|i| ![x, a, b].contains(i));
                    }
                    if arm == 0
                        && (if truth[2] == 0. {
                            (p.mean[0] - p.mean[1]) * (truth[0] - truth[1])
                        } else {
                            p.mean[2] * truth[2]
                        }) > 0.
                    {
                        recovered += 1;
                    }
                    for &x in &held {
                        let options = eligible(&tracks, &[x], &held);
                        let utility = |profile| {
                            tracks[x]
                                .transition(&tracks[best(&options, profile).unwrap()])
                                .score(&listener)
                        };
                        *total += utility(&listener) - utility(&p);
                    }
                }
            }
            eprintln!(
                "{truth:?} recovered {recovered}/60; regret {:?}",
                regret.map(|v| v / 6120.)
            );
            assert!(regret[0] < regret[1] && recovered >= 48);
        }
    }
}
