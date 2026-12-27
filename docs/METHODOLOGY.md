# Methodology

NextPlay separates deterministic signal measurement, population perceived-mood prediction, directional track-to-track transition scoring, and online preference adaptation into distinct stages.

## Construct and Measurement Principles

- Perceived mood, felt emotion, and continuation preference: audio descriptors and population valence/arousal (VA) models estimate the mood listeners typically perceive music to express rather than the emotion induced in an individual listener. Playlist sequencing is also directional and context-dependent: two tracks with similar static VA coordinates can still transition poorly if their tempo, vocal or timbral texture, or `outro -> intro` boundary clashes.
- Broadcast standards versus uncalibrated digital descriptors: integrated loudness and loudness range implement ITU-R BS.1770 and EBU Tech 3342 weighting and gating on recognized channel layouts. Brightness, peak-pair dissonance, periodicity, and pitch-class features operate on digital full-scale PCM (`[-1, 1]`) and are not calibrated to physical SPL, sones, ISO 532 sharpness (`acum`), or psychoacoustic roughness (`asper`).
- Extractor health (`measurement_quality`): each `ConceptValue` carries a signal-support diagnostic in `[0, 1]` (non-silent 1024-sample frame coverage above `-70 dBFS`, spectral frame support, or autocorrelation peak clarity). It describes signal measurability rather than semantic certainty and never scales feature values.

## Signal and Structural Extraction (`explicit-v1.5`)

Decoded audio is resampled to `48,000 Hz`. Recognized channel layouts (`Mono`, `Stereo`, `5.1`, `7.1`) preserve discrete channels for K-weighted loudness before downmixing to mono `f32` for spectral, rhythmic, and harmonic analysis.

### Structural Track Roles (`body`, `intro`, `outro`)

Analyzing `[0s, 30s]` of full tracks over-represents quiet fade-ins and unrepresentative intros. `concepts::summaries` extracts three role windows per track (minimum duration `10 s`):

- `body` (representative core, up to 30 s): evaluates candidate windows up to 30 s at 15 s hops. For tracks at least 45 s long, a margin of $\min(15\text{ s}, (L - 30\text{ s})/2)$ is trimmed from both ends. The window maximizing mean per-second log RMS power ($\frac{1}{T}\sum_t \ln(10^{-9} + \text{MS}_t)$)—favoring sustained musical sections over isolated transients—drives full descriptor extraction, mood prediction, and 10-second calibration previews.
- `intro` and `outro` (first 15 s and final 15 s): boundary windows storing loudness, spectral centroid brightness, tempo, pulse clarity, and mean 12-pitch-class chroma for `outro(i) -> intro(j)` handoff scoring.

### Fixed Window Scalars (21) and Extra Summary Scalars (12)

Stored on the `body` window in `concepts`:

| Descriptors | Method ID | Definition and Boundary |
|---|---|---|
| `loudness_dbfs` | `bs1770-integrated-lufs-v1` | ITU-R BS.1770 48 kHz K-weighted 400 ms blocks (100 ms hop), `-70 LUFS` absolute and `-10 LU` relative gates; LFE excluded (`1.41` surround weight); unknown layouts abstain. |
| `dynamics_db` | `ebu3342-lra-v1` | EBU Tech 3342 95th–10th percentile spread (LU) across 3 s K-weighted blocks passing `-70 LUFS` absolute and `-20 LU` relative-to-mean gates. |
| `rhythmic_activity_onsets_per_second` | `spectral-flux-peak-rate-v1` | Local-peak density ($> 1.5 \times \text{median}$) in L1-normalized 512-sample rectified power-spectrum flux. |
| `tempo_bpm`, `pulse_clarity` | `spectral-flux-tempo-candidate-v1`, `spectral-flux-autocorrelation-v1` | Normalized onset-flux autocorrelation peak across `40–240 BPM` (tempo) and `0.3–1.5 s` lags (pulse clarity); windows under `3 s` abstain. |
| `beat_path_bpm`, `beat_path_interval_consistency` | `spectral-flux-dynamic-programming-beat-rate-v1`, `...-interval-consistency-v1` | Ellis (2007) dynamic-programming beat path conditioned on `tempo_bpm` with log-interval transition penalty $-4(\ln(\Delta t / \Delta t_0))^2$ and exponential interval consistency. |
| `brightness_hz` | `spectral-centroid-hz-v2` | Power-weighted frequency centroid averaged over up to 64 evenly strided 512-sample Hann FFT frames. |
| `roughness` | `spectral-peak-pair-dissonance-v2` | Plomp–Levelt peak-pair dissonance ($e^{-3.5 s \Delta f} - e^{-5.75 s \Delta f}$) over the top 20 quadratically log-interpolated peaks (`> -40 dB`) across up to 32 `4096`-sample Hann FFT frames (`11.72 Hz` bin spacing at 48 kHz, resolving `15–50 Hz` critical-band beating). |
| `mode`, `tonal_clarity` | `krumhansl-template-mode-v2`, `tonal-clarity-v1` | Continuous signed Krumhansl–Kessler major-minus-minor correlation $((r_{\text{maj}} - r_{\text{min}}) \cdot c) \in [-1, 1]$ paired with `tonal_clarity` $c = \max(r_{\text{maj}}, r_{\text{min}}) \cdot \text{support} \cdot \text{concentration} \in [0, 1]$, avoiding missing-data track drops on ambiguous or percussive material. |
| `tonal_movement` | `tonal-centroid-hcdf-peak-rate-v1` | Harte et al. (2006) 6-D tonal-centroid Harmonic Change Detection Function peak density across 1-second chroma frames. |
| Waveform and spectrum stats (9) | `rms-v1`, `zero-crossing-rate-v1`, `crest-factor-v1`, `spectral-{spread-hz,rolloff-hz,flatness,slope,contrast}-v1`, `chroma-concentration-v1` | Direct RMS, zero-crossing rate, peak-to-RMS crest factor, 512-sample power-spectrum spread, 85% rolloff, Wiener flatness, linear slope, half-band contrast, and mean chroma L2 concentration. |
| Extra sequence scalars (12) | `spectral-shape-moments-v1`, `onset-peak-ioi-v1`, `onset-autocorrelation-tempogram-v1`, `mel-envelope-modulation-dft-v1`, `chroma-recurrence-checkerboard-v1` | `frame_power_dbfs_mean`, `spectral_skew_mean`, `spectral_kurtosis_mean`, `onset_peak_rate`, `ioi_{mean_seconds,std_seconds,variability_cv}`, `tempogram_{peak_bpm,strength}`, `modulation_dft_peak_ratio`, `novelty_rate`, `recurrence_median_similarity`. |

### Frame-Level Descriptor Sequences (13)

Stored on the `body` window in `descriptor_sequences` as little-endian `f32le` (`timestamp = window_start + offset_seconds + frame * hop_seconds`):

- FFT-rate (`1024`-sample Hann FFT, `512`-sample hop = `10.67 ms` at 48 kHz): `log_mel` (40 triangular bands), `mfcc` (13 orthonormal DCT-II coefficients), `mfcc_delta` and `mfcc_delta2` ($\pm 2$-frame regression deltas), `bark_band_energy` and `bark_flux` (26 Traunmüller Bark bands at 48 kHz), `spectral_shape` (5-D: centroid, spread, skew, excess kurtosis, frame dBFS), and `onset_envelope` (1-D rectified log-mel flux).
- Chroma-rate (`8192`-sample non-overlapping Hann frames = `170.67 ms` at 48 kHz): `chroma` (12 pitch classes over `55–1050 Hz` from quadratically interpolated spectral peaks compressed against the local $\pm 0.5$-octave envelope, discounting $3\times$ and $5\times$ odd harmonics backed by a stronger fundamental) and `tonal_centroid` (6-D Harte fifths, minor-thirds, and major-thirds circles).
- Pooled and window-level vectors: `recurrence_novelty` (1-D once-per-second checkerboard kernel novelty, `offset_seconds = 4`), `tempogram` (1 frame $\times$ 96 log-spaced BPM bins `30–300 BPM`), and `modulation_dft` (1 frame $\times$ 1280 band-major modulation magnitudes `40 bands × 32 log-spaced bins 0.5–16 Hz`).

## Compact Distilled Population Predictor (`src/model.rs`)

Runtime mood inference maps a track's `body` descriptors and `log_mel` sequence to 10 outputs (8 standardized audible concepts plus continuous `valence` and `arousal` on `[-1, 1]`) and an out-of-distribution `uncertainty` radius using `< 100 KB` of parameters in pure Rust:

- 85-dimensional tabular summary and Mahalanobis uncertainty: combines 28 core scalars, `mfcc_mean_00`, 12 multi-scale log-mel sub-band peak-energy envelope standard deviations (4 sub-bands at frame lags `{6, 47, 188}` covering onset, beat, and phrase scales), 26 codec-stabilized MFCC standard-deviation and delta-RMS features (averaging 32-band low-pass cepstra with full 40-band cepstra), and 18 4-band rhythmic flux cross-correlation, periodicity, CV, and mean features. Missing entries fall back to frozen training medians; standardized values $z_i$ are clipped to `[-5, 5]`, and $u = \sqrt{\frac{1}{85}\sum_{i=1}^{85} z_i^2}$ provides a diagonal Mahalanobis radius.
- Concept and VA MLP trunk: $\mathbf{h} = \operatorname{SiLU}(\operatorname{LayerNorm}(W_1 \mathbf{z} + \mathbf{b}_1)) \in \mathbb{R}^{64}$, $\hat{\mathbf{y}}_{\text{base}} = W_2 \mathbf{h} + \mathbf{b}_2 \in \mathbb{R}^{10}$.
- 2D convolutional log-mel temporal residual: pools the lower 32 mel bands across 4 time frames into a `32 × 672` patch (cycling shorter clips) with two channels: global level $(m + 2)/4$ and band-centered modulation $(m - \bar{m}_{\text{band}})/2$. Three BatchNorm-folded `3×3` Conv2D + SiLU + `2×2` AvgPool stages (`2 -> 8 -> 12 -> 16` channels) emit 16 frequency-averaged temporal curves (`84` steps), whose temporal means and standard deviations (`32` features) join $\mathbf{z}$ in a ridge-regularized linear residual correction on $(\hat{v}, \hat{a})$.
- Offline training uses static DEAM valence and arousal ratings, out-of-fold calibrated targets and 32-dimensional projections from a frozen MusicFM-FMA layer-7 teacher. Augmentations include spectral tilt and half-window crops. Evaluation measures cross-artist Spearman rank correlation and mean rating distance among the five and ten nearest tracks. Paired comparisons with the historical baselines use leave-one-artist-out jackknife 95% intervals.

## Directional Transition Scoring and Lookahead Radio (`src/nextplay.rs`)

For current track $a$ and candidate next track $b$, NextPlay computes a directional transition vector $\phi(a \to b) = (\mathbf{x}_{a \to b}, f_{a \to b})$ with three adaptable axes $\mathbf{x} \in \mathbb{R}^3$ and fixed uncertainty penalty $f$:

$$\begin{aligned}
x_0 &= -\left[\left(\frac{v_b - v_a}{0.22}\right)^2 + \left(\frac{a_b - a_a}{0.25}\right)^2\right] && \text{(mood distance)} \\
x_1 &= -\Big[2\,\Delta_{\text{oct}}(T_a, T_b) + 0.35|p_a - p_b| + 0.3(|B_a - B_b| + |R_a - R_b|) \\
    &\qquad + \frac{|\text{dB}^{\text{out}}_a - \text{dB}^{\text{in}}_b|}{16} + \frac{|\text{Br}^{\text{out}}_a - \text{Br}^{\text{in}}_b|}{2500} + 0.5\|\mathbf{c}^{\text{out}}_a - \mathbf{c}^{\text{in}}_b\|_1\Big] && \text{(rhythm, tone, and outro→intro handoff)} \\
x_2 &= \frac{a_b - a_a}{0.25} && \text{(signed energy trajectory)} \\
f   &= -0.35\,\ln\big(1 + \max(u_b - 1, 0)\big) && \text{(out-of-distribution risk)}
\end{aligned}$$

where $\Delta_{\text{oct}}(T_a, T_b) = |\log_2(T_a/T_b) - \operatorname{round}(\log_2(T_a/T_b))|$ accommodates clean half-time and double-time matches in $x_1$.

### Sequencing Rules (`nextplay::radio`)

- Eligibility and adaptive cooldowns: candidates require $x_0 \ge -2.0$, default-profile utility $\ge -4.5$, $u_b \le 10.0$, and no prior `broke` rating after $a$. Cooldowns exclude up to `clamp(N/2, 1, 30)` recent recordings and `clamp(N/10, 1, 5)` recent artist components; when a small playlist runs out of options, artist cooldowns relax before recording cooldowns while never repeating the current recording immediately.
- Multi-track texture and tempo-alias continuity: to avoid abrupt timbral swings or repeated $4\!:\!1$ tempo-octave jumps, `continuity` subtracts a recency-weighted (`[1.0, 0.7, 0.5, 0.3]`) squared distance over 30 standardized `body` MFCC and dynamics texture features across the last four played tracks plus $0.45 \min(|\log_2(T_a / T_b)|, 2)^2$:
  $$s(H, b) = \mathbf{w}_u^\top \mathbf{x}_{a \to b} + f_{a \to b} - \operatorname{continuity}(H, b).$$
- One-step exit lookahead: across the top 12 immediate candidates, NextPlay picks the track maximizing $s(H, b) + 0.45 \max_{k \in \mathcal{E}(H \oplus b)} s(H \oplus b, k)$ so transitional tracks do not strand the session on the following step.

## Online Bayesian Personalization and Active Calibration (`src/personal.rs`)

Cold-start calibration asks ~5 comparisons ($\le 5$ bits), so NextPlay adapts a 4-parameter diagonal Gaussian posterior $\theta_u \sim \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))$ starting from $\boldsymbol{\mu}_0 = [1.2, 1.0, 0.0, -1.5]$ and $\boldsymbol{\sigma}_0^2 = [0.64, 0.64, 0.49, 0.64]$:

- $\mu_0 \ge 0.1$: weight on mood closeness ($x_0$).
- $\mu_1 \ge 0.1$: weight on rhythmic, timbral, and `outro -> intro` handoff smoothness ($x_1$).
- $\mu_2 \in \mathbb{R}$: signed energy trajectory ($x_2$: negative winds down, near zero holds steady, positive lifts energy).
- $\mu_3 \in \mathbb{R}$: acceptability threshold (updated by `fit`/`broke` radio ratings and `both`/`neither` calibration answers, separate from relative `A`-versus-`B` choices).

### Observation Updates and BALD Query Selection

- Diagonal Laplace update (`Profile::observe`): each logistic observation $P(y = 1 \mid \theta) = \sigma(z)$ locates the projected posterior mode in 6 Newton steps and updates $\boldsymbol{\mu}$ and $\boldsymbol{\sigma}^2$ analytically. `both` and `neither` average `(A, B)` and `(B, A)` threshold updates for order invariance, adding a $0.2$-weight tie observation on `both`.
- Active query selection (`nextplay::query`, Bıyık et al. 2019): over anchor tracks $X$ ($u_X \le 5$) and eligible candidate pairs $(A, B)$ from three distinct artist and recording components, NextPlay maximizes noisy-response Bayesian Mutual Information:
  $$I(\theta_u; y \mid X, A, B) = H\!\left(\mathbb{E}_{\theta}[\sigma(\Delta_{AB}^\top \theta)]\right) - \mathbb{E}_{\theta}\!\left[H(\sigma(\Delta_{AB}^\top \theta))\right],$$
  evaluated via 5-point Gauss–Hermite quadrature. This selects clear trade-offs where plausible preference profiles disagree while avoiding ambiguous three-way mood triangles and near-tied noise.

## References

- ITU-R BS.1770, Algorithms to measure audio programme loudness and true-peak audio level.
- EBU Tech 3342, Loudness Range: A measure to supplement loudness normalisation.
- Plomp, R., & Levelt, W. J. M. (1965). Tonal consonance and critical bandwidth. JASA, 38(4), 548–560.
- Krumhansl, C. L., & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization in a spatial representation of musical keys. Psychological Review, 89(4), 334–368.
- Harte, C., Sandler, M., & Gasser, M. (2006). Detecting harmonic change in musical audio. ACM AMCMM.
- Ellis, D. P. W. (2007). Beat tracking by dynamic programming. Journal of New Music Research, 36(1), 51–60.
- Won, M., Hung, Y.-N., & Le, D. (2024). A foundation model for music informatics (MusicFM). ICASSP.
- Bıyık, E., Palan, M., Landolfi, N. C., Losey, D. P., & Sadigh, D. (2019). Asking easy questions: A user-friendly approach to active reward learning. CoRL.
