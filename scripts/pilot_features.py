"""Rank correlation and optional historical comparison features."""

import math

MINIMUM_OBSERVATIONS = 3
MODULATION_BANDS = 40


def _finite(value):
    return value is not None and math.isfinite(value)


def _observed(values):
    return [v for v in values if _finite(v)]


def _mean(values):
    return sum(values) / len(values)


def _pstd(values):
    m = _mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def spearman(values_a, values_b):
    """Spearman rho over paired values; None if fewer than 3 pairs or either
    side is constant (ties use average ranks)."""
    pairs = [(a, b) for a, b in zip(values_a, values_b) if _finite(a) and _finite(b)]
    if len(pairs) < MINIMUM_OBSERVATIONS:
        return None
    ranks_a = _rankdata([p[0] for p in pairs])
    ranks_b = _rankdata([p[1] for p in pairs])
    mean_a = _mean(ranks_a)
    mean_b = _mean(ranks_b)
    covariance = sum((a - mean_a) * (b - mean_b) for a, b in zip(ranks_a, ranks_b))
    variance_a = sum((a - mean_a) ** 2 for a in ranks_a)
    variance_b = sum((b - mean_b) ** 2 for b in ranks_b)
    if variance_a == 0 or variance_b == 0:
        return None
    return covariance / math.sqrt(variance_a * variance_b)


def _rankdata(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        average = (start + end) / 2 + 1
        for k in range(start, end + 1):
            ranks[order[k]] = average
        start = end + 1
    return ranks


def sequence_summaries(decoded):
    """Compact deterministic summaries from decoded sequences.

    Returns {feature_name: value} for observed summaries only; anything not
    emitted here is treated as missing for the track.
    """
    out = {}
    tempogram = decoded.get("tempogram")
    if tempogram and tempogram["frames"]:
        # Negative autocorrelation is clamped to zero before averaging so the
        # normalized distribution stays a proper nonnegative weighting.
        bins = []
        for i in range(tempogram["dimensions"]):
            vals = [max(v, 0.0) for v in _observed(f[i] for f in tempogram["frames"])]
            bins.append(_mean(vals) if vals else 0.0)
        total = sum(bins)
        if total > 0:
            for i, value in enumerate(bins):
                out[f"seq.tempogram_norm_{i:02d}"] = value / total
    modulation = decoded.get("modulation_dft")
    if (
        modulation
        and modulation["frames"]
        and modulation["dimensions"] % MODULATION_BANDS == 0
    ):
        out.update(_modulation_summary(modulation))
    recurrence = decoded.get("recurrence_novelty")
    if recurrence:
        vals = _observed(f[0] for f in recurrence["frames"])
        if vals:
            out["seq.recurrence_mean"] = _mean(vals)
            out["seq.recurrence_std"] = _pstd(vals)
            if len(vals) >= 3:
                third = len(vals) // 3
                out["seq.recurrence_late_early_shift"] = _mean(vals[-third:]) - _mean(
                    vals[:third]
                )
    return out


def _modulation_summary(row):
    dims = row["dimensions"]
    bins = dims // MODULATION_BANDS
    flat = []
    for pos in range(dims):
        vals = _observed(f[pos] for f in row["frames"])
        flat.append(_mean(vals) if vals else None)
    observed = [(pos, value) for pos, value in enumerate(flat) if value is not None]
    if not observed:
        return {}
    total = sum(value for _, value in observed)
    summary = {"seq.modulation_mean_energy": total / len(observed)}
    if total > 0:
        weighted_bin = sum((pos % bins) * value for pos, value in observed)
        if bins > 1:
            summary["seq.modulation_peak_bin_pos"] = weighted_bin / total / (bins - 1)
        peak = max(value for _, value in observed)
        if summary["seq.modulation_mean_energy"] > 0:
            summary["seq.modulation_peak_ratio"] = (
                peak / summary["seq.modulation_mean_energy"]
            )
    band_means = []
    for band in range(MODULATION_BANDS):
        vals = [
            value for pos, value in observed if band * bins <= pos < (band + 1) * bins
        ]
        band_means.append(_mean(vals) if vals else None)
    low = _observed(band_means[: MODULATION_BANDS // 2])
    high = _observed(band_means[MODULATION_BANDS // 2 :])
    if low and high and _mean(high) > 0:
        summary["seq.modulation_low_high_ratio"] = _mean(low) / _mean(high)
    return summary
