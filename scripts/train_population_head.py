"""Train the local NextPlay predictor. See docs/TRAINING.md for the --temporal recipe."""

import csv
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
from evaluate_emotion_metric import artist_identity
from extract_musicfm_embeddings import EMBEDDING_FORMAT
from extract_musicfm_embeddings import sha256 as source_hash

CONCEPTS = (
    "loudness_dbfs",
    "dynamics_db",
    "rhythmic_activity_onsets_per_second",
    "pulse_clarity",
    "brightness_hz",
    "roughness",
    "mode",
    "tonal_movement",
)


def load_embeddings(path: Path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        details = dict(connection.execute("SELECT key, value FROM metadata"))
        if details.get("embedding_format") != EMBEDDING_FORMAT:
            raise SystemExit(
                "embedding store does not use the current v2 MusicFM contract"
            )
        required = {
            "extractor_feature_version",
            "layer",
            "sample_rate",
            "pooling",
            "window_policy",
        }
        if required - set(details):
            raise SystemExit("embedding store is missing provenance metadata")
        rows = connection.execute(
            "SELECT track_path, dimensions, dtype, vector FROM embeddings ORDER BY track_path"
        )
        grouped = defaultdict(list)
        dimensions = None
        for track_path, width, dtype, vector in rows:
            if dtype != "f32le" or width < 1 or len(vector) != width * 4:
                raise SystemExit("embedding store contains an invalid vector")
            if dimensions is None:
                dimensions = width
            elif dimensions != width:
                raise SystemExit("embedding store contains mixed dimensions")
            grouped[track_path].append(np.frombuffer(vector, dtype="<f4").copy())
    if not grouped:
        raise SystemExit("embedding store is empty")
    return (
        {path: np.mean(values, axis=0) for path, values in grouped.items()},
        details,
        dimensions,
    )


MODEL = Path("models/nextplay_population_v1.json")
SCALARS = (
    *CONCEPTS,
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
)
INPUTS = list(SCALARS) + [
    f"seq.{name}_{i:02}"
    for name, width in (
        ("mfcc_mean", 13),
        ("mfcc_std", 13),
        ("mfcc_delta_rms", 13),
        ("chroma_var", 12),
        ("tonal_var", 6),
    )
    for i in range(width)
]


def features(db, path, historical=False):
    from pilot_features import sequence_summaries

    raw = dict(
        db.execute("SELECT name,value FROM concepts WHERE track_path=?", (path,))
    )
    decoded = {}
    for name, width, blob in db.execute(
        """SELECT name,dimensions,data FROM descriptor_sequences
            WHERE track_path=? AND name IN ('mfcc','mfcc_delta','chroma','tonal_centroid',
            'tempogram','modulation_dft','recurrence_novelty') AND dtype='f32le' """,
        (path,),
    ):
        frames = np.frombuffer(blob, "<f4").reshape(-1, width).astype(float)
        if not len(frames):
            continue
        if name in ("tempogram", "modulation_dft", "recurrence_novelty"):
            if historical:
                decoded[name] = {"dimensions": width, "frames": frames.tolist()}
            continue
        stats = {
            "mfcc": [("mfcc_mean", frames.mean(0)), ("mfcc_std", frames.std(0))],
            "mfcc_delta": [("mfcc_delta_rms", np.sqrt((frames**2).mean(0)))],
            "chroma": [("chroma_var", frames.std(0))],
            "tonal_centroid": [("tonal_var", frames.std(0))],
        }[name]
        for prefix, values in stats:
            raw.update({f"seq.{prefix}_{i:02}": v for i, v in enumerate(values)})
    raw.update(sequence_summaries(decoded))
    return raw


def cohort(name):
    base = Path("datasets") / name
    with (base / f"{name}-labels.csv").open() as source:
        rows = list(csv.DictReader(source))
    db = sqlite3.connect(
        (base / f"{name}-v15-catalog.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    )
    paths = {
        p
        for (
            p,
        ) in db.execute("""SELECT path FROM tracks JOIN track_summaries ON path=track_path
             WHERE feature_version='explicit-v1.5' AND role='body'""")
    }
    groups = {}
    for r in rows:
        r["group"] = artist_identity(r["group"])
        if (
            not r["group"]
            or r["path"] not in paths
            or r["split"] not in ("train", "test")
        ):
            raise ValueError("incomplete catalog or artist split")
        if name == "deam" and groups.setdefault(r["group"], r["split"]) != r["split"]:
            raise ValueError("artist leakage")
    return db, rows


def verify_windows(catalog, teacher, minimum_duration=0):
    bodies = catalog.execute(
        "SELECT track_path,start_seconds,duration_seconds FROM track_summaries "
        "WHERE role='body' AND duration_seconds>=? ORDER BY track_path",
        (minimum_duration,),
    ).fetchall()
    windows = teacher.execute(
        "SELECT track_path,window_start_seconds,window_duration_seconds "
        "FROM embeddings ORDER BY track_path"
    ).fetchall()
    if not bodies or bodies != windows:
        raise ValueError("teacher must contain exactly one matching body per track")


def ridge(x, y, test, alpha):
    mean, scale = x.mean(0), x.std(0).clip(1e-7)
    z = (x - mean) / scale
    a = z.T @ z + alpha * np.eye(z.shape[1])
    return (test - mean) / scale @ np.linalg.solve(a, z.T @ (y - y.mean(0))) + y.mean(0)


def folds(groups, k):
    names = np.random.default_rng(42).permutation(np.unique(groups))
    for part in np.array_split(names, k):
        yield np.isin(groups, part)


def select(x, y, groups):
    grid = [10.0, 100.0, 1000.0, 10000.0, 100000.0]
    losses = np.zeros(len(grid))
    for v in folds(groups, 4):
        for i, a in enumerate(grid):
            pred = ridge(x[~v], y[~v], x[v], a)
            losses[i] += ((pred[:, -2:] - y[v, -2:]) ** 2).sum()
    return grid[np.argmin(losses)]


def teacher(x, y, groups, test):
    oof = np.empty_like(y)
    alphas = []
    for v in folds(groups, 5):
        a = select(x[~v], y[~v], groups[~v])
        alphas.append(a)
        oof[v] = ridge(x[~v], y[~v], x[v], a)
    # Affine calibration from nested, out-of-artist predictions only.
    center = oof.mean(0)
    slope = ((oof - center) * (y - y.mean(0))).mean(0) / oof.var(0).clip(1e-8)
    a = select(x, y, groups)
    pred = ridge(x, y, test, a)
    return (
        (oof - center) * slope + y.mean(0),
        (pred - center) * slope + y.mean(0),
        {
            "outer": alphas,
            "final": a,
            "slope": slope.tolist(),
            "center": center.tolist(),
        },
    )


def standardize(raw, y):
    median = np.nanmedian(raw, axis=0)
    clean = np.where(np.isfinite(raw), raw, median)
    mean, scale = clean.mean(0), clean.std(0).clip(1e-7)
    x = ((clean - mean) / scale).clip(-5, 5)
    return x, np.column_stack((x[:, :8].clip(-3, 3), y)), median, mean, scale


def concept_weights(target):
    # Ridge fit to squared VA differences. Keep total squared scale fixed.
    i, j = np.triu_indices(len(target), 1)
    diff = (target[i] - target[j]) ** 2
    x = diff[:, :8] - diff[:, :8].mean(0)
    y = diff[:, 8:].sum(1)
    beta = np.linalg.solve(x.T @ x + len(x) * np.eye(8), x.T @ (y - y.mean()))
    beta = np.maximum(beta, 0.0) + 0.001
    return 0.05 * np.sqrt(beta / beta.mean())


def select_metric(validation):
    from pilot_features import spearman

    # Keep VA-only and concept-only as diagnostics. Gate 2 requires both.
    trials = {
        "va_only": (0.0, 1.0, 0.0),
        "concepts_only": (1.0, 0.0, 0.0),
        "original": (0.05, 1.0, 0.0),
        "light": (0.02, 1.0, 0.0),
        "strong": (0.1, 1.0, 0.0),
        "uncertainty": (0.05, 1.0, 1.0),
        "light_uncertainty": (0.02, 1.0, 1.0),
        "learned": (0.05, 1.0, 0.0),
    }
    results = {k: [] for k in trials}
    for pred, radius, labels, artists, weights in validation:
        allowed = artists[:, None] != artists[None, :]
        pairs = np.triu(allowed, 1)
        truth = np.sqrt(((labels[:, None] - labels[None, :]) ** 2).sum(2))
        for name, (concept, va, shrink) in trials.items():
            scales = weights.tolist() if name == "learned" else [concept] * 8
            points = pred * (scales + [va] * 2)
            points /= 1 + shrink * np.maximum(radius[:, None] - 1, 0)
            d = ((points[:, None] - points[None, :]) ** 2).sum(2)
            d[~allowed] = np.inf
            nn = truth[np.arange(len(labels)), d.argmin(1)].mean()
            results[name].append([float(nn), spearman(d[pairs], truth[pairs])])
    means = {k: np.mean(v, axis=0).tolist() for k, v in results.items()}
    # Prefer nearest retrieval, preserving pair ordering within 0.01 rho.
    eligible = [k for k, (c, a, _) in trials.items() if c and a]
    floor = max(means[k][1] for k in eligible) - 0.01
    best = min((k for k in eligible if means[k][1] >= floor), key=lambda k: means[k][0])
    print(means, best)
    return {
        "trials": trials,
        "fold_nn_spearman": results,
        "means": means,
        "selected": best,
    }


def cross_artist_distances(pred, groups):
    points = pred * ([0.05] * 8 + [1.0, 1.0])
    d = ((points[:, None] - points[None, :]) ** 2).sum(2)
    d[groups[:, None] == groups[None, :]] = np.inf
    if not np.isfinite(d).any(1).all():
        raise ValueError("no eligible cross-artist neighbor")
    return d


def cross_artist_nearest(pred, groups):
    return cross_artist_distances(pred, groups).argmin(1)


def pool_sensitivity(pred, groups, labels):
    """Expected nearest VA error conditional on a nonempty random candidate pool."""
    d = cross_artist_distances(pred, groups)
    order = d.argsort(axis=1, kind="stable")
    errors = np.sqrt(((labels[:, None] - labels[order]) ** 2).sum(2))
    eligible = np.isfinite(np.take_along_axis(d, order, axis=1))
    result = []
    for keep in (1.0, 0.5, 0.25, 0.125):
        # A candidate at rank r wins iff retained and every closer one is absent.
        mass = eligible * (keep * (1.0 - keep) ** np.arange(len(groups)))
        result.append(float(((mass * errors).sum(1) / mass.sum(1)).mean()))
    return result


def band_rhythm(mel):
    flux = np.maximum(np.diff(mel, axis=0), 0)
    bands = np.column_stack(
        [flux[:, a:b].mean(1) for a, b in [(0, 3), (3, 9), (9, 18), (18, 32)]]
    )
    centered = bands - bands.mean(0)
    unit = centered / np.sqrt((centered**2).sum(0)).clip(1e-8)
    cross = (unit.T @ unit)[np.triu_indices(4, 1)]
    ac = np.array([(unit[t:] * unit[:-t]).sum(0) for t in range(20, 95)])
    return np.r_[
        cross, ac.max(0), bands.std(0) / bands.mean(0).clip(1e-8), bands.mean(0)
    ]


def teacher_projection(z, target=None):
    centered = (z - z.mean(0)) / z.std(0).clip(1e-7)
    _, axes = np.linalg.eigh(centered.T @ centered)
    scores = centered @ axes[:, -32:]
    scores /= scores.std(0).clip(1e-7)
    if target is not None:
        va = target[:, 8:]
        strength = np.linalg.norm(scores.T @ (va - va.mean(0)), axis=1)
        scores *= np.sqrt(strength / max(strength.mean(), 1e-12))
    return scores


def energy_changes(mel, power=0):
    # Compare energy envelopes at onset, beat and phrase scales.
    env = np.column_stack(
        [mel[:, a:b].mean(1) for a, b in [(0, 3), (3, 9), (9, 18), (18, 32)]]
    )
    if power:
        linear = np.exp(power * mel)
        env = (
            np.log(
                np.column_stack(
                    [
                        linear[:, a:b].mean(1)
                        for a, b in [(0, 3), (3, 9), (9, 18), (18, 32)]
                    ]
                )
            )
            / power
        )
    return np.concatenate([(env[t:] - env[:-t]).std(0) for t in (6, 47, 188)])


def narrow_stats(mel):
    # Match the catalog's orthonormal DCT and two-frame regression delta.
    basis = np.cos((np.arange(32)[:, None] + 0.5) * np.arange(13) * np.pi / 32) / 4
    basis[:, 0] /= np.sqrt(2)
    c = mel[:, :32] @ basis
    u = np.pad(c, ((2, 2), (0, 0)), mode="edge")
    delta = ((u[3:-1] - u[1:-3]) + 2 * (u[4:] - u[:-4])) / 10
    return np.array(
        [
            np.r_[a.std(0), np.sqrt((b**2).mean(0))]
            for a, b in zip(
                [c, *np.array_split(c, 2)], [delta, *np.array_split(delta, 2)]
            )
        ]
    )


def select_student(raw, y, groups, z, halves, energy, mel=None):
    import torch

    trials = ["peak_blended_mfcc"]
    if mel is not None:
        trials.append("temporal")
    results = {name: [] for name in trials}
    validation = {name: [] for name in trials}
    sensitivity = {name: [] for name in trials}
    loudness = {name: [] for name in trials}
    for v in folds(groups, 5):
        target = standardize(raw[~v], y[~v])[1]
        soft, _, _ = teacher(z[~v], target, groups[~v], z[:0])
        weights = concept_weights(target)
        projected = teacher_projection(z[~v], target)
        for name in trials:
            data, partial = raw.copy(), halves.copy()
            data[:, 29:41] = energy[:, 0]
            partial[:, :, 1:13] = energy[:, 1:]
            x, _, median, mean, scale = standardize(data[~v], y[~v])
            crops = ((partial[~v] - mean[28:]) / scale[28:]).clip(-5, 5)
            standardized = (
                np.where(np.isfinite(data[v]), data[v], median) - mean
            ) / scale
            radius = np.sqrt((standardized**2).mean(1))
            valid = standardized.clip(-5, 5)
            net = fit_student(x, target, soft, projected, crops, 0.5)
            pred = net(torch.tensor(valid, dtype=torch.float32)).detach().numpy()
            if name == "temporal":
                from temporal_head import correction

                delta, _ = correction(
                    torch.cat([mel[~v], mel[v]]),
                    len(x),
                    x,
                    valid,
                    target,
                    soft,
                    projected,
                )
                pred[:, 8:] += delta
            threshold = np.quantile(data[~v, 0], 0.7)
            loud = data[v, 0] >= threshold
            diagnostics = {}
            for label, subset in [("upper", loud), ("lower", ~loud)]:
                truth = y[v][subset]
                values = pred[subset]
                picks = cross_artist_nearest(values, groups[v][subset])
                diagnostics[label] = {
                    "count": len(truth),
                    "nearest": float(
                        np.linalg.norm(truth - truth[picks], axis=1).mean()
                    ),
                    "bias": (values[:, 8:] - truth).mean(0).tolist(),
                    "rmse": np.sqrt(((values[:, 8:] - truth) ** 2).mean(0)).tolist(),
                }
            loudness[name].append(diagnostics)
            validation[name].append((pred, radius, y[v], groups[v], weights))
            sensitivity[name].append(pool_sensitivity(pred, groups[v], y[v]))
            pick = cross_artist_nearest(pred, groups[v])
            nearest = np.sqrt(((y[v] - y[v][pick]) ** 2).sum(1)).mean()
            rmse = np.sqrt(((pred[:, 8:] - y[v]) ** 2).mean())
            results[name].append([float(nearest), float(rmse)])
    # Equal weight in VA units, macro-averaged over held-out folds.
    scores = {
        name: float(np.mean(values, axis=0).sum()) for name, values in results.items()
    }
    winner = min(trials, key=scores.get)
    report = {
        "trials": trials,
        "fold_nn_rmse": results,
        "scores": scores,
        "loudness_strata": loudness,
        "selected": winner,
    }
    report["metric"] = select_metric(validation[winner])
    report["pool_sensitivity"] = {
        "retention": [1.0, 0.5, 0.25, 0.125],
        "fold_errors": sensitivity,
    }
    Path("datasets/deam/student-selection-v15.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(scores, winner)
    return winner, report["metric"]


def half_features(db, path):
    seq = {
        key: np.frombuffer(blob, "<f4").reshape(-1, width).astype(float)
        for key, width, blob in db.execute(
            "SELECT name,dimensions,data FROM descriptor_sequences WHERE track_path=? AND name IN ('mfcc','mfcc_delta','log_mel')",
            (path,),
        )
    }
    return (
        [
            np.r_[m.mean(0), m.std(0), np.sqrt((d**2).mean(0)), band_rhythm(l)]
            for m, d, l in zip(
                *(np.array_split(seq[k], 2) for k in ("mfcc", "mfcc_delta", "log_mel"))
            )
        ],
        [
            energy_changes(l, 2)
            for l in [seq["log_mel"], *np.array_split(seq["log_mel"], 2)]
        ],
        narrow_stats(seq["log_mel"]),
    )


def main():
    import argparse

    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temporal", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(41)
    torch.set_num_threads(2)
    db, rows = cohort("deam")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    emb = Path("datasets/deam/deam-musicfm-body-v15.sqlite")
    with sqlite3.connect(emb.resolve().as_uri() + "?mode=ro", uri=True) as store:
        verify_windows(db, store)
    vectors, meta, width = load_embeddings(emb)
    if (
        width != 1024
        or meta["layer"] != "7"
        or meta["extractor_feature_version"] != "explicit-v1.5"
    ):
        raise ValueError("unexpected teacher")

    def matrix(records):
        return np.array(
            [
                [raw.get(key) for key in INPUTS]
                for r in records
                for raw in [features(db, r["path"])]
            ],
            float,
        )

    raw = matrix(train)
    y = np.array([[r["valence"], r["arousal"]] for r in train], float)
    groups = np.array([r["group"] for r in train])
    z = np.array([vectors[r["path"]] for r in train + test], float)

    def rhythm(records):
        return np.array(
            [
                band_rhythm(
                    np.frombuffer(
                        db.execute(
                            "SELECT data FROM descriptor_sequences WHERE track_path=? AND name='log_mel'",
                            (r["path"],),
                        ).fetchone()[0],
                        "<f4",
                    )
                    .reshape(-1, 40)
                    .astype(float)
                )
                for r in records
            ]
        )

    raw = np.column_stack((raw[:, :67], rhythm(train)))
    halves, energy, narrow = map(
        np.array, zip(*(half_features(db, r["path"]) for r in train))
    )
    raw[:, 41:67] = (raw[:, 41:67] + narrow[:, 0]) / 2
    halves[:, :, 13:39] = (halves[:, :, 13:39] + narrow[:, 1:]) / 2
    mel = None
    if args.temporal:
        from temporal_head import input_mel

        mel = input_mel(db, train + test)
    winner, metric = select_student(
        raw,
        y,
        groups,
        z[: len(train)],
        halves,
        energy,
        None if mel is None else mel[: len(train)],
    )
    fraction = 0.5
    t = np.column_stack((matrix(test)[:, :67], rhythm(test)))
    raw[:, 29:41] = energy[:, 0]
    halves[:, :, 1:13] = energy[:, 1:]
    for row, r in zip(t, test):
        _, changes, narrow = half_features(db, r["path"])
        row[29:41] = changes[0]
        row[41:67] = (row[41:67] + narrow[0]) / 2
    x, target, median, mean, scale = standardize(raw, y)
    soft, reference, cv = teacher(z[: len(train)], target, groups, z[len(train) :])
    x_test = ((np.where(np.isfinite(t), t, median) - mean) / scale).clip(-5, 5)
    _, linear, linear_cv = teacher(x, target, groups, x_test)
    crops = ((halves - mean[28:]) / scale[28:]).clip(-5, 5)
    net = fit_student(
        x,
        target,
        soft,
        teacher_projection(z[: len(train)], target),
        crops,
        fraction,
    )
    name = metric["selected"]
    concept_scale, _, shrink = metric["trials"][name]
    scales = (
        concept_weights(target).tolist() if name == "learned" else [concept_scale] * 8
    )
    residual = None
    if winner == "temporal":
        from temporal_head import correction

        residual = correction(
            mel,
            len(x),
            x,
            x_test,
            target,
            soft,
            teacher_projection(z[: len(train)], target),
        )
    export(
        net,
        {"name": name, "scales": scales, "shrink": shrink},
        median,
        mean,
        scale,
        emb,
        winner,
        cv,
        linear_cv,
        raw,
        target,
        train,
        x_test,
        reference,
        linear,
        test,
        residual,
        mel[len(train) :] if residual is not None else None,
    )


def fit_student(x, target, soft, projected, crops, fraction):
    import torch
    from torch import nn

    strength = 0.25
    crops = torch.tensor(crops, dtype=torch.float32)
    torch.manual_seed(41)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 10)
    )
    params = list(net.parameters())
    if strength:
        aux = nn.Linear(64, projected.shape[1])
        params.extend(aux.parameters())
        projected = torch.tensor(projected, dtype=torch.float32)
        torch.manual_seed(41)
        # Match the baseline noise stream after initializing the main head.
        nn.Sequential(
            nn.Linear(x.shape[1], 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 10)
        )
    optimizer = torch.optim.AdamW(params, lr=0.006, weight_decay=0.08)
    inputs, hard, soft = [
        torch.tensor(a, dtype=torch.float32) for a in (x, target, soft)
    ]
    huber = nn.SmoothL1Loss(beta=0.2)
    # Perturb spectral balance independently of affect.
    tilt = [
        INPUTS.index(k)
        for k in ("brightness_hz", "spectral_rolloff_hz", "spectral_spread_hz")
    ]
    for epoch in range(55):
        optimizer.zero_grad()
        noisy = inputs + 0.15 * torch.randn_like(inputs)
        if fraction:
            noisy[:, 28:] += fraction * (crops[:, epoch % 2] - inputs[:, 28:])
        concepts = 0.75 * hard[:, :8] + 0.25 * soft[:, :8]
        shift = 0.35 * torch.randn_like(inputs[:, :1])
        noisy[:, tilt] += shift
        concepts[:, 4:5] += shift
        hidden = net[:3](noisy)
        out = net[3](hidden)
        va = out[:, 8:]
        truth = hard[:, 8:]
        cov = ((va - va.mean(0)) * (truth - truth.mean(0))).mean(0)
        ccc = (
            2
            * cov
            / (
                va.var(0, unbiased=False)
                + truth.var(0, unbiased=False)
                + (va.mean(0) - truth.mean(0)) ** 2
                + 1e-7
            )
        )
        loss = (
            0.55 * huber(va, truth)
            + 0.45 * huber(va, soft[:, 8:])
            + 0.08 * (1 - ccc.mean())
            + 0.3 * huber(out[:, :8], concepts)
        )
        if strength:
            loss = loss + strength * huber(aux(hidden), projected)
        loss.backward()
        optimizer.step()
    return net.eval()


def export(
    net,
    distance,
    median,
    mean,
    scale,
    emb,
    winner,
    cv,
    linear_cv,
    raw,
    target,
    train,
    x_test,
    reference,
    linear,
    test,
    residual=None,
    test_mel=None,
):
    import torch

    params = np.concatenate(
        [median, mean, scale] + [p.detach().numpy().flatten() for p in net.parameters()]
    )
    if residual is not None:
        params = np.concatenate([params, residual[1]])
        cv["temporal_sha256"] = source_hash(
            Path(__file__).with_name("temporal_head.py")
        )
    numbers = ",".join(
        format(v, ".5g" if winner == "temporal" and i >= 3 * len(mean) else ".8g")
        for i, v in enumerate(params)
    )
    inputs = INPUTS[:67] + [f"seq.band_rhythm_{i:02}" for i in range(18)]
    inputs[29:41] = [f"seq.peak_energy_change_{i:02}" for i in range(12)]
    inputs[41:67] = [key.replace("seq.", "seq.blended32_40_") for key in inputs[41:67]]
    provenance = {
        "usage": "local research only; distribution rights unverified",
        "inputs": inputs,
        "outputs": [*CONCEPTS, "valence", "arousal"],
        "version": "explicit-v1.5",
        "embeddings": source_hash(emb),
        "teacher_window": "body",
        "distance": distance,
        "student": {
            "selected": winner,
            "auxiliary_weight": 0.25,
            "seed": 41,
            "epochs": 55,
            "noise": 0.15,
        },
        "cv": cv,
        "dsp_cv": linear_cv,
        "training_sha256": hashlib.sha256(
            raw.tobytes() + target.tobytes() + json.dumps(train).encode()
        ).hexdigest(),
        "script_sha256": source_hash(Path(__file__)),
        "weights_sha256": hashlib.sha256(numbers.encode()).hexdigest(),
    }
    text = (
        json.dumps(provenance, allow_nan=False)[:-1]
        + ',"parameters":['
        + numbers
        + "]}\n"
    )
    if len(text.encode()) >= 100000 or not np.isfinite(params).all():
        raise ValueError("invalid model size or parameters")
    expected = net(torch.tensor(x_test, dtype=torch.float32)).detach().numpy()
    if residual is not None:
        from temporal_head import exported_forward

        packed = np.fromstring(numbers, sep=",")
        expected[:, 8:] += residual[0]
        offset = 3 * len(mean)
        with torch.no_grad():
            for param in net.parameters():
                end = offset + param.numel()
                param.copy_(torch.tensor(packed[offset:end]).reshape(param.shape))
                offset = end
            rounded = net(torch.tensor(x_test, dtype=torch.float32)).numpy()
        rounded[:, 8:] += exported_forward(test_mel, x_test, packed[offset:])
        np.testing.assert_allclose(rounded, expected, atol=0.001)
        expected = rounded
    MODEL.parent.mkdir(exist_ok=True)
    MODEL.write_text(text)
    np.savez(
        "datasets/deam/head-reference.npz",
        teacher=reference,
        dsp=linear,
        student=expected,
        paths=[r["path"] for r in test],
    )
    print(len(text), cv, linear_cv)


if __name__ == "__main__":
    main()
