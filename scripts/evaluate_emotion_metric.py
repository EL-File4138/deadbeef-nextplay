"""Compare frozen similarity metrics against external population emotion ratings.

Use --population deam or --population pmemo for the v1.5 body comparison.
"""

import argparse
import hashlib
import json
import sqlite3
import unicodedata
from contextlib import closing
from pathlib import Path

import numpy as np


def artist_identity(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def population_metrics(vectors, targets, groups, candidate="rust_population_head"):
    artists, index = np.unique(groups, return_inverse=True)
    allowed = index[:, None] != index[None, :]
    if len(artists) < 3 or not np.isfinite(targets).all():
        raise ValueError("invalid artist cohort or targets")
    i, j = np.where(np.triu(allowed, 1))

    def distances(x):
        if not np.isfinite(x).all():
            raise ValueError("nonfinite feature")
        norms = (x * x).sum(1)
        return np.maximum(norms[:, None] + norms[None, :] - 2 * x @ x.T, 0)

    truth = np.sqrt(((targets[:, None] - targets[None, :]) ** 2).sum(2))
    # Pre-sort once. Recompute average ranks including ties after deleting
    # each artist from both endpoints, including the candidate pool.
    values = {k: distances(x) for k, x in vectors.items()}

    def ordering(d):
        _, codes = np.unique(d[i, j], return_inverse=True)
        return codes

    codes = [ordering(d) for d in [truth, *values.values()]]
    nearest = {}
    for k, d in values.items():
        d[~allowed] = np.inf
        nearest[k] = d.argsort(axis=1, kind="stable")[
            :, : 10 + np.bincount(index).max()
        ]
    complete = True
    estimates = []
    for a in range(-1, len(artists)):
        keep = index != a
        pairs = keep[i] & keep[j]
        ranks = []
        for code in codes:
            selected = code[pairs]
            counts = np.bincount(selected)
            rank = (counts.cumsum() - 0.5 * counts)[selected]
            rank -= rank.mean()
            ranks.append(rank / np.sqrt((rank**2).sum()))
        row = []
        anchors = np.flatnonzero(keep)[:, None]
        for n, order in enumerate(nearest.values(), 1):
            pick = order[keep]
            valid = keep[pick] & allowed[anchors, pick]
            complete &= bool(valid.sum(1).min() >= 10)
            position = valid.cumsum(1)
            errors = truth[anchors, pick]

            def mean_at(k, valid=valid, position=position, errors=errors):
                mask = valid & (position <= k)
                return ((errors * mask).sum(1) / mask.sum(1)).mean()

            row.append(
                [mean_at(1), (ranks[0] * ranks[n]).sum(), mean_at(5), mean_at(10)]
            )
        estimates.append(row)
    est = np.array(estimates)
    arms = {
        k: {
            "nearest_emotion_distance": v[0],
            "cross_artist_pair_spearman": v[1],
            "top5_mean_emotion_distance": v[2],
            "top10_mean_emotion_distance": v[3],
        }
        for k, v in zip(values, est[0])
    }
    comparisons = {}
    for k in values:
        if k == candidate:
            continue
        gain = (
            est[:, list(values).index(candidate)] - est[:, list(values).index(k)]
        ) * [-1, 1, -1, -1]
        se = gain[1:].std(0) * np.sqrt(len(artists) - 1)
        comparisons[k] = dict(
            zip(
                (
                    "nearest_reduction",
                    "spearman_increase",
                    "top5_reduction",
                    "top10_reduction",
                ),
                np.column_stack((gain[0] - 1.96 * se, gain[0] + 1.96 * se)).tolist(),
            )
        )
    required = ("spearman_increase", "top5_reduction", "top10_reduction")
    passed = (
        None
        if not comparisons
        else complete
        and all(
            comparison[key][0] > 0
            for comparison in comparisons.values()
            for key in required
        )
    )
    return {
        "records": len(groups),
        "artists": len(artists),
        "pairs": len(i),
        "arms": arms,
        "artist_jackknife_95_intervals": comparisons,
        "required": required,
        "complete_neighborhoods": complete,
        "passed": passed,
    }


def external_teacher(paths):
    from train_population_head import (
        INPUTS,
        cohort,
        features,
        load_embeddings,
        standardize,
        teacher,
        verify_windows,
    )

    db, rows = cohort("deam")
    train = [r for r in rows if r["split"] == "train"]
    raw = np.array(
        [[f.get(k) for k in INPUTS] for r in train for f in [features(db, r["path"])]],
        float,
    )
    labels = np.array([[r["valence"], r["arousal"]] for r in train], float)
    target = standardize(raw, labels)[1]
    vectors, meta, width = load_embeddings(
        Path("datasets/deam/deam-musicfm-body-v15.sqlite")
    )
    external = Path("datasets/pmemo/pmemo-musicfm-body-v15.sqlite")
    with closing(
        sqlite3.connect(external.resolve().as_uri() + "?mode=ro", uri=True)
    ) as store:
        verify_windows(cohort("pmemo")[0], store)
    other, details, dim = load_embeddings(external)
    if details != meta or width != dim:
        raise ValueError("incompatible teacher embeddings")
    return teacher(
        np.array([vectors[r["path"]] for r in train], float),
        target,
        np.array([r["group"] for r in train]),
        np.array([other[p] for p in paths], float),
    )[1]


def population(name, baseline=None):
    from train_population_head import MODEL, cohort, features

    db, rows = cohort(name)
    records = [r for r in rows if name == "pmemo" or r["split"] == "test"]
    paths = [r["path"] for r in records]
    labels = np.array([[r["valence"], r["arousal"]] for r in records], float)
    model = json.loads(MODEL.read_text())
    pred = {
        p: v
        for p, h, *v in db.execute("SELECT * FROM population_predictions")
        if h == model["weights_sha256"]
    }
    outputs = np.array([pred[p][:10] for p in paths])
    if not np.isfinite(outputs).all():
        raise ValueError("invalid predictions")
    distance = model["distance"]
    radius = np.array([pred[p][10] for p in paths])
    points = outputs * (distance["scales"] + [1.0, 1.0])
    points /= 1 + distance["shrink"] * np.maximum(radius[:, None] - 1, 0)
    vectors = {"rust_population_head": points}
    if baseline is not None:
        artifact = json.loads(baseline.read_text())
        # Transfer historical coordinates by name to the repaired body descriptors.
        # Preserve the Lyrics medians, standardization, family multipliers and weights.
        contract = artifact["feature_contract"]
        family = {k: f for f, keys in contract["families"].items() for k in keys}
        keys = contract["concepts"]
        raw = [features(db, p, True) for p in paths]
        x = np.array([[r.get(k) for k in keys] for r in raw], float)
        if not np.isfinite(x).any(0).all():
            raise ValueError("missing historical coordinates")
        x = np.where(
            np.isfinite(x), x, [contract["imputation"]["values"][k] for k in keys]
        )
        x = (
            (x - contract["mean"])
            / contract["scale"]
            * [contract["family_multiplier"][family[k]] for k in keys]
        )
        vectors.update(
            equal_weights=x, teacher_weights=x * np.sqrt(artifact["weights"])
        )
    report = population_metrics(vectors, labels, [r["group"] for r in records])
    report["model_sha256"] = hashlib.sha256(MODEL.read_bytes()).hexdigest()
    report["rust_va_rmse"] = np.sqrt(((outputs[:, 8:] - labels) ** 2).mean(0)).tolist()
    if name == "deam":
        ref = np.load("datasets/deam/head-reference.npz")
        np.testing.assert_array_equal(paths, ref["paths"])
        np.testing.assert_allclose(outputs, ref["student"], atol=1e-5)
        report["maximum_forward_error"] = float(np.abs(outputs - ref["student"]).max())
        for key in ("teacher", "dsp"):
            report[key + "_va_rmse"] = np.sqrt(
                ((ref[key][:, 8:] - labels) ** 2).mean(0)
            ).tolist()
        reference = ref["teacher"]
    else:
        reference = external_teacher(paths)
    del vectors["rust_population_head"]
    vectors["supervised_teacher"] = reference * (distance["scales"] + [1.0, 1.0])
    report["offline_teacher_diagnostic"] = population_metrics(
        vectors, labels, [r["group"] for r in records], "supervised_teacher"
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    Path(f"datasets/{name}/{name}-population-v15.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", required=True, choices=("deam", "pmemo"))
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Optional historical diagonal metric JSON for paired comparisons",
    )
    args = parser.parse_args()
    population(args.population, args.baseline)
