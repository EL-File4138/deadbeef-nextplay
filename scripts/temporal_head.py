"""Offline training and export of the log-mel residual for the population head."""

import numpy as np
import torch
from torch import nn


def input_mel(db, rows):
    clips = []
    for r in rows:
        data = db.execute(
            "SELECT data FROM descriptor_sequences WHERE track_path=? AND name='log_mel'",
            (r["path"],),
        ).fetchone()[0]
        m = np.frombuffer(data, "<f4").reshape(-1, 40)[:, :32]
        m = m[: len(m) // 4 * 4].reshape(-1, 4, 32).mean(1)
        clips.append(m[np.arange(672) % len(m)].T)
    m = torch.tensor(
        np.array(clips), device="cuda" if torch.cuda.is_available() else "cpu"
    ).clamp(-12, 10)
    return torch.stack([(m + 2) / 4, (m - m.mean(2, keepdim=True)) / 2], 1)


def summarize(filters, mel):
    h = filters(mel).mean(2)
    return torch.cat([h.mean(2), h.std(2, unbiased=False)], 1)


def fit(m, hard, soft, proj):
    torch.manual_seed(41)
    layers = []
    for i, j in [(2, 8), (8, 12), (12, 16)]:
        layers.extend(
            [
                nn.Conv2d(i, j, 3, padding=1, bias=False),
                nn.BatchNorm2d(j),
                nn.SiLU(),
                nn.AvgPool2d(2),
            ]
        )
    filters = nn.Sequential(*layers).to(m.device)
    head = nn.Sequential(nn.BatchNorm1d(32), nn.Linear(32, 42)).to(m.device)
    opt = torch.optim.AdamW(
        [*filters.parameters(), *head.parameters()], lr=0.005, weight_decay=0.05
    )
    data = torch.tensor(
        np.column_stack([hard, soft, proj]), dtype=torch.float32, device=m.device
    )
    loss = nn.SmoothL1Loss(beta=0.2)
    for epoch in range(40):
        for ix in torch.randperm(len(m), device=m.device).split(96):
            if len(ix) < 2:
                continue
            start = (epoch * 71) % 448
            clip = m[ix, :, :, start : start + 224].clone()
            clip[:, 0] += torch.randn_like(clip[:, 0, :1, :1]) * 0.16
            out = head(summarize(filters, clip))
            d = data[ix]
            err = (
                0.55 * loss(out[:, 8:10], d[:, 8:10])
                + 0.45 * loss(out[:, 8:10], d[:, 18:20])
                + 0.25 * loss(out[:, :8], d[:, :8])
                + 0.25 * loss(out[:, 10:], d[:, 20:])
            )
            opt.zero_grad()
            err.backward()
            opt.step()
    return filters.eval().cpu().double()


def coefficients(x, y):
    mean, scale = x.mean(0), x.std(0).clip(1e-7)
    z = (x - mean) / scale
    w = (
        np.linalg.solve(z.T @ z + 500 * np.eye(z.shape[1]), z.T @ (y - y.mean(0)))
        / scale[:, None]
    )
    return np.vstack([w, y.mean(0) - mean @ w])


def encode(filters, mel):
    packed = []
    with torch.no_grad():
        for i in range(0, len(filters), 4):
            conv, bn = filters[i], filters[i + 1]
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            w = conv.weight * scale[:, None, None, None]
            b = bn.bias - bn.running_mean * scale
            packed.extend([w.numpy().flatten(), b.numpy()])
        h = torch.cat(
            [summarize(filters, b.cpu().double()) for b in mel.split(32)]
        ).numpy()
    return h, packed


def correction(mel, n, x, valid, target, soft, proj):
    h, packed = encode(fit(mel[:n], target, soft, proj), mel)
    truth = (0.55 * target + 0.45 * soft)[:, 8:]
    beta = coefficients(np.column_stack([x, h[:n]]), truth)
    base = coefficients(x, truth)
    beta[: x.shape[1]] -= base[:-1]
    beta[-1] -= base[-1]
    delta = np.column_stack([valid, h[n:], np.ones(len(valid))]) @ beta
    return delta, np.concatenate([*packed, beta.T.flatten()])


def exported_features(mel, p):
    """Independent reference for the rounded, batch-normalization-folded filters."""
    h = mel.cpu().double()
    for i, j in [(2, 8), (8, 12), (12, 16)]:
        n = i * j * 9
        w, b = p[:n].reshape(j, i, 3, 3), p[n : n + j]
        p = p[n + j :]
        h = torch.cat(
            [
                nn.functional.avg_pool2d(
                    nn.functional.silu(nn.functional.conv2d(chunk, w, b, padding=1)), 2
                )
                for chunk in h.split(32)
            ]
        )
    h = h.mean(2)
    return np.c_[h.mean(2).numpy(), h.std(2, unbiased=False).numpy()], p


def exported_forward(mel, x, params):
    h, p = exported_features(mel, torch.tensor(params, dtype=torch.float64))
    return np.column_stack([x, h, np.ones(len(x))]) @ p.numpy().reshape(2, -1).T
