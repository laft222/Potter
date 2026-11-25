"""Fit cross-feature and sequential dependencies in observed line geometry."""

import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from ..phase25.common import category

FIELDS = ("log_size", "ink_lean", "baseline", "optical_gap")
MODELS = ("iid", "ar", "gp", "pink", "gru")
CLAMPS = np.array([0.45, 0.20, 0.33, 0.50])


def residual(row, profiles, *, clipped=True):
    values = np.asarray(row["values"]).copy()
    values[:, 0] -= [
        profiles["size"].get(category(ch), profiles["size"]["kanji"])
        for ch in row["text"]
    ]
    values[:, 1] -= [profiles["lean"].get(category(ch), 0.0) for ch in row["text"]]
    values[:, 3] -= profiles["gap"]
    return np.clip(values, -CLAMPS, CLAMPS) if clipped else values


def fit(rows):
    values = np.concatenate([np.asarray(r["values"]) for r in rows])
    chars = [category(c) for r in rows for c in r["text"]]
    profiles = {"gap": float(np.median(values[:, 3]))}
    for idx, name in enumerate(("size", "lean")):
        profiles[name] = {
            kind: float(
                np.median(
                    [x[idx] for x, c in zip(values, chars, strict=True) if c == kind]
                )
            )
            for kind in sorted(set(chars))
        }
    profiles["size"].setdefault("kanji", 0.0)
    profiles["slope_sd"] = float(np.std([r["slope"] for r in rows]))
    profiles["indent_sd"] = float(np.std([r["indent"] for r in rows]))
    pitch = [r["pitch"] for r in rows if r["pitch"] is not None]
    profiles["pitch"] = float(np.median(pitch)) if pitch else 1.52
    profiles["pitch_sd"] = float(np.std(pitch)) if pitch else 0.15
    seq = [residual(r, profiles) for r in rows]
    flat = np.concatenate(seq)
    scale = np.maximum(flat.std(0), 0.025)
    seq = [q / scale for q in seq]
    x = np.concatenate([q[:-1] for q in seq])
    y = np.concatenate([q[1:] for q in seq])
    autoregression = np.linalg.solve(x.T @ x + np.eye(4) * 40, x.T @ y)
    # Keep a stationary process even for small or strongly correlated corpora.
    ratio = max(1, float(np.max(np.abs(np.linalg.eigvals(autoregression)))) / 0.84)
    autoregression /= ratio
    error = y - x @ autoregression
    profiles["cov"] = np.cov(np.concatenate(seq).T).tolist()
    profiles["error_cov"] = np.cov(error.T).tolist()
    profiles["ar"] = autoregression.tolist()
    profiles["scale"] = scale.tolist()
    profiles["gru"], profiles["gru_cov"] = fit_gru(seq)
    return profiles


def fit_gru(seq):
    import torch
    from torch import nn

    torch.manual_seed(37121)
    torch.set_num_threads(1)
    body = nn.GRU(4, 14, batch_first=True)
    output = nn.Linear(14, 4)
    samples = [torch.tensor(q, dtype=torch.float32) for q in seq]
    seqs = nn.utils.rnn.pad_sequence(samples, batch_first=True)
    mask = (
        torch.arange(seqs.size(1) - 1)[None, :]
        < torch.tensor([len(q) - 1 for q in seq])[:, None]
    )
    opt = torch.optim.AdamW([*body.parameters(), *output.parameters()], lr=0.015)
    for _ in range(86):
        opt.zero_grad()
        pred = output(body(seqs[:, :-1])[0])
        loss = nn.functional.smooth_l1_loss(pred[mask], seqs[:, 1:][mask])
        loss.backward()
        opt.step()
    errors = (seqs[:, 1:] - output(body(seqs[:, :-1])[0]))[mask].detach().numpy()
    model = {k: v.detach().numpy().tolist() for k, v in body.state_dict().items()}
    model |= {
        f"out_{k}": v.detach().numpy().tolist() for k, v in output.state_dict().items()
    }
    return model, np.cov(errors.T).tolist()


def factor(cov):
    return np.linalg.cholesky(np.asarray(cov) + np.eye(4) * 0.03)


def generate(n, mode, profile, rng):
    if mode not in MODELS:
        raise ValueError("Unknown rhythm model")
    covariance = np.asarray(profile["cov"])
    eps = rng.normal(size=(n, 4))
    if mode == "gp":
        x = np.arange(n, dtype=float)[:, None]
        k = 0.82 * np.exp(-cdist(x, x, "sqeuclidean") / (2 * 2.1**2)) + 0.18 * np.eye(n)
        values = np.linalg.cholesky(k) @ eps @ factor(covariance).T
    elif mode == "pink":
        frequencies = np.fft.rfftfreq(n)
        weights = np.maximum(frequencies, 1 / max(n, 2)) ** (-0.5)
        weights[0] *= 0.45
        spectrum = np.fft.rfft(eps, axis=0) * weights[:, None]
        data = np.fft.irfft(spectrum, n=n, axis=0)
        divisor = np.sqrt(
            (
                weights[0] ** 2
                + 2 * np.sum(weights[1:] ** 2)
                - (weights[-1] ** 2 if n % 2 == 0 else 0)
            )
            / n
        )
        values = data / max(0.01, divisor) @ factor(covariance).T
    elif mode == "ar":
        a = np.asarray(profile["ar"])
        innovation = np.asarray(profile["error_cov"]) + np.eye(4) * 0.03
        values = eps @ np.linalg.cholesky(innovation).T
        values[0] = eps[0] @ factor(solve_discrete_lyapunov(a.T, innovation)).T
        for i in range(1, n):
            values[i] += values[i - 1] @ a
    elif mode == "gru":
        from scipy.special import expit

        params = {k: np.asarray(v) for k, v in profile["gru"].items()}
        w, u = params["weight_ih_l0"], params["weight_hh_l0"]
        b, c = params["bias_ih_l0"], params["bias_hh_l0"]
        values = eps @ factor(profile["gru_cov"]).T
        values[0] = eps[0] @ factor(covariance).T
        h = np.zeros(u.shape[1])
        for i in range(1, n):
            ir, iz, ih = np.split(w @ values[i - 1] + b, 3)
            hr, hz, hh = np.split(u @ h + c, 3)
            z = expit(iz + hz)
            h = z * h + (1 - z) * np.tanh(ih + expit(ir + hr) * hh)
            values[i] += np.clip(
                params["out_weight"] @ h + params["out_bias"], -2.5, 2.5
            )
    else:
        values = eps @ factor(covariance).T
    return np.clip(values * np.asarray(profile["scale"]), -CLAMPS, CLAMPS)


def relation(sequences, lag):
    parts = [q for q in sequences if len(q) > lag + 1]
    x = np.concatenate([q[: len(q) - lag] if lag else q for q in parts])
    y = np.concatenate([q[lag:] for q in parts])
    x -= x.mean(0)
    y -= y.mean(0)
    return (x.T @ y) / np.maximum(
        np.linalg.norm(x, axis=0)[:, None] * np.linalg.norm(y, axis=0), 1.0e-9
    )


def compare(actual, generated, scale):
    a, b = np.concatenate(actual), np.concatenate(generated)
    dimensions = list(range(4))
    wasser = float(
        np.mean(
            [
                wasserstein_distance(a[:, i], b[:, i]) / max(0.02, scale[i])
                for i in dimensions
            ]
        )
    )
    cc = float(
        np.mean(
            np.abs(
                (relation(actual, 0) - relation(generated, 0))[np.triu_indices(4, 1)]
            )
        )
    )
    autocorr = float(
        np.mean(
            [
                np.mean(np.abs(np.diag(relation(actual, k) - relation(generated, k))))
                for k in (1, 2, 3)
            ]
        )
    )
    return {
        "distribution": wasser,
        "cross_correlation": cc,
        "autocorrelation": autocorr,
        "objective": wasser + cc + autocorr,
        "extreme_rate": float(np.mean(np.abs(b / np.asarray(scale)) > 2.8)),
    }
