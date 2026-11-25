"""Small deterministic MLP and relational message-passing models for strokes."""

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import block_diag, coo_array


def graph_matrices(blocks):
    return tuple(block_diag([coo_array(block[name]) for block in blocks], format="csr")
                 for name in ("near", "contact"))


def normalize_features(x, stats=None):
    if stats is None:
        stats = {"mean": x.mean(axis=0).tolist(), "spread": np.maximum(x.std(axis=0), .06).tolist()}
    return (x - stats["mean"]) / stats["spread"], stats


def parameters(theta, shapes):
    result = []
    offset = 0
    for shape in shapes:
        size = int(np.prod(shape))
        result.append(theta[offset:offset+size].reshape(shape))
        offset += size
    return result


def forward(x, theta, graphs):
    w1, b1, w2, b2, w3, b3 = theta
    first = np.tanh(x @ w1 + b1)
    second_inputs = np.column_stack([first, *[edges @ first for edges in graphs]])
    second = np.tanh(second_inputs @ w2 + b2)
    return second @ w3 + b3, (first, second_inputs, second)


def loss_and_grad(flat, shapes, x, target, weights, graphs, ridge):
    theta = parameters(flat, shapes)
    w1, _, w2, _, w3, _ = theta
    y, (first, second_input, second) = forward(x, theta, graphs)
    error = y - target
    g3 = error * weights[:, None]
    g2 = (g3 @ w3.T) * (1 - second*second)
    contributions = np.split(g2 @ w2.T, 1+len(graphs), axis=1)
    g1 = (contributions[0] + sum(edges.T @ value for edges, value in zip(graphs, contributions[1:])))
    g1 *= (1 - first*first)
    cost = .5 * (np.sum(g3 * error) + ridge * (np.sum(w1*w1)+np.sum(w2*w2)+np.sum(w3*w3)))
    gradient = (x.T @ g1 + ridge*w1, g1.sum(axis=0),
                second_input.T @ g2 + ridge*w2, g2.sum(axis=0),
                second.T @ g3 + ridge*w3, g3.sum(axis=0))
    return float(cost), np.concatenate([g.ravel() for g in gradient])


def fit_neural(x, targets, weights, blocks, method, seed):
    x, standardizer = normalize_features(x)
    scale = np.maximum(targets.std(axis=0), .7)
    graphs = graph_matrices(blocks) if method == "gnn" else ()
    hidden, embedding = 22, 16
    shapes = [(x.shape[1], hidden), (hidden,), (hidden*(1+len(graphs)), embedding),
              (embedding,), (embedding, targets.shape[1]), (targets.shape[1],)]
    rng = np.random.default_rng(seed)
    values = [
        rng.normal(0, np.sqrt(1/shape[0]), shape) if len(shape) == 2 else np.zeros(shape)
        for shape in shapes
    ]
    initial = np.concatenate([matrix.ravel() for matrix in values])
    objective = (shapes, x, targets/scale, weights/(weights.sum()*targets.shape[1]), graphs, .004)
    result = minimize(loss_and_grad, initial, args=objective, jac=True, method="L-BFGS-B",
                      options={"maxiter": 190, "ftol": 1e-9, "maxcor": 10})
    return {
        "standardizer": standardizer, "scale": scale.tolist(),
        "parameters": [v.tolist() for v in parameters(result.x, shapes)],
        "loss": float(result.fun), "steps": int(result.nit), "converged": bool(result.success),
        "message_passing": method == "gnn", "l2": .004,
    }


def neural_predict(model, features, block):
    x, _ = normalize_features(features, model["standardizer"])
    graphs = tuple(block[name] for name in ("near", "contact")) if model["message_passing"] else ()
    out, _ = forward(x, [np.asarray(v) for v in model["parameters"]], graphs)
    return out * model["scale"]
