"""Game model and tournament simulator."""

import numpy as np
from scipy.optimize import minimize


def fit(X, y, l2=10.0):
    """Ridge logistic regression without intercept. X holds factor differences (team - opp),
    so swapping the two teams flips the prediction exactly."""

    def loss(b):
        z = X @ b
        p = 1 / (1 + np.exp(-z))
        return (np.logaddexp(0, z) - y * z).sum() + l2 / 2 * b @ b, X.T @ (p - y) + l2 * b

    return minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x


def log_loss(z, y):
    return np.logaddexp(0, z) - y * z


def simulate(strength, seeds=None, n=20000, spread=0.0, rng=None):
    """Monte-Carlo Nationals. strength: logit scale, one entry per team.

    Four snake-seeded pools (of 4 or 5); pool winners go to quarterfinals, 2nd and 3rd to
    prequarterfinals. The real format has varied by year; this is the common shape.
    `spread` is per-tournament uncertainty about each team's true strength.
    Returns array (teams, 4): P(quarterfinal), P(semifinal), P(final), P(title).
    """
    rng = rng or np.random.default_rng(0)
    s = np.asarray(strength, float)
    k = len(s)
    order = np.argsort(seeds if seeds is not None else -s, kind="stable")
    pools = [[], [], [], []]
    for i, t in enumerate(order):
        r, c = divmod(i, 4)
        pools[c if r % 2 == 0 else 3 - c].append(t)
    S = s + spread * rng.standard_normal((n, k))
    rows = np.arange(n)
    tally = np.zeros((k, 4))

    def play(a, b):
        p = 1 / (1 + np.exp(S[rows, b] - S[rows, a]))
        return np.where(rng.random(n) < p, a, b)

    ranked = []
    for pool in pools:
        pts = rng.random((n, len(pool))) * 0.5  # random tiebreak
        for i in range(len(pool)):
            for j in range(i + 1, len(pool)):
                w = play(np.full(n, pool[i]), np.full(n, pool[j])) == pool[i]
                pts[:, i] += w
                pts[:, j] += ~w
        ranked.append(np.array(pool)[np.argsort(-pts, axis=1)])
    A, B, C, D = ranked
    qf = [
        (A[:, 0], play(D[:, 1], C[:, 2])),
        (B[:, 0], play(C[:, 1], D[:, 2])),
        (C[:, 0], play(B[:, 1], A[:, 2])),
        (D[:, 0], play(A[:, 1], B[:, 2])),
    ]

    def count(teams, col):
        for t in teams:
            tally[:, col] += np.bincount(t, minlength=k)

    count([t for pair in qf for t in pair], 0)
    a, b, c, d = (play(*q) for q in qf)
    count([a, b, c, d], 1)
    f1, f2 = play(a, d), play(b, c)
    count([f1, f2], 2)
    count([play(f1, f2)], 3)
    return tally / n
