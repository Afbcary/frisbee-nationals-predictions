"""Rating systems. Each takes a games frame (team, opp, score, opp_score, date) that has
already been cut off at the forecast date, and returns {team: rating}."""

import numpy as np
import pandas as pd


def usau_differential(w, l):
    """Rating points for a w-l win: 125 for one goal, capped at 600."""
    w, l = np.asarray(w, float), np.asarray(l, float)
    r = l / np.maximum(w - 1, 1)
    x = np.minimum(1, (1 - r) / 0.5)
    out = 125 + 475 * np.sin(x * 0.4 * np.pi) / np.sin(0.4 * np.pi)
    return np.where(w == l, 0.0, np.clip(out, 0, 600))


def usau_score_weight(w, l):
    w, l = np.asarray(w, float), np.asarray(l, float)
    return np.minimum(1, np.sqrt((w + np.maximum(l, np.floor((w - 1) / 2))) / 19))


def _index(games):
    teams = pd.unique(pd.concat([games.team, games.opp]))
    pos = {t: i for i, t in enumerate(teams)}
    return teams, games.team.map(pos).to_numpy(), games.opp.map(pos).to_numpy()


def usau_date_weight(dates, start, end):
    """0.5 in the first week to 1.0 in the week of `end`, exponential in between; it keeps
    growing at the same rate afterwards, as Ultiworld does when it includes the postseason."""
    week = (pd.to_datetime(dates) - pd.Timestamp(start)).dt.days // 7
    last = max((pd.Timestamp(end) - pd.Timestamp(start)).days // 7, 1)
    return 0.5 * 2 ** (week / last)


def usau(games, date_weight=None, iters=3000, tol=1e-6, min_counted=5):
    """USAU Top 20 algorithm, including the blowout rule."""
    if not len(games):
        return {}
    teams, a, b = _index(games)
    n = len(teams)
    s, o = games.score.to_numpy(float), games.opp_score.to_numpy(float)
    hi, lo = np.maximum(s, o), np.minimum(s, o)
    diff = np.sign(s - o) * usau_differential(hi, lo)
    wt = usau_score_weight(hi, lo)
    if date_weight is not None:
        wt = wt * np.asarray(date_weight, float)
    win, lose = np.where(s >= o, a, b), np.where(s >= o, b, a)
    blowout = hi > 2 * lo + 1
    r = np.full(n, 1000.0)
    counted = np.ones(len(games), bool)

    for it in range(iters):
        w = wt * counted
        tot = np.bincount(a, w * (r[b] + diff), n) + np.bincount(b, w * (r[a] - diff), n)
        den = np.bincount(a, w, n) + np.bincount(b, w, n)
        new = np.where(den > 0, tot / np.where(den > 0, den, 1), r)
        new = 0.5 * (new + r)  # damping: bipartite schedules otherwise oscillate
        # A connected graph fixes ratings only up to a constant that iteration preserves.
        delta = np.abs(new - r).max()
        r = new
        if it % 20 == 19 and it < iters // 2:
            counted = _counted(r, win, lose, blowout, n, min_counted)
        elif delta < tol and it > 40:
            break
    return dict(zip(teams, r))


def _counted(r, win, lose, blowout, n, min_counted):
    gap = r[win] - r[lose]
    cand = np.flatnonzero(blowout & (gap > 600))
    counted = np.ones(len(win), bool)
    left = np.bincount(win, minlength=n) + np.bincount(lose, minlength=n)
    for g in cand[np.argsort(-gap[cand])]:  # most harmful first
        if left[win[g]] > min_counted:
            counted[g] = False
            left[win[g]] -= 1
    return counted


def margin(games, asof=None, half_life=None, ridge=2.0, prior=None, cap=1.0):
    """Ridge least squares on a compressed score margin.

    Each game says rating[a] - rating[b] = m, where m = (goal difference / winner's score),
    capped. The ridge pulls teams towards `prior` ({team: rating}, default 0), which is what
    makes it usable in preseason and with few games.
    """
    prior = prior or {}
    if not len(games):
        return dict(prior)
    teams, a, b = _index(games)
    teams = list(teams) + [t for t in prior if t not in set(teams)]
    n = len(teams)
    s, o = games.score.to_numpy(float), games.opp_score.to_numpy(float)
    m = np.clip((s - o) / np.maximum(np.maximum(s, o), 1), -cap, cap)
    w = np.ones(len(games))
    if half_life:
        age = (pd.Timestamp(asof) - pd.to_datetime(games.date)).dt.days.to_numpy(float)
        w = 0.5 ** (np.maximum(age, 0) / half_life)
    A = np.zeros((n, n))
    np.add.at(A, (a, a), w)
    np.add.at(A, (b, b), w)
    np.add.at(A, (a, b), -w)
    np.add.at(A, (b, a), -w)
    rhs = np.bincount(a, w * m, n) - np.bincount(b, w * m, n)
    p = np.array([prior.get(t, 0.0) for t in teams])
    A[np.diag_indices(n)] += ridge
    return dict(zip(teams, np.linalg.solve(A, rhs + ridge * p)))
