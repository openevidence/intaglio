"""Conditional matched-mate footprint scoring (shift-reference law).

Implements the zero-heuristic shift-reference scoring law:
- Per-motif closed-control dispersion and exact compensated-Poisson Fourier tail
  certificates with Gauss-Legendre order-statistic competition and isotonic
  prospective rank-allocation pricing;
- Chromosome-held-out sequence affinity and reverse-total-within axial contrast;
- Conserved-mass KKT covariance-bounded allocation with sequence-neutral Frechet
  lower-bound competition across active sites.
"""
from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq, isotonic_regression
from scipy.special import (
    betainc,
    betaln,
    expit,
    log_expit,
    log_ndtr,
    logit,
    logsumexp,
    ndtr,
    ndtri_exp,
    rel_entr,
    roots_legendre,
)

_FLOAT = np.finfo(float)
_ROOT_STEPS = 2 * (_FLOAT.nmant - _FLOAT.minexp + 1)


# -------------------------------------------------------------------------
# 1. Chromosome-held-out sequence affinity & dose association
# -------------------------------------------------------------------------
def _summarize(rows: np.ndarray, weights: np.ndarray):
    mass = float(weights.sum())
    if not mass:
        return None
    x = rows - rows[0]
    center = weights @ x / mass
    x = x - center
    return mass, rows[0] + center, x.T @ (weights[:, None] * x)


def _combine_moments(left, right):
    if left is None:
        return right
    if right is None:
        return left
    a, u, G = left
    b, v, H = right
    shift = v - u
    return a + b, u + (b / (a + b)) * shift, G + H + (a * b / (a + b)) * np.outer(shift, shift)


def _held_out(chromosomes, features, response, weights, predict):
    parts = []
    for group in chromosomes:
        train = group[weights[group] > 0.0]
        if len(train) == 0:
            parts.append(None)
        else:
            rows = np.column_stack((features[train], response[train]))
            parts.append(_summarize(rows, weights[train]))
    right = [None] * len(parts)
    for j in range(len(parts) - 2, -1, -1):
        right[j] = _combine_moments(parts[j + 1], right[j + 1])
    result = np.zeros(len(response), dtype=np.float64)
    left = None
    for j, group in enumerate(chromosomes):
        training = _combine_moments(left, right[j])
        if training is not None:
            result[group] = predict(*training, features[group], group)
        left = _combine_moments(left, parts[j])
    return result


def _sequence_features(bases: np.ndarray, pwm: np.ndarray) -> np.ndarray:
    matrix = np.asarray(pwm, dtype=np.float32, order="C")
    row = np.arange(len(bases))[:, None]
    col = np.arange(len(matrix))
    reverse = 3 - bases[:, ::-1]
    a = matrix[col, bases].sum(axis=1, dtype=float)
    b = matrix[col, reverse].sum(axis=1, dtype=float)
    weight = ((a > b) + 0.5 * (a == b))[:, None]
    x = np.zeros((*bases.shape, 4), dtype=np.float64)
    x[row, col, bases] = weight
    x[row, col, reverse] += 1.0 - weight
    focal = np.maximum(a, b) - matrix.max(axis=1).sum(dtype=float)
    return np.column_stack((x.reshape(len(bases), -1), focal))


def _predict_affinity(n, mean, gram, features, group, *, alleles: bool) -> np.ndarray:
    del group
    eps = _FLOAT.eps * len(mean)
    p = len(mean) - 1 - int(alleles)
    design = features[:, :p] - mean[:p]
    leverage = np.full(len(features), 1.0 / n, dtype=np.float64)
    residual = gram
    df = n - 1.0
    if alleles:
        t = features[:, p] - mean[p]
        if gram[p, p] > 0.0:
            slope = gram[:, p] / gram[p, p]
            residual = gram - np.outer(slope, gram[p])
            design = design - np.outer(t, slope[:p])
            leverage = leverage + t * t / gram[p, p]
            df -= 1.0
        else:
            leverage[t != 0.0] = np.inf
    energy = residual[-1, -1]
    cov = residual[:p, :p]
    trace = float(np.trace(gram[:p, :p]))
    if df <= 0.0 or energy <= eps * gram[-1, -1] or float(np.trace(cov)) <= eps * trace:
        return np.zeros(len(features), dtype=np.float64)
    values, vectors = np.linalg.eigh((cov + cov.T) * 0.5)
    keep = values > eps * trace
    basis = vectors[:, keep]
    s = values[keep]
    xy = basis.T @ residual[:p, -1]
    ridge = 0.0
    if alleles:
        tr, tr2, power = float(s.sum()), float(s @ s), float(xy @ xy)
        g = df * power - tr * energy
        if df * tr2 - tr * tr <= eps * df * tr2 or g <= 0.0:
            return np.zeros(len(features), dtype=np.float64)
        ridge = max(0.0, (tr2 * energy - tr * power) / g)
    rotated = design @ basis
    inverse = 1.0 / (s + ridge)
    prediction = rotated @ (inverse * xy)
    leverage = leverage + (rotated * rotated) @ inverse
    if not keep.all():
        outside = np.sum((design @ vectors[:, ~keep]) ** 2, axis=1)
        if ridge > 0.0:
            leverage = leverage + outside / ridge
        else:
            leverage[outside > eps * (np.sum(design ** 2, axis=1) + trace / n)] = np.inf
    return prediction / (1.0 + leverage)


def _response_association(mass, mean, gram, features, weight) -> np.ndarray:
    if gram[-1, -1] <= 0.0:
        return np.zeros(len(features), dtype=np.float64)
    x = features - mean[:-1]
    cov = gram[:-1, :-1] / mass
    shift = gram[:-1, -1] / gram[-1, -1]
    values, vectors = np.linalg.eigh((cov + cov.T) * 0.5)
    eps = _FLOAT.eps * len(values)
    keep = values > eps * float(np.trace(cov))
    basis = vectors[:, keep] / np.sqrt(values[keep])
    design = x @ basis
    contrast = basis.T @ shift
    direct = design @ contrast
    precision = float(contrast @ contrast)
    fraction = weight / (mass + weight)
    projected = direct / (1.0 + fraction * np.sum(design ** 2, axis=1))
    length = precision - fraction * direct * projected
    if not keep.all():
        outside = np.sum((x @ vectors[:, ~keep]) ** 2, axis=1)
        new = outside > eps * (np.sum(x ** 2, axis=1) + float(np.trace(cov)))
        projected[new] = 0.0
        length[new] = precision
    return projected - (0.5 - mean[-1]) * length


def _affinity_evidence(chromosomes, bases, pwm, sequence, profile, score, info, translation, opened):
    weights = opened.astype(np.float64)
    profile_energy = _held_out(
        chromosomes, profile, sequence, weights,
        lambda *args: _predict_affinity(*args, alleles=False),
    )
    letter_energy = _held_out(
        chromosomes, _sequence_features(bases, pwm), profile[:, 0], weights,
        lambda *args: _predict_affinity(*args, alleles=True),
    )
    dose = np.divide(score, info, where=info > 0.0, out=np.zeros_like(score))
    association = _held_out(
        chromosomes, np.column_stack((sequence, translation)), dose, info * weights,
        lambda n, mu, gram, x, group: _response_association(n, mu, gram, x, info[group]),
    )
    return sequence + (profile_energy + letter_energy), association


# -------------------------------------------------------------------------
# 2. Closed-control dispersion & prospective rank-allocated pricing
# -------------------------------------------------------------------------
def _dispersion(score, information, pairs, trials, inner, total, fraction) -> float:
    if len(score) == 0:
        return 1.0
    x = inner * 0.5
    y = (total - inner) * 0.5
    enrichment = (
        betaln(x + 0.5, y + 0.5) - betaln(0.5, 0.5)
        - x * np.log(fraction) - y * np.log1p(-fraction)
    )
    w = expit(-enrichment)
    mass = float(w @ information)
    theta = float(w @ score) / mass if mass > 0.0 else 0.0
    t_safe = np.maximum(trials, 1.0)
    v = information / t_safe
    d = pairs / t_safe
    residual = (score - theta * information) ** 2 / t_safe - v
    q = float(v @ v) / len(v)
    vv = float((w * v) @ v) + q
    vd = float((w * v) @ d)
    dd = float((w * d) @ d)
    a = float((w * v) @ residual)
    b = float((w * d) @ residual)
    extra = max(0.0, a / vv) if vv > 0.0 else 0.0
    if dd > 0.0 and b > vd * extra:
        h = v - (vd / dd) * d
        denom = float((w * h) @ h) + q
        extra = max(0.0, float((w * h) @ residual) / denom) if denom > 0.0 else 0.0
    return 1.0 + extra


@lru_cache(maxsize=64)
def _gl_quadrature(m: int, n: int) -> Tuple[np.ndarray, np.ndarray]:
    tail = _FLOAT.eps / m
    low = np.log(tail)
    high = np.log(-np.log(tail))
    x, w = roots_legendre(n)
    lv = 0.5 * (low + high) + 0.5 * (high - low) * x
    rv = np.exp(lv)
    return ndtri_exp(-rv / (m - 1)), w * np.exp(lv - rv) * 0.5 * (high - low)


def _compete_unit(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    m = len(s)
    if m == 1:
        return np.ones(1, dtype=np.float64)
    tol = np.sqrt(_FLOAT.eps)
    n = 1
    last = None
    while True:
        x, w = _gl_quadrature(m, n)
        total = float(w.sum())
        z = np.zeros(m, dtype=np.float64)
        for v, r in zip(x, w):
            z += r * ndtr(s - v)
        z /= total
        if last is not None and abs(total - 1.0) <= tol and float(np.max(np.abs(z - last) / (z + 1.0 / m))) <= tol:
            return np.minimum(z, 1.0)
        last = z
        n *= 2


def _rank_law_uniform(m: int, prob: float) -> np.ndarray:
    r = np.arange(1, m + 1, dtype=np.float64)
    c = 1.0 / (r * (r + 1.0))
    c[-1] = 1.0 / m
    p = betainc(r, m + 1.0 - r, prob)
    if prob == 0.0:
        p[0] = 1.0
    p = p / p.sum()
    b = isotonic_regression(p / c, weights=c).x
    return b / float(c @ b)


def _price_rank(z: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    active = z > 0.0
    out = np.zeros_like(z)
    if not active.any():
        return out
    p = log_ndtr(-z[active])
    t = p + np.log(2.0)
    with np.errstate(divide="ignore", invalid="raise"):
        odds = np.logaddexp(t, w[active] + np.log(-np.expm1(np.minimum(t, 0.0))))
    ix = np.flatnonzero(active)
    p = np.minimum(-np.log(2.0), p - odds)
    o = np.argsort(p, kind="stable")
    q = p[o] + np.log(len(z)) - np.log(b[: len(o)])
    out[ix[o]] = np.minimum(0.0, np.minimum.accumulate(q[::-1])[::-1])
    return out


# -------------------------------------------------------------------------
# 3. Fourth-cumulant binary contrast & reverse-total-within axial contrast
# -------------------------------------------------------------------------
def _center(s: np.ndarray, controls: np.ndarray, reference: float, alpha: float) -> np.ndarray:
    values = np.sort(np.concatenate([s[controls], np.array([reference], dtype=np.float64)]))
    lo, hi = values[[0, -1]] - logit(alpha)

    def residual(offset: float) -> float:
        return float(expit(values - offset).mean()) - alpha

    if residual(lo) <= 0.0:
        return s - lo
    if residual(hi) >= 0.0:
        return s - hi
    return s - brentq(residual, lo, hi, xtol=_FLOAT.eps)


def _binary_contrast(u: np.ndarray, v: np.ndarray, moments: np.ndarray, opened: np.ndarray, phi: float):
    keep = opened & (moments[:, 8] > 0.0)
    if not keep.any():
        return np.zeros_like(u), 0.0
    two, three, four = moments[keep, 3:6].T
    i2, i3, i4 = moments[keep, 6:9].T
    p = i4 / (v[keep] ** 4)
    p /= p.sum()
    mean = float(p @ (u[keep] / v[keep]))
    variance = float(p @ (two / i2)) - mean * mean
    third = float(p @ (three / i3))
    fourth = float(p @ (four / i4))
    cumulant = fourth - 4.0 * mean * third + 6.0 * mean * mean * variance + 3.0 * (mean ** 4) - 3.0 * variance * variance
    variance = max(0.0, variance)
    b = min(variance, float(np.sqrt(max(0.0, -0.5 * cumulant))))
    noise = 2.0 * (phi ** 2) * float((p * p) @ (1.0 / i2))
    denom = float(np.hypot(variance, np.sqrt(noise)))
    share = b / denom if denom > 0.0 else 0.0
    log_odds = 2.0 * np.sqrt(b) * (u - mean * v) / (phi + (variance - b) * v)
    return share * log_odds, share


def _fourth_cumulant_moments(raw14: np.ndarray, p: np.ndarray) -> Tuple[np.ndarray, float, float]:
    y = raw14[:, 0] / raw14[:, 1]
    m = float(p @ y)
    v = float(p @ (raw14[:, 7] / raw14[:, 10])) - m * m
    third = float(p @ (raw14[:, 8] / raw14[:, 11]))
    fourth = float(p @ (raw14[:, 9] / raw14[:, 12]))
    k4 = fourth - 4.0 * m * third + 6.0 * m * m * v + 3.0 * (m ** 4) - 3.0 * v * v
    v_pos = max(v, 0.0)
    return y, v_pos, min(v_pos, float(np.sqrt(max(-0.5 * k4, 0.0))))


def _axial_contrast_one(
    X: np.ndarray, Y: np.ndarray, V: np.ndarray, w: np.ndarray,
    P: np.ndarray, query: np.ndarray, v: float, b: float, phi: float
) -> np.ndarray:
    ans = np.zeros(len(P), dtype=np.float64)
    if not (b > 0.0 and v > 0.0):
        return ans
    base = X[0]
    z = X - base
    w_sum = float(w.sum())
    p = w / w_sum
    center = p @ z
    z = z - center
    q = P - base - center
    gram = z.T @ (p[:, None] * z)
    ev, vec = np.linalg.eigh(gram)
    eps = _FLOAT.eps * len(ev)
    norm = float(ev.sum())
    keep = ev > norm * eps
    if not keep.any():
        return ans
    basis = vec[:, keep] / np.sqrt(ev[keep])
    A = z @ basis
    Q = q @ basis
    y = Y - Y[0]
    y = y - float(p @ y)
    d = (p * y) @ A
    r2 = float(d @ d)
    charge = float(phi * ((p ** 2 / V) @ np.sum(A * A, axis=1)))
    if not (r2 > charge):
        return ans
    denominator = max(v, b, float(p @ (y * y)))
    r = float(np.sqrt(min(1.0, (r2 - charge) / denominator)))
    a = r * float(np.sqrt(b / denominator))
    frac = charge / r2
    tau = a * float(np.sqrt(1.0 - frac))
    var = (1.0 - a) * (1.0 + a) + a * a * frac
    axis = d / np.sqrt(r2)
    g = Q @ axis
    risk = np.sum(Q * Q, axis=1)
    rho = query / (w_sum + query)
    gain = tau * g / (1.0 + rho * risk)
    gain = gain / (var + rho * (tau * g) * gain)
    if not keep.all():
        new = np.sum((q @ vec[:, ~keep]) ** 2, axis=1) > eps * (np.sum(q * q, axis=1) + norm)
        gain[new] = 0.0
    return 2.0 * gain


def _predict_axial_reverse_total_within(
    groups: Sequence[np.ndarray], X: np.ndarray, raw14: np.ndarray,
    closed: np.ndarray, inner: np.ndarray, total: np.ndarray, p_acc0: float
) -> np.ndarray:
    ans = np.zeros(len(raw14), dtype=np.float64)
    idx = raw14[:, 12] > 0.0
    w = np.zeros(len(raw14), dtype=np.float64)
    w[idx] = raw14[idx, 12] / (raw14[idx, 1] ** 4)
    for group in groups:
        K = (~closed) & idx
        K[group] = False
        if not K.any():
            continue
        y, v, b = _fourth_cumulant_moments(raw14[K], w[K] / w[K].sum())
        c_idx = closed & (raw14[:, 1] > 0.0)
        c_idx[group] = False
        phi = _dispersion(
            raw14[c_idx, 0], raw14[c_idx, 1], raw14[c_idx, 10],
            inner[c_idx] - raw14[c_idx, 13], inner[c_idx], total[c_idx], p_acc0,
        )
        ans[group] = _axial_contrast_one(
            X[K], y, raw14[K, 1], w[K], X[group], w[group], v, b, phi
        )
    return ans


# -------------------------------------------------------------------------
# 4. Exact KKT covariance-bounded assignment & Frechet lower-bound competition
# -------------------------------------------------------------------------
def _fill(z: np.ndarray, cap: np.ndarray, weight: np.ndarray, direct: np.ndarray) -> np.ndarray:
    def value(t: float) -> np.ndarray:
        return np.minimum(cap, np.maximum(0.0, z + t))

    def gap(t: float) -> float:
        return float(weight @ (value(t) - direct))

    if gap(0.0) >= 0.0:
        return value(0.0)
    if gap(1.0) <= 0.0:
        return value(1.0)
    t = brentq(gap, 0.0, 1.0, xtol=_FLOAT.smallest_subnormal, maxiter=_ROOT_STEPS)
    return value(t)


def _concentration(energy: np.ndarray, cap: np.ndarray, weight: np.ndarray, direct: np.ndarray) -> np.ndarray:
    order = np.argsort(-energy, kind="stable")
    mass = np.sum(weight * direct, dtype=np.longdouble)
    cumulative = np.cumsum((weight * cap)[order], dtype=np.longdouble)
    pivot = min(int(np.searchsorted(cumulative, mass)), len(order) - 1)
    x = energy - energy[order[pivot]]
    scale = float(np.max(np.abs(x)))
    if scale == 0.0:
        return direct
    x = x / scale
    sign = np.sign(x)
    mean = float(weight @ direct) / float(weight.sum())
    with np.errstate(divide="ignore"):
        gaps = np.log(np.abs(x))

    def path(log_slope: float):
        offset = sign * np.exp(np.minimum(0.0, gaps + log_slope))
        value = _fill(offset, cap, weight, direct)
        cost = float(weight @ ((value - direct) * (value + direct - 2.0 * mean)))
        return value, cost

    upper = float(-gaps[sign != 0.0].min())
    lower = float(np.log(_FLOAT.smallest_subnormal) - 1.0)
    top, cost = path(upper)
    if cost <= 0.0:
        return top
    bottom, cost = path(lower)
    if cost >= 0.0:
        return bottom
    root = brentq(lambda t: path(t)[1], lower, upper, xtol=_FLOAT.eps, maxiter=_ROOT_STEPS)
    return path(root)[0]


def _ordered_assign(energy: np.ndarray, cap: np.ndarray, weight: np.ndarray, direct: np.ndarray, retention: float) -> np.ndarray:
    total = float(weight.sum())
    centered = direct - float(weight @ direct) / total
    ss = float(weight @ (centered * centered))
    if ss == 0.0:
        return direct
    rms = np.sqrt(ss / total)
    h = centered / rms
    u = (energy - energy.min()) / float(np.ptp(energy))
    slack = (1.0 - retention) * ss / rms
    cost = weight * u
    moment = weight * h
    left, right = 0.0, 1.0
    feasible, surplus = direct, slack
    other, deficit = direct, 0.0
    out, best, upper = direct, 0.0, np.inf
    t = 0.0
    while True:
        p = _concentration((1.0 - t) * u + t * h, cap, weight, direct)
        gap = float(moment @ (p - direct)) + slack
        gain = float(cost @ (p - direct))
        if t < 1.0:
            upper = min(upper, gain + (t / (1.0 - t)) * gap)
        if gap >= 0.0:
            if t == 0.0:
                return p
            right, feasible, surplus = t, p, gap
            if gain > best:
                out, best = p, gain
        else:
            left, other, deficit = t, p, -gap
        if surplus + deficit > 0.0:
            fraction = surplus / (surplus + deficit)
            candidate = (1.0 - fraction) * feasible + fraction * other
            gain = float(cost @ (candidate - direct))
            if gain > best:
                out, best = candidate, gain
        t = 0.5 * (left + right)
        if upper - best <= _FLOAT.eps * total or not (left < t < right):
            return np.minimum(out, cap)


def _assign(energy: np.ndarray, cap: np.ndarray, weight: np.ndarray, direct: np.ndarray, retention: float) -> np.ndarray:
    if (
        retention == 1.0
        or float(np.ptp(direct)) == 0.0
        or float(np.ptp(energy)) == 0.0
        or not np.any(direct < cap)
    ):
        return direct
    order = np.lexsort((direct, weight, cap, energy))
    out = np.empty_like(direct)
    out[order] = _ordered_assign(energy[order], cap[order], weight[order], direct[order], retention)
    return out


def _nested_frechet_lower(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    y = x.copy()
    ix = x > 0.0
    with np.errstate(divide="ignore"):
        ln = r[ix] + np.log1p(-x[ix]) - np.log(x[ix])
    y[ix] *= -np.expm1(np.minimum(0.0, ln))
    y *= expit(-r)
    return y


def _amount_reference(
    x: np.ndarray, t: np.ndarray, s: np.ndarray, b: np.ndarray,
    c: np.ndarray, n: np.ndarray
) -> np.ndarray:
    neg = n > 0.0
    if not neg.any():
        return x
    u = np.sort(s)
    rate = t + (float(logsumexp(u)) - np.log(len(u)))
    num = float(logsumexp(np.sort(np.log(n[neg]) + rate[neg])))
    shift = num - np.log(float(np.sum(np.sort(c))))
    r = shift - (t + b)[c > 0.0]
    return _nested_frechet_lower(x, r)


# -------------------------------------------------------------------------
# 5. Complete shift-reference compensated-Poisson per-motif scorer
# -------------------------------------------------------------------------
def score_motif_shift_reference(
    fields: dict,
    idx: np.ndarray,
    groups: List[np.ndarray],
    bases: np.ndarray,
    pwm: np.ndarray,
    raw14: np.ndarray,
    moments: np.ndarray,
    cert: np.ndarray,
    log_z: np.ndarray,
    a_bg: float,
    kl_scale: float,
    p_acc0: float,
    t_bg_prior: float,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Score all sites of one motif under the shift-reference compensated-Poisson law."""
    score = raw14[:, 0]
    info = raw14[:, 1]
    cuts = fields["total_cuts"][idx].astype(np.float64)
    total = cuts + fields["n_outer_cuts"][idx].astype(np.float64)
    covered = fields["n_span"][idx].astype(np.float64)
    short = fields["n_local_short"][idx].astype(np.float64)
    closed = fields["is_closed_ctrl"][idx].astype(bool)

    # 1. Exact compensated-Poisson protection pricing (sign:exact:unit:all:competition)
    keep = info > 0.0
    ref = closed & keep
    phi = _dispersion(
        score[ref], info[ref], moments[ref, 6],
        cuts[ref] - moments[ref, 9], cuts[ref], total[ref], p_acc0,
    )
    log_q = np.zeros((len(score), 2), dtype=np.float64)
    z = np.zeros_like(score)
    m_keep = int(np.count_nonzero(keep))
    if m_keep > 0:
        stat = cert[keep]
        sgn = stat[:, 9]
        z[keep] = sgn * np.sqrt(2.0 * stat[:, 1] / phi)
        y = -ndtri_exp(np.minimum(-np.log(2.0), -stat[:, 11])) * sgn / np.sqrt(phi)
        a = info[keep]
        mark = np.log(_compete_unit(np.sqrt(a)))
        w = mark - (float(logsumexp(np.sort(mark))) - np.log(m_keep))
        prob = float(np.mean(np.sort(np.exp(mark))))
        b_law = _rank_law_uniform(m_keep, prob)
        log_q[keep, 0] = _price_rank(y, w, b_law)
        log_q[keep, 1] = _price_rank(-y, w, b_law)

    # 2. Exact span, access, absolute openness, exposure, and 9-col chromatin profile
    expected, variance = moments[:, 10:12].T
    z_span = np.divide(covered - expected, np.sqrt(variance), where=variance > 0.0, out=np.zeros_like(cuts))
    inner = total * p_acc0
    deviance = rel_entr(cuts, inner) + rel_entr(total - cuts, total * (1.0 - p_acc0))
    z_access = np.sign(cuts - inner) * np.sqrt(np.maximum(0.0, deviance))
    absolute = rel_entr(cuts, t_bg_prior) - cuts + t_bg_prior
    z_absolute = np.sign(cuts - t_bg_prior) * np.sqrt(2.0 * np.maximum(0.0, absolute))
    open_score = np.minimum(z_absolute, np.maximum(z_access, z_span)) * (np.pi / np.sqrt(3.0))
    accessible = expit(_center(open_score, closed, 0.0, alpha))

    density = np.log(cuts + 0.5) + np.log((cuts + 0.5) / (inner + 0.5))
    exposure = _center(density, closed, float(np.log(t_bg_prior + 0.5)), alpha)
    sequence = kl_scale * (log_z - a_bg)
    profile = np.column_stack((
        density,
        np.log(cuts + 0.5),
        np.log(short + 0.5),
        np.log((covered + 0.5) / (expected + 0.5)),
        z_span,
        z,
        z_access,
        score / (cuts + 1.0),
        info / (cuts + 1.0),
    ))
    energy, association = _affinity_evidence(
        groups, bases, pwm, sequence, profile, score, info, moments[:, 2], ~closed
    )
    contrast, share = _binary_contrast(score, info, moments, ~closed, phi)

    # 3. Blend held-out reverse-total-within axial contrast on (sequence, translation)
    X_ax = np.column_stack((sequence, raw14[:, 6]))
    ll_ax = _predict_axial_reverse_total_within(groups, X_ax, raw14, closed, cuts, total, p_acc0)
    association = (1.0 - share) * association + share * ll_ax

    # 4. Shift-reference allocation + sequence-neutral Frechet lower-bound competition
    delta = np.maximum(0.0, -log_q - 1.0)
    event = -np.expm1(-delta)
    log_bound = -delta
    opportunity = accessible[:, None] * event
    positive, reflected = opportunity.T
    dynamic = alpha * expit(exposure + energy) * (total > 0.0)

    pos_keep = positive > 0.0
    if pos_keep.any():
        prior_lp = np.log(alpha) + log_expit(exposure + sequence)
        log_prior_odds = prior_lp - np.log(-np.expm1(prior_lp))
        odds = log_prior_odds + association + contrast - (1.0 - share) * log_bound[:, 0]
        cap = positive[pos_keep]
        direct = cap * expit(odds[pos_keep])
        retain = 1.0 - min(1.0, float(reflected.sum()) / float(positive.sum()))
        preference = (energy[pos_keep] + density[pos_keep]) / (kl_scale if kl_scale > 0.0 else 1.0)
        weight = 1.0 - dynamic[pos_keep]
        identified = _assign(preference + contrast[pos_keep], cap, weight, direct, retain)
        identified = _amount_reference(identified, exposure, sequence, energy, positive, reflected)
        dynamic[pos_keep] += weight * identified

    return z, z_span, z_access, np.exp(log_q[:, 0]), np.clip(dynamic, 0.0, 1.0)
