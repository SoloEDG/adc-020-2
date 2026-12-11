"""Exact scaled forward/backward filtering and smoothing.

Scale is carried in the log domain so arbitrarily small likelihoods are
representable without underflow to NaN.  Evidence pieces at the same instant
are merged exactly (see :meth:`Subject.checkpoints`), so splitting a review
into two equivalent pieces at one time never double counts and zero-length
adjacent reviews are harmless.

The forward pass never looks at evidence after a candidate ``cutoff``; the
smoother uses the complete history.  Both are exposed so a caller can audit
them separately.
"""

import math
from dataclasses import dataclass

from .linalg import expm, mat_col, row_mat
from .model import HistoryError


class ImpossibleEvidence(HistoryError):
    """The evidence sequence has probability zero: no training step allowed."""


@dataclass(frozen=True)
class ForwardResult:
    times: tuple  # merged evidence times used, ascending
    filtered: tuple  # posterior after the evidence at each time
    loglik: float
    likelihoods: tuple  # per-time merged evidence likelihood vector
    log_scale: tuple  # cumulative log normaliser at each time


def initial_distribution(model):
    """Uniform over recoverable states; zero on terminal states."""
    s = model.n_transient
    return tuple((1.0 / s if i < s else 0.0) for i in range(model.n_states))


def propagate(model, log_rates, row, left, right):
    """Advance a row distribution over ``(left, right]``.

    Terminal states are absorbing: their generator rows are zero, so terminal
    mass stays put and no transition is invented.
    """
    for b, d in model.bins(left, right):
        if d <= 0.0:
            continue
        e = expm(model.bin_generator(log_rates, b), d)
        row = row_mat(row, e)
    return row


def propagate_back(model, log_rates, col, left, right):
    """Carry a column of backward weights back across ``(left, right]``."""
    for b, d in reversed(model.bins(left, right)):
        if d <= 0.0:
            continue
        e = expm(model.bin_generator(log_rates, b), d)
        col = mat_col(e, col)
    return col


def _normalise(row):
    total = math.fsum(row)
    if not math.isfinite(total) or total <= 0.0:
        raise ImpossibleEvidence("evidence sequence has zero probability")
    return tuple(x / total for x in row), math.log(total)


def checkpoints(model, subject, cutoff=None):
    """Merged ``(time, likelihood)`` pairs, restricted to ``time <= cutoff``."""
    cps = subject.checkpoints()
    if cutoff is None:
        return cps
    cutoff = float(cutoff)
    if not subject.start <= cutoff <= model.ends[-1]:
        raise HistoryError("cutoff outside the observed window")
    return tuple((t, lik) for t, lik in cps if t <= cutoff)


def forward_filter(model, subject, log_rates, cutoff=None):
    """Scaled forward pass over the merged reviews at or before ``cutoff``.

    The prior at ``subject.start`` is uniform over recoverable states.  Gaps
    between reviews are integrated with the model, so an unobserved stretch is
    never treated as a frozen state.  If the evidence at some time has zero
    likelihood under the model, :class:`ImpossibleEvidence` is raised before
    any parameter update can happen.
    """
    model.validate_log_rates(log_rates)
    cps = checkpoints(model, subject, cutoff)
    row = initial_distribution(model)
    times = []
    posts = []
    liks = []
    scales = []
    loglik = 0.0
    prev = subject.start
    for t, lik in cps:
        if t > prev:
            row = propagate(model, log_rates, row, prev, t)
        row = tuple(a * b for a, b in zip(row, lik))
        row, lscale = _normalise(row)
        loglik += lscale
        times.append(t)
        posts.append(row)
        liks.append(lik)
        scales.append(loglik)
        prev = t
    if not cps:
        row, lscale = _normalise(row)
        loglik += lscale
    return ForwardResult(tuple(times), tuple(posts), loglik, tuple(liks), tuple(scales))


def smooth(model, subject, log_rates, cutoff=None):
    """Smoothed posteriors at the merged review times using all evidence.

    ``filtered`` from :func:`forward_filter` uses only the prefix; this uses
    the complete history.  Returns ``(times, smoothed, loglik)``.
    """
    cutoff = subject.stop if cutoff is None else float(cutoff)
    fwd = forward_filter(model, subject, log_rates, cutoff)
    times = fwd.times
    if not times:
        return tuple(), tuple(), fwd.loglik
    beta = (1.0,) * model.n_states
    if times[-1] < cutoff:
        beta = propagate_back(model, log_rates, beta, times[-1], cutoff)
    out = [None] * len(times)
    for m in range(len(times) - 1, -1, -1):
        # ``beta`` is the message from strictly after times[m]; the evidence at
        # times[m] is already inside filtered[m], so it is applied only once.
        out[m] = tuple(a * b for a, b in zip(fwd.filtered[m], beta))
        beta = tuple(a * b for a, b in zip(beta, fwd.likelihoods[m]))
        if m > 0:
            beta = propagate_back(model, log_rates, beta, times[m - 1], times[m])
    normed = []
    for v in out:
        total = math.fsum(v)
        if not math.isfinite(total) or total <= 0.0:
            raise ImpossibleEvidence("zero smoothing weight")
        normed.append(tuple(x / total for x in v))
    return times, tuple(normed), fwd.loglik
