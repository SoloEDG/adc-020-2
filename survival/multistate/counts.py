"""Expected transition counts and posterior occupancy per bin.

For one interval ``(L, R]`` let ``alpha`` be the forward message at ``L``
(after its evidence), ``beta`` the backward message at ``R`` *after* the
evidence at ``R``, and ``Q`` the full generator of a bin.  Define

    A_i(t) = (alpha exp(Q (t-L)))_i,
    B_j(t) = (exp(Q (R-t)) beta)_j,
    Z      = alpha exp(Q (R-L)) beta.

Then ``A_i(t) B_i(t) / Z`` is the posterior probability of state ``i`` at
``t`` and

    E[N_ij] = rate[i][j] / Z * integral_l^r A_i(t) B_j(t) dt

is the posterior expected number of ``i -> j`` transitions inside a bin
``[l, r]``, including transitions into a terminal cause.  With
``Rini[j][k] = beta[j] alpha[k]``,

    K = integral_0^w exp(Q (w-u)) Rini exp(Q u) du

satisfies ``K[j][i] = integral_0^w A_i(t) B_j(t) dt`` and ``K[i][i] / Z`` is
exactly the expected time spent in transient ``i``.  One :func:`expm_pair`
call per bin supplies both.

The full generator is essential: a transient state at ``t`` may already have
reached a terminal state by ``R``, and that terminal evidence weight belongs
to ``B``.  Using the transient block alone would silently drop it.

The NLL gradient follows from ``dQ/dlog rate[i][j] = rate (E_ij - E_ii)``:

    dNLL/dlog rate[i][j] = rate[i][j] * occupancy[i] - E[N_ij],

which is what :func:`objective.evaluate_subject` assembles.
"""

import math

from .forward import (
    ImpossibleEvidence,
    forward_filter,
    initial_distribution,
    propagate,
    propagate_back,
)
from .linalg import expm_pair, outer
from .model import HistoryError


def _rates(model, log_rates, b):
    s = model.n_transient
    k = s + model.n_terminal
    out = []
    for i in range(s):
        row = []
        for j in range(k):
            x = log_rates[b][i][j]
            row.append(math.exp(x) if j != i and x > -745.0 else 0.0)
        out.append(row)
    return out


def interval_statistics(model, subject, log_rates, cutoff=None, forward=None):
    """Return ``(counts, occupancy)`` per interval and bin.

    ``counts[m]`` and ``occupancy[m]`` are tuples of ``(bin_index, matrix)``.
    ``counts[m][k][1][i][j]`` is the expected number of ``i -> j`` transitions
    in that bin (``j >= S`` is terminal cause ``j - S``) and
    ``occupancy[m][k][1][i]`` the expected time spent in transient ``i``.
    Everything is conditioned on the complete evidence up to ``cutoff``.
    """
    model.validate_log_rates(log_rates)
    cutoff = subject.stop if cutoff is None else float(cutoff)
    fwd = forward_filter(model, subject, log_rates, cutoff) if forward is None else forward
    times = (subject.start,) + fwd.times
    n = model.n_states
    s = model.n_transient
    k = s + model.n_terminal

    # betas[m] = backward message just after the evidence at times[m],
    # including that evidence and every later review.
    betas = [None] * len(times)
    beta = (1.0,) * n
    if times[-1] < cutoff:
        beta = propagate_back(model, log_rates, beta, times[-1], cutoff)
    for m in range(len(times) - 1, 0, -1):
        beta = tuple(b * l for b, l in zip(beta, fwd.likelihoods[m - 1]))
        betas[m] = beta
        if m > 0:
            beta = propagate_back(model, log_rates, beta, times[m - 1], times[m])

    all_counts = []
    all_occupancy = []
    for m in range(len(times) - 1):
        left = times[m]
        right = times[m + 1]
        alpha = fwd.filtered[m - 1] if m > 0 else initial_distribution(model)
        beta_end = betas[m + 1]
        z = math.fsum(
            a * b
            for a, b in zip(alpha, propagate_back(model, log_rates, beta_end, left, right))
        )
        if not math.isfinite(z) or z <= 0.0:
            raise ImpossibleEvidence("zero interval probability")
        bin_counts = []
        bin_occupancy = []
        for b, _ in model.bins(left, right):
            seg_left = max(left, model.ends[b - 1] if b > 0 else 0.0)
            seg_right = min(right, model.ends[b])
            a_seg = (
                propagate(model, log_rates, alpha, left, seg_left)
                if seg_left > left
                else alpha
            )
            b_seg = (
                propagate_back(model, log_rates, beta_end, seg_right, right)
                if seg_right < right
                else beta_end
            )
            q = model.bin_generator(log_rates, b)
            width = seg_right - seg_left
            seed = outer(tuple(b_seg), tuple(a_seg))
            e_full, kint = expm_pair(q, seed, width)
            rates = _rates(model, log_rates, b)
            mat = []
            occ = []
            for i in range(s):
                occ.append(kint[i][i] / z)
                mat.append(
                    tuple(
                        0.0 if j == i else rates[i][j] * kint[j][i] / z
                        for j in range(k)
                    )
                )
            bin_counts.append((b, tuple(mat)))
            bin_occupancy.append((b, tuple(occ)))
        all_counts.append(tuple(bin_counts))
        all_occupancy.append(tuple(bin_occupancy))
    return tuple(all_counts), tuple(all_occupancy)


def expected_counts(model, subject, log_rates, cutoff=None, forward=None):
    """Convenience wrapper returning only the expected counts."""
    return interval_statistics(model, subject, log_rates, cutoff, forward)[0]


def total_counts(model, subject, log_rates, cutoff=None):
    """Sum expected counts and occupancy over all intervals and bins."""
    counts, occ = interval_statistics(model, subject, log_rates, cutoff)
    s = model.n_transient
    k = s + model.n_terminal
    total = [[0.0] * k for _ in range(s)]
    occ_total = [0.0] * s
    for interval, occ_interval in zip(counts, occ):
        for (_, mat), (_, occbin) in zip(interval, occ_interval):
            for i in range(s):
                occ_total[i] += occbin[i]
                for j in range(k):
                    total[i][j] += mat[i][j]
    return tuple(tuple(r) for r in total), tuple(occ_total)


def expected_by_bin(model, subject, log_rates, cutoff=None):
    """Expected counts per *time bin*, summed over intervals.

    Returns ``((counts_bin, occupancy_bin), ...)`` indexed by grid bin.  This
    is the form used for the per-bin transition report.
    """
    counts, occ = interval_statistics(model, subject, log_rates, cutoff)
    s = model.n_transient
    k = s + model.n_terminal
    acc = [[[0.0] * k for _ in range(s)] for _ in range(model.n_bins)]
    occ_acc = [[0.0] * s for _ in range(model.n_bins)]
    for interval, occ_interval in zip(counts, occ):
        for (b, mat), (_, occbin) in zip(interval, occ_interval):
            for i in range(s):
                occ_acc[b][i] += occbin[i]
                for j in range(k):
                    acc[b][i][j] += mat[i][j]
    return tuple(
        (tuple(tuple(r) for r in acc[b]), tuple(occ_acc[b])) for b in range(model.n_bins)
    )
