"""Per-interval distributed evaluation of one subject.

A single person's review history is split at every evidence time into
intervals, and each interval is further split at grid bins.  Every resulting
*piece* ``(interval, bin)`` is an independent unit of work:

* phase 1 — a worker owns the piece and computes ``exp(Q_b d)`` for its own
  small width ``d``; the parent only multiplies the resulting matrices to get
  the filtered and backward messages at the piece boundaries,
* phase 2 — the same piece recomputes the occupancy integral
  ``K[j][i] = int A_i(t) B_j(t) dt`` from the boundary messages the parent
  sends back.

So different review intervals of the *same* person are held and evaluated by
different OS processes.  The parent never needs the raw review records after
planning: it holds only boundary messages.  When a piece's evidence arrives
late, the planner is rebuilt from the merged history and the whole chain is
recomputed — the old chain is never patched, so old and new evidence can never
be folded into a single update.

The arithmetic is identical to :func:`survival.multistate.objective.evaluate_subject`
apart from summation order (tolerance 1e-13).
"""

import math
import os
from dataclasses import dataclass

from .counts import _rates
from .forward import ImpossibleEvidence, initial_distribution
from .linalg import expm, expm_pair, outer


@dataclass(frozen=True)
class Piece:
    """One (interval, bin) piece of a subject's history."""

    interval: int
    bin: int
    left: float
    right: float
    likelihood: tuple  # evidence at the right end of the interval


@dataclass(frozen=True)
class Plan:
    pieces: tuple
    boundaries: tuple  # times per interval start, plus the final stop
    interval_likelihoods: tuple

    @property
    def n_intervals(self):
        return len(self.boundaries) - 1


def plan_subject(model, subject):
    """Split a compiled subject into independently ownable pieces."""
    cps = subject.checkpoints()
    times = [subject.start] + [t for t, _ in cps]
    liks = [None] + [lik for _, lik in cps]
    pieces = []
    for m in range(len(times) - 1):
        left, right = times[m], times[m + 1]
        lik = liks[m + 1]
        for b, d in model.bins(left, right):
            seg_left = max(left, model.ends[b - 1] if b > 0 else 0.0)
            seg_right = min(right, model.ends[b])
            pieces.append(Piece(m, b, seg_left, seg_right, tuple(lik)))
    return Plan(tuple(pieces), tuple(times), tuple(liks))


def _phase1(job):
    model, log_rates, piece = job
    e = expm(model.bin_generator(log_rates, piece.bin), piece.right - piece.left)
    return os.getpid(), e


def _phase2(job):
    model, log_rates, piece, alpha, beta, z = job
    seed = outer(tuple(beta), tuple(alpha))
    kint = expm_pair(
        model.bin_generator(log_rates, piece.bin), seed, piece.right - piece.left
    )[1]
    s = model.n_transient
    k = s + model.n_terminal
    rates = _rates(model, log_rates, piece.bin)
    counts = [
        [0.0 if i == j else rates[i][j] * kint[j][i] / z for j in range(k)]
        for i in range(s)
    ]
    occ = [kint[i][i] / z for i in range(s)]
    return os.getpid(), piece, counts, occ


def _run_pool(workers, fn, jobs):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(
        max_workers=min(workers, len(jobs)), mp_context=mp.get_context("spawn")
    ) as pool:
        return list(pool.map(fn, jobs))


def evaluate_distributed(model, subject, log_rates, workers=2):
    """Loss, gradient, counts and occupancy for one subject, piecewise in workers."""
    model.validate_log_rates(log_rates)
    plan = plan_subject(model, subject)
    n = model.n_states
    s = model.n_transient

    # phase 1: per-piece transition matrices, computed in worker processes
    phase1 = _run_pool(workers, _phase1, [(model, log_rates, p) for p in plan.pieces])
    pids = {pid for pid, _ in phase1}
    matrices = [e for _, e in phase1]
    by_piece = {}
    for piece, e in zip(plan.pieces, matrices):
        by_piece[piece] = e

    # parent: forward messages at every piece boundary, and per-interval z
    alpha_at = []  # alpha after each piece
    alpha = initial_distribution(model)
    interval_order = []
    current_interval = 0
    loglik = 0.0
    post_evidence = {}
    for piece in plan.pieces:
        if piece.interval != current_interval:
            # apply evidence at the boundary between intervals
            lik = plan.interval_likelihoods[current_interval + 1]
            alpha = tuple(a * b for a, b in zip(alpha, lik))
            total = math.fsum(alpha)
            if total <= 0.0 or not math.isfinite(total):
                raise ImpossibleEvidence("evidence sequence has zero probability")
            loglik += math.log(total)
            alpha = tuple(x / total for x in alpha)
            post_evidence[current_interval] = alpha
            current_interval = piece.interval
        e = by_piece[piece]
        alpha = tuple(
            math.fsum(alpha[i] * e[i][j] for i in range(n)) for j in range(n)
        )
        alpha_at.append(alpha)
    # evidence at the final time
    lik = plan.interval_likelihoods[-1]
    alpha = tuple(a * b for a, b in zip(alpha, lik))
    total = math.fsum(alpha)
    if total <= 0.0 or not math.isfinite(total):
        raise ImpossibleEvidence("evidence sequence has zero probability")
    loglik += math.log(total)
    alpha = tuple(x / total for x in alpha)
    post_evidence[plan.n_intervals - 1] = alpha

    # parent: backward messages at every piece boundary.  ``beta_after[idx]``
    # is the message at the piece's right boundary including the evidence at
    # that boundary and every later review.
    beta_after = [None] * len(plan.pieces)
    last_lik = plan.interval_likelihoods[-1]
    beta = tuple(last_lik) if last_lik is not None else (1.0,) * n
    current_interval = plan.n_intervals - 1
    for idx in range(len(plan.pieces) - 1, -1, -1):
        piece = plan.pieces[idx]
        if piece.interval != current_interval:
            # leave interval ``current_interval`` at its left boundary, where
            # the evidence of the previous interval's right end sits
            lik = plan.interval_likelihoods[current_interval]
            if lik is not None:
                beta = tuple(b * l for b, l in zip(beta, lik))
            current_interval = piece.interval
        beta_after[idx] = beta
        e = by_piece[piece]
        beta = tuple(
            math.fsum(e[i][j] * beta[j] for j in range(n)) for i in range(n)
        )

    # interval normalisers and the alpha entering each interval
    z_by_interval = []
    for m in range(plan.n_intervals):
        left = plan.boundaries[m]
        right = plan.boundaries[m + 1]
        alpha_in = (
            post_evidence[m - 1] if m > 0 else initial_distribution(model)
        )
        beta_out = None
        # backward message at the right end, after that interval's evidence
        # equals beta_after of the last piece of the interval, times evidence
        idxs = [i for i, p in enumerate(plan.pieces) if p.interval == m]
        last = idxs[-1]
        # beta_after[last] already includes the evidence at the interval's
        # right endpoint; applying it twice would double count.
        beta_out = beta_after[last]
        # propagate beta_out back across this interval
        bvec = beta_out
        for idx in reversed(idxs):
            e = by_piece[plan.pieces[idx]]
            bvec = tuple(
                math.fsum(e[i][j] * bvec[j] for j in range(n)) for i in range(n)
            )
        z = math.fsum(a * b for a, b in zip(alpha_in, bvec))
        if z <= 0.0 or not math.isfinite(z):
            raise ImpossibleEvidence("zero interval probability")
        z_by_interval.append(z)

    # phase 2: expected counts, again per piece in workers
    jobs = []
    alpha_in = initial_distribution(model)
    for m in range(plan.n_intervals):
        idxs = [i for i, p in enumerate(plan.pieces) if p.interval == m]
        last = idxs[-1]
        beta_out = beta_after[last]
        # forward alpha at the start of each piece, backward beta at its end
        a = post_evidence[m - 1] if m > 0 else initial_distribution(model)
        b_at_end = {}
        bvec = beta_out
        for idx in reversed(idxs):
            b_at_end[idx] = bvec
            e = by_piece[plan.pieces[idx]]
            bvec = tuple(
                math.fsum(e[i][j] * bvec[j] for j in range(n)) for i in range(n)
            )
        for idx in idxs:
            piece = plan.pieces[idx]
            jobs.append((model, log_rates, piece, a, b_at_end[idx], z_by_interval[m]))
            e = by_piece[piece]
            a = tuple(
                math.fsum(a[i] * e[i][j] for i in range(n)) for j in range(n)
            )
    phase2 = _run_pool(workers, _phase2, jobs)
    pids.update(pid for pid, *_ in phase2)

    j_bins = model.n_bins
    k = s + model.n_terminal
    total_counts = [[[0.0] * k for _ in range(s)] for _ in range(j_bins)]
    total_occ = [[0.0] * s for _ in range(j_bins)]
    for _, piece, counts, occ in phase2:
        for i in range(s):
            total_occ[piece.bin][i] += occ[i]
            for j in range(k):
                total_counts[piece.bin][i][j] += counts[i][j]

    grad = []
    for b in range(j_bins):
        block = []
        for i in range(s):
            row = []
            for q in range(k):
                if q == i:
                    row.append(0.0)
                    continue
                rate = math.exp(log_rates[b][i][q]) if log_rates[b][i][q] > -745.0 else 0.0
                row.append(rate * total_occ[b][i] - total_counts[b][i][q])
            block.append(tuple(row))
        grad.append(tuple(block))
    return dict(
        loss=-loglik,
        loglik=loglik,
        gradient=tuple(grad),
        counts=tuple(tuple(tuple(r) for r in blk) for blk in total_counts),
        occupancy=tuple(tuple(r) for r in total_occ),
        pids=tuple(sorted(pids)),
        pieces=len(plan.pieces),
        intervals=plan.n_intervals,
    )
