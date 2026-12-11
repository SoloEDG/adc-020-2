"""Terminal-cause prediction at a fixed cutoff.

Only evidence at or before ``cutoff`` enters the computation, so a cutoff
prediction can never leak future reviews.  The result reports

* ``survival``: probability of still being in a recoverable state at the
  cutoff,
* ``causes``: probability that the (mutually exclusive) terminal state is each
  competing cause,
* ``state``: the full posterior over all states.

``survival + sum(causes) == 1`` up to round-off by construction.  Smoothed
posteriors, which use the complete history, are produced by
:func:`survival.multistate.forward.smooth` and are intentionally a separate
call so the two cannot be confused.
"""

import math

from .forward import (
    ImpossibleEvidence,
    _normalise,
    checkpoints,
    initial_distribution,
    propagate,
)
from .model import HistoryError


def terminal_prediction(model, subject, log_rates, cutoff):
    """Terminal-cause distribution at ``cutoff`` for one subject."""
    model.validate_log_rates(log_rates)
    cutoff = float(cutoff)
    if not math.isfinite(cutoff) or not subject.start <= cutoff <= model.ends[-1]:
        raise HistoryError("cutoff outside the grid")
    cps = checkpoints(model, subject, cutoff)
    row = initial_distribution(model)
    loglik = 0.0
    prev = subject.start
    for t, lik in cps:
        if t > prev:
            row = propagate(model, log_rates, row, prev, t)
        row = tuple(a * b for a, b in zip(row, lik))
        if t >= cutoff:
            row, lscale = _normalise(row)
            loglik += lscale
            prev = t
            break
        row, lscale = _normalise(row)
        loglik += lscale
        prev = t
    if prev < cutoff:
        row = propagate(model, log_rates, row, prev, cutoff)
        row, lscale = _normalise(row)
        loglik += lscale
    surv = math.fsum(row[i] for i in model.transient)
    causes = tuple(row[i] for i in model.terminal)
    total = surv + math.fsum(causes)
    if not math.isfinite(total) or abs(total - 1.0) > 1e-9:
        raise ImpossibleEvidence("prediction mass does not sum to one")
    return dict(
        survival=surv,
        causes=causes,
        state=row,
        times=tuple(t for t, _ in cps),
        loglik=loglik,
        cutoff=cutoff,
    )
