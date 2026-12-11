"""Per-subject objective contribution, and recombination.

The negative log-likelihood of one subject is

    -log Z = -log scale, accumulated in the scaled forward filter,

and its gradient is

    d(-log Z)/d log rate_{b,i,j}
        = rate_{b,i,j} * E[count of i -> j in bin b]   (complete history)

with the *same* expectation as :func:`expected_counts`, so the gradient and the
reported expected counts are consistent by construction.

Each contribution is immutable and carries the identity of the subject plus a
content fingerprint of its evidence.  Recombining contributions sums their
mass-weighted losses and gradients.  A subject may be split by interval across
processes, but the pieces are never interpreted as independent observations:
:func:`combine` refuses duplicate subject identities and requires that a
subject's contribution is *recomputed* from its full merged history whenever
new interval evidence arrives.  Incremental merge of old and new expectations
is therefore impossible by API, which is what prevents mixing posteriors.
"""

import hashlib
import json
import math
from dataclasses import dataclass

from .counts import interval_statistics
from .forward import ImpossibleEvidence, forward_filter, smooth
from .model import HistoryError


@dataclass(frozen=True)
class Contribution:
    subject: str
    weight: float
    loss: float  # negative log likelihood, per unit weight
    gradient: tuple  # rows over bins, transient, destinations
    evidence: str  # fingerprint of the evidence history
    loglik: float

    def scaled(self):
        return (self.weight * self.loss, self.weight * self.gradient)


def evidence_fingerprint(subject):
    payload = [
        subject.id,
        subject.start,
        subject.stop,
        [[r.left, r.right, r.kind, list(r.mask), list(r.detail)] for r in subject.reviews],
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    ).hexdigest()


def evaluate_subject(model, subject, log_rates):
    """Full-history loss and gradient for one subject."""
    model.validate_log_rates(log_rates)
    fwd = forward_filter(model, subject, log_rates)
    counts, occupancy = interval_statistics(model, subject, log_rates, forward=fwd)
    j = model.n_bins
    s = model.n_transient
    k = s + model.n_terminal
    grad = []
    for b in range(j):
        block = []
        for i in range(s):
            row = [0.0] * k
            for q in range(k):
                if q == i:
                    continue
                rate = (
                    math.exp(log_rates[b][i][q])
                    if log_rates[b][i][q] > -745.0
                    else 0.0
                )
                total = 0.0
                for interval in counts:
                    for bin_index, mat in interval:
                        if bin_index == b:
                            total += mat[i][q]
                occ = 0.0
                for interval in occupancy:
                    for bin_index, occbin in interval:
                        if bin_index == b:
                            occ += occbin[i]
                # d/dlog rate of the generator has both an off-diagonal gain
                # and a diagonal (row-sum) loss, so both counts appear.
                row[q] = rate * occ - total
            block.append(tuple(row))
        grad.append(tuple(block))
    loss = -fwd.loglik
    if not math.isfinite(loss):
        raise ImpossibleEvidence("non-finite negative log likelihood")
    return Contribution(
        subject.id,
        subject.weight,
        loss,
        tuple(grad),
        evidence_fingerprint(subject),
        fwd.loglik,
    )


def combine(model, contributions):
    """Merge contributions of disjoint subjects into one weighted average."""
    model.validate_log_rates(contributions[0].gradient) if contributions else None
    ids = [c.subject for c in contributions]
    if len(set(ids)) != len(ids):
        raise HistoryError("duplicate subject contributions")
    mass = math.fsum(c.weight for c in contributions)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("empty training cohort")
    j = model.n_bins
    s = model.n_transient
    k = s + model.n_terminal
    loss = math.fsum(c.weight * c.loss for c in contributions) / mass
    grad = []
    for b in range(j):
        block = []
        for i in range(s):
            block.append(
                tuple(
                    math.fsum(c.weight * c.gradient[b][i][q] for c in contributions) / mass
                    for q in range(k)
                )
            )
        grad.append(tuple(block))
    return loss, tuple(grad), mass


def gradient(model, subject, log_rates):
    return evaluate_subject(model, subject, log_rates).gradient
