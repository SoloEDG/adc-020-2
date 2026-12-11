"""Per-subject sharded training.

One subject's complete review history is one shard.  Shards can be owned by
different OS processes (``spawn`` start method, so no memory is inherited);
the parent process owns the only mutable reference and performs the single
parameter update per step.

Later-arriving interval evidence for a subject is handled by *replacing* that
subject's shard with a freshly compiled one, then recomputing the whole step
from the full merged histories.  Old and new posteriors are never combined
into one contribution, which is what keeps the result identical to
concentrated per-subject training.
"""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from .model import HistoryError, compile_history, merge_evidence
from .objective import Contribution, combine, evaluate_subject
from .training import TrainingState, train_step


@dataclass(frozen=True)
class Shard:
    """One subject's review history as an independently owned unit."""

    subject: object

    @property
    def key(self):
        return self.subject.id


def make_shards(model, records):
    shards = {}
    for record in records:
        subject = compile_history(
            model,
            record["id"],
            record["history"],
            record.get("weight", 1.0),
            record.get("revision", 0),
        )
        if subject.id in shards and shards[subject.id].subject.revision > subject.revision:
            raise HistoryError("stale revision")
        shards[subject.id] = Shard(subject)
    return tuple(shards[k] for k in sorted(shards))


def update_shard(model, shard, extra_reviews, revision=None):
    """Return a new shard with extra reviews merged (never mutating input).

    The returned subject is a fully recompiled history; the caller must replace
    the shard and recompute the step rather than adding the new evidence's
    contribution to an older one.
    """
    rev = shard.subject.revision if revision is None else revision
    merged = merge_evidence(model, shard.subject, extra_reviews)
    merged = type(merged)(
        merged.id, merged.weight, merged.start, merged.stop, merged.reviews, rev
    )
    return Shard(merged)


def _evaluate(job):
    model, subject, log_rates = job
    return evaluate_subject(model, subject, log_rates)


def train_shards(
    state,
    model,
    shards,
    workers=1,
    lr=0.01,
    momentum=0.8,
    chunk_hint=None,
):
    """One update over every shard; identical to concentrated training.

    ``chunk_hint`` only controls how many shards one task carries; it never
    changes the arithmetic beyond summation order.  A shard (one subject) is
    always evaluated as a whole, so its review intervals may live in one
    process while another subject's intervals live in another.
    """
    model.validate_log_rates(state.log_rates)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    subjects = tuple(s.subject for s in shards)
    if len({s.id for s in subjects}) != len(subjects):
        raise HistoryError("duplicate subjects")
    jobs = [(model, s, state.log_rates) for s in subjects]
    if workers == 1 or len(jobs) == 1:
        results = [_evaluate(j) for j in jobs]
    else:
        import multiprocessing as mp

        with ProcessPoolExecutor(
            max_workers=min(workers, len(jobs)),
            mp_context=mp.get_context("spawn"),
        ) as pool:
            results = list(pool.map(_evaluate, jobs))
    loss, grad, mass = combine(model, results)
    j = model.n_bins
    s = model.n_transient
    k = s + model.n_terminal
    velocity = []
    rates = []
    for b in range(j):
        vblock = []
        rblock = []
        for i in range(s):
            vrow = []
            rrow = []
            for q in range(k):
                if q == i:
                    vrow.append(0.0)
                    rrow.append(0.0)
                    continue
                v = momentum * state.velocity[b][i][q] + grad[b][i][q]
                vrow.append(v)
                rrow.append(state.log_rates[b][i][q] - lr * v)
            vblock.append(tuple(vrow))
            rblock.append(tuple(rrow))
        velocity.append(tuple(vblock))
        rates.append(tuple(rblock))
    new = TrainingState(tuple(rates), tuple(velocity), state.step + 1)
    return new, dict(
        loss=loss,
        mass=mass,
        subjects=len(results),
        step=new.step,
        source=state.fingerprint,
    )
