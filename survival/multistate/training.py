"""Training state and the deterministic parameter update.

The parent process owns the only mutable reference: :class:`TrainingState` is
immutable and :func:`train_step` returns a new state.  Workers receive a
compiled subject and a parameter tuple and return a
:class:`~survival.multistate.objective.Contribution`; they never mutate shared
state.

Every parameter and every momentum entry is updated exactly as in concentrated
training.  Parallelism changes only the summation order of per-subject
contributions, so the published tolerance against concentrated training is
1e-13.

An impossible evidence sequence raises before the update, so a fraudulent
training step cannot happen.
"""

import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from .model import HistoryError
from .objective import combine, evaluate_subject


@dataclass(frozen=True)
class TrainingState:
    log_rates: tuple
    velocity: tuple
    step: int = 0

    def __post_init__(self):
        rates = tuple(tuple(tuple(float(x) for x in row) for row in block) for block in self.log_rates)
        vel = tuple(tuple(tuple(float(x) for x in row) for row in block) for block in self.velocity)
        object.__setattr__(self, "log_rates", rates)
        object.__setattr__(self, "velocity", vel)
        if len(rates) != len(vel) or not rates:
            raise HistoryError("state shape")
        for a, b in zip(rates, vel):
            if len(a) != len(b):
                raise HistoryError("state shape")
            for ra, rb in zip(a, b):
                if len(ra) != len(rb):
                    raise HistoryError("state shape")
                for x, y in zip(ra, rb):
                    if not math.isfinite(x) or not math.isfinite(y):
                        raise HistoryError("state must be finite")
        if type(self.step) is not int or self.step < 0:
            raise HistoryError("step must be a non-negative integer")

    @property
    def fingerprint(self):
        payload = [self.log_rates, self.velocity, self.step]
        return hashlib.sha256(
            json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()


def _evaluate(job):
    model, subject, log_rates = job
    return evaluate_subject(model, subject, log_rates)


def train_step(state, model, subjects, workers=1, lr=0.01, momentum=0.8):
    """One gradient step over the complete review histories of all subjects."""
    model.validate_log_rates(state.log_rates)
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not math.isfinite(lr) or lr <= 0.0 or not 0.0 <= momentum < 1.0:
        raise ValueError("optimizer configuration")
    subjects = tuple(subjects)
    if not subjects:
        raise ValueError("empty training cohort")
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
