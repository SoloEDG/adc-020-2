"""Model definition, review-history compilation and exact evidence algebra.

A :class:`MultiStateModel` describes ``S`` recoverable states (indices
``0..S-1``) and ``T`` mutually exclusive terminal states (``S..S+T-1``).  The
only allowed transitions are transient -> transient (recovery/deterioration)
and transient -> terminal (death by one of the competing causes).  Terminal
states are absorbing, so a termina/terminal -> terminal transition is never a
parameter.

Intensities are piecewise constant on the bins delimited by ``ends``.
``changes`` are externally supplied business time points at which the
intensities may jump; every change point must be a bin boundary so that all
interval integrals are exact.

Parameters are ``log_rates[b][i][j]``:

* ``j < S`` with ``j != i``: transient transition ``i -> j``;
* ``j >= S``: competing terminal transition ``i -> (j - S)``.

The diagonal ``log_rates[b][i][i]`` is fixed at zero (a self transition is not
a parameter).
"""

import math
from bisect import bisect_left
from dataclasses import dataclass


SET = "set"
TEST = "test"


class HistoryError(ValueError):
    """Malformed or contradictory review history."""


@dataclass(frozen=True)
class MultiStateModel:
    n_states: int
    n_terminal: int
    ends: tuple
    changes: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "ends", tuple(float(x) for x in self.ends))
        object.__setattr__(self, "changes", tuple(sorted(float(x) for x in self.changes)))
        if type(self.n_states) is not int or type(self.n_terminal) is not int:
            raise HistoryError("state counts must be integers")
        if self.n_states < 2 or not 1 <= self.n_terminal < self.n_states:
            raise HistoryError("need at least one recoverable and one terminal state")
        if any(not math.isfinite(t) or t <= 0 for t in self.ends):
            raise HistoryError("grid ends must be positive and finite")
        if any(a >= b for a, b in zip(self.ends, self.ends[1:])):
            raise HistoryError("grid ends must be strictly increasing")
        if not self.ends:
            raise HistoryError("grid must not be empty")
        if any(c not in self.ends for c in self.changes):
            raise HistoryError("a business change point must be a bin boundary")
        if any(a >= b for a, b in zip(self.changes, self.changes[1:])):
            raise HistoryError("change points must be distinct")

    # -- shapes ---------------------------------------------------------
    @property
    def n_transient(self):
        return self.n_states - self.n_terminal

    @property
    def n_bins(self):
        return len(self.ends)

    @property
    def terminal(self):
        return tuple(range(self.n_transient, self.n_states))

    @property
    def transient(self):
        return tuple(range(self.n_transient))

    @property
    def param_shape(self):
        s = self.n_transient
        return (self.n_bins, s, s + self.n_terminal)

    def empty_log_rates(self, fill=0.0):
        j, i, k = self.param_shape
        out = []
        for b in range(j):
            block = []
            for s in range(i):
                block.append(tuple(0.0 if s == t else float(fill) for t in range(k)))
            out.append(tuple(block))
        return tuple(out)

    def validate_log_rates(self, log_rates):
        j, i, k = self.param_shape
        if len(log_rates) != j:
            raise HistoryError("model/grid shape")
        for b, block in enumerate(log_rates):
            if len(block) != i:
                raise HistoryError("rate shape")
            for s, row in enumerate(block):
                if len(row) != k:
                    raise HistoryError("rate shape")
                for t, v in enumerate(row):
                    if type(v) not in (int, float) or not math.isfinite(float(v)):
                        raise HistoryError("rate must be finite")
                    if t == s and v != 0.0:
                        raise HistoryError("self transition is not a parameter")
        return True

    # -- generators -----------------------------------------------------
    def bin_generator(self, log_rates, b):
        """Full ``n_states`` x ``n_states`` generator for bin ``b``."""
        s = self.n_transient
        k = s + self.n_terminal
        n = self.n_states
        block = log_rates[b]
        g = [[0.0] * n for _ in range(n)]
        for i in range(s):
            row = block[i]
            total = 0.0
            for t in range(k):
                if t == i:
                    continue
                x = float(row[t])
                rate = math.exp(x) if x > -745.0 else 0.0
                if not math.isfinite(rate):
                    raise HistoryError("unrepresentable intensity")
                g[i][t] = rate
                total += rate
            g[i][i] = -total
        return tuple(tuple(r) for r in g)

    def transient_generator(self, log_rates, b):
        s = self.n_transient
        g = self.bin_generator(log_rates, b)
        return tuple(tuple(g[i][j] for j in range(s)) for i in range(s))

    # -- time domain ----------------------------------------------------
    def duration(self, left, right):
        if not (0.0 <= left <= right <= self.ends[-1]):
            raise HistoryError("interval outside grid")
        out = []
        lo = 0.0
        for hi in self.ends:
            out.append(max(0.0, min(right, hi) - max(left, lo)))
            lo = hi
        return tuple(out)

    def bins(self, left, right):
        return [(b, d) for b, d in enumerate(self.duration(left, right)) if d > 0.0]

    def bin_of(self, t):
        return bisect_left(self.ends, t)


# ---------------------------------------------------------------------------
# Evidence


def _probabilities(matrix, n):
    if not isinstance(matrix, (list, tuple)) or len(matrix) != n:
        raise HistoryError("detector matrix shape")
    rows = []
    for row in matrix:
        if not isinstance(row, (list, tuple)) or len(row) != n:
            raise HistoryError("detector matrix shape")
        vals = []
        for v in row:
            if type(v) not in (int, float) or not math.isfinite(float(v)):
                raise HistoryError("detector matrix entry")
            if not 0.0 <= float(v) <= 1.0:
                raise HistoryError("detector probability out of range")
            vals.append(float(v))
        if abs(math.fsum(vals) - 1.0) > 1e-9:
            raise HistoryError("detector rows must sum to one")
        rows.append(tuple(vals))
    return tuple(rows)


@dataclass(frozen=True)
class Review:
    """One review: unobserved ``(left, right]`` then evidence at ``right``."""

    left: float
    right: float
    kind: str
    mask: tuple  # deterministic likelihood per state ('set' and 'test')
    detail: tuple = ()  # recorded detector outcomes, to detect exact duplication

    def likelihood(self):
        return self.mask

    def key(self):
        return (self.left, self.right, self.kind, self.mask, self.detail)


def parse_review(model, spec):
    if not isinstance(spec, dict) or set(spec) - {"left", "right", "evidence"}:
        raise HistoryError("unsupported review fields")
    try:
        left = spec["left"]
        right = spec["right"]
    except KeyError:
        raise HistoryError("review bounds required")
    if type(left) not in (int, float) or type(right) not in (int, float):
        raise HistoryError("review bounds must be numbers")
    left, right = float(left), float(right)
    if not (math.isfinite(left) and math.isfinite(right)):
        raise HistoryError("review bounds must be finite")
    if not 0.0 <= left <= right <= model.ends[-1]:
        # A zero-length review is legal: it states "at this instant the true
        # state is in this set" and inserts no exposure.  Negative width is a
        # malformed history.
        raise HistoryError("review outside grid")
    ev = spec.get("evidence")
    if not isinstance(ev, dict):
        raise HistoryError("evidence required at every review")
    n = model.n_states
    if ev.get("kind") == SET:
        if set(ev) - {"kind", "states"}:
            raise HistoryError("unsupported evidence fields")
        states = ev.get("states")
        if not isinstance(states, (list, tuple)) or not states:
            raise HistoryError("evidence state set required")
        chosen = set()
        for s in states:
            if type(s) is not int or not 0 <= s < n:
                raise HistoryError("evidence state out of range")
            chosen.add(s)
        terminals = chosen & set(model.terminal)
        if len(terminals) > 1:
            # Dead states are absorbing, so a single patient cannot be in two
            # different terminal states at one time.  Rejecting here keeps the
            # evidence algebra exact instead of relying on zero likelihoods.
            raise HistoryError("evidence names more than one terminal state")
        mask = tuple(1.0 if i in chosen else 0.0 for i in range(n))
        return Review(left, right, SET, mask, tuple(sorted(chosen)))
    if ev.get("kind") == TEST:
        if set(ev) - {"kind", "matrix", "outcomes"}:
            raise HistoryError("unsupported evidence fields")
        matrix = _probabilities(ev.get("matrix"), n)
        outcomes = ev.get("outcomes", list(range(n)))
        if not isinstance(outcomes, (list, tuple)) or not outcomes:
            raise HistoryError("detector outcomes required")
        chosen = set()
        for r in outcomes:
            if type(r) is not int or not 0 <= r < n:
                raise HistoryError("detector outcome out of range")
            chosen.add(r)
        mask = tuple(math.fsum(matrix[r][i] for r in sorted(chosen)) for i in range(n))
        return Review(left, right, TEST, mask, tuple(sorted(chosen)))
    raise HistoryError("unknown evidence kind")


@dataclass(frozen=True)
class Subject:
    """Immutable evaluation unit for one person's complete review history."""

    id: str
    weight: float
    start: float
    stop: float
    reviews: tuple
    revision: int = 0

    def checkpoints(self):
        """Merged evidence times: ``((time, likelihood), ...)``.

        Two equivalent pieces of evidence at the same time are multiplied
        together, so splitting one review into two halves at the same instant
        yields the same likelihood as the unsplit review.  No interval is
        inserted between them, so no double counting is possible.
        """
        merged = {}
        order = []
        for r in self.reviews:
            if r.right in merged:
                merged[r.right] = tuple(
                    a * b for a, b in zip(merged[r.right], r.likelihood())
                )
            else:
                merged[r.right] = r.likelihood()
                order.append(r.right)
        order.sort()
        return tuple((t, merged[t]) for t in order)

    def with_weight(self, weight):
        return Subject(self.id, float(weight), self.start, self.stop, self.reviews, self.revision)


def compile_history(model, subject_id, history, weight=1.0, revision=0):
    """Validate a review history and return an immutable :class:`Subject`.

    The history may arrive in any order; the compiled subject is sorted by
    ``(right, left)``.  Overlapping reviews are rejected.  Gaps between
    reviews are allowed: they are integrated with the model, which is exactly
    why "no review" never means "state frozen".
    """
    if not isinstance(subject_id, str) or not subject_id:
        raise HistoryError("subject identity required")
    if type(weight) not in (int, float) or not math.isfinite(float(weight)) or weight <= 0:
        raise HistoryError("subject weight must be positive and finite")
    if type(revision) is not int or revision < 0:
        raise HistoryError("revision must be a non-negative integer")
    if not isinstance(history, (list, tuple)) or not history:
        raise HistoryError("review history required")
    reviews = [parse_review(model, h) for h in history]
    reviews.sort(key=lambda r: (r.right, r.left))
    for a, b in zip(reviews, reviews[1:]):
        if b.left < a.right:
            raise HistoryError("overlapping review intervals")
    return Subject(subject_id, float(weight), reviews[0].left, reviews[-1].right, tuple(reviews), revision)


def merge_evidence(model, subject, extra_reviews):
    """Return a new subject with extra reviews merged, without mutating input.

    Used when interval evidence for one subject arrives after other intervals
    were already evaluated: the caller recomputes the subject from the full
    merged history, so parameter contributions are never mixed across
    versions of the posterior.
    """
    reviews = list(subject.reviews) + [parse_review(model, h) for h in extra_reviews]
    reviews.sort(key=lambda r: (r.right, r.left))
    for a, b in zip(reviews, reviews[1:]):
        if b.left < a.right:
            raise HistoryError("overlapping review intervals")
    return Subject(subject.id, subject.weight, reviews[0].left, reviews[-1].right, tuple(reviews), subject.revision)
