"""Continuous-time multi-state survival model.

Recoverable disease states plus mutually exclusive terminal states, with
piecewise-constant transition intensities, review-based evidence and exact
finite-state integration.

This package is self-contained and coexists with the single-state
competing-risk trainer in :mod:`survival`.  See :mod:`survival.multistate.model`
for the parameterisation and the evidence algebra.
"""

from .model import (
    SET,
    TEST,
    HistoryError,
    MultiStateModel,
    Review,
    Subject,
    compile_history,
    merge_evidence,
    parse_review,
)
from .forward import (
    ForwardResult,
    ImpossibleEvidence,
    forward_filter,
    initial_distribution,
    propagate,
    propagate_back,
    smooth,
)
from .counts import (
    expected_by_bin,
    expected_counts,
    interval_statistics,
    total_counts,
)
from .objective import Contribution, combine, evaluate_subject, gradient
from .prediction import terminal_prediction
from .training import TrainingState, train_step
from .stream import ReviewCohort, ReviewStream

__all__ = [
    "SET",
    "TEST",
    "HistoryError",
    "ImpossibleEvidence",
    "MultiStateModel",
    "Review",
    "Subject",
    "compile_history",
    "merge_evidence",
    "parse_review",
    "ForwardResult",
    "forward_filter",
    "smooth",
    "initial_distribution",
    "propagate",
    "propagate_back",
    "expected_counts",
    "interval_statistics",
    "total_counts",
    "expected_by_bin",
    "Contribution",
    "combine",
    "evaluate_subject",
    "gradient",
    "terminal_prediction",
    "TrainingState",
    "train_step",
    "ReviewCohort",
    "ReviewStream",
]
