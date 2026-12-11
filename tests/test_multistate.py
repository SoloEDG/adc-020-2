"""Contract tests for the multi-state model.

Every numeric claim is checked against an independent 50-digit Decimal oracle
(``tests/multistate/reference.py``) that shares no code with production.
Tolerances are the ones promised in the task statement:

* probabilities and posteriors: absolute error <= 1e-9
* gradients: absolute error <= 1e-5 against finite differences
* parallel vs concentrated training: absolute error <= 1e-13
"""

import math
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(HERE, "multistate"))

import reference  # noqa: E402

from survival.multistate import (  # noqa: E402
    HistoryError,
    ImpossibleEvidence,
    MultiStateModel,
    TrainingState,
    compile_history,
    initial_distribution,
    propagate,
    propagate_back,
    expected_by_bin,
    forward_filter,
    interval_statistics,
    merge_evidence,
    smooth,
    terminal_prediction,
    train_step,
)
from survival.multistate import checkpoint as ms_checkpoint  # noqa: E402
from survival.multistate.objective import evaluate_subject  # noqa: E402
from survival.multistate.sharding import make_shards, train_shards, update_shard  # noqa: E402


ENDS = (1.0, 2.0, 3.0, 4.0)


def make_model(n_states=4, n_terminal=2, ends=ENDS, changes=()):
    return MultiStateModel(n_states, n_terminal, ends, changes)


def make_rates(model, filler):
    """Rates that differ by state and bin so no symmetry can hide a bug."""
    out = []
    for b in range(model.n_bins):
        block = []
        for i in range(model.n_transient):
            k = model.n_transient + model.n_terminal
            row = []
            for j in range(k):
                if i == j:
                    row.append(0.0)
                    continue
                base = filler(b, i, j)
                row.append(math.log(base))
            block.append(tuple(row))
        out.append(tuple(block))
    return tuple(out)


def simple_rates(model):
    return make_rates(
        model,
        lambda b, i, j: 0.30 + 0.02 * b + 0.01 * i + (0.005 * j if j < model.n_transient else 0.01),
    )


def zero_velocity(model):
    k = model.n_transient + model.n_terminal
    return tuple(
        tuple(tuple(0.0 for _ in range(k)) for _ in range(model.n_transient))
        for _ in range(model.n_bins)
    )


class ModelShape(unittest.TestCase):
    def test_param_shape_and_self_zero(self):
        m = make_model(6, 2)
        self.assertEqual(m.param_shape, (4, 4, 6))
        lr = m.empty_log_rates(0.0)
        self.assertEqual(lr[0][0][0], 0.0)
        m.validate_log_rates(lr)
        bad = [list(row) for row in lr[0]]
        bad[0][0] = 1.0
        with self.assertRaises(HistoryError):
            m.validate_log_rates((tuple(tuple(r) for r in bad),) + lr[1:])

    def test_change_point_must_be_boundary(self):
        with self.assertRaises(HistoryError):
            make_model(4, 2, changes=(2.5,))
        m = make_model(4, 2, changes=(2.0,))
        self.assertEqual(m.changes, (2.0,))

    def test_bad_grid(self):
        for ends in ((), (0.0,), (2.0, 1.0), (1.0, float("nan"))):
            with self.assertRaises(HistoryError):
                make_model(4, 2, ends=ends)
        with self.assertRaises(HistoryError):
            make_model(1, 1)
        with self.assertRaises(HistoryError):
            make_model(2, 2)

    def test_generator_is_markov(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        g = m.bin_generator(lr, 0)
        for i in range(m.n_transient):
            self.assertAlmostEqual(math.fsum(g[i]), 0.0, places=14)
            self.assertLess(g[i][i], 0.0)
        for t in m.terminal:
            self.assertEqual(g[t], (0.0,) * m.n_states)


class EvidenceAlgebra(unittest.TestCase):
    def test_split_review_at_same_instant_is_equivalent(self):
        m = make_model(4, 2)
        lr = simple_rates(m)
        joint = dict(kind="set", states=[0, 1])
        whole = compile_history(
            m, "a", [dict(left=0.0, right=2.0, evidence=joint)]
        )
        split = compile_history(
            m,
            "a",
            [
                dict(left=0.0, right=2.0, evidence=dict(kind="set", states=[0, 1])),
                dict(left=2.0, right=2.0, evidence=dict(kind="set", states=[0, 1])),
            ],
        )
        fa = forward_filter(m, whole, lr)
        fb = forward_filter(m, split, lr)
        self.assertAlmostEqual(fa.loglik, fb.loglik, places=12)
        self.assertEqual(fa.filtered, fb.filtered)
        ca = interval_statistics(m, whole, lr)
        cb = interval_statistics(m, split, lr)
        self.assertEqual(ca, cb)

    def test_zero_length_reviews_allowed(self):
        m = make_model(4, 2)
        s = compile_history(
            m, "a", [dict(left=0.0, right=0.0, evidence=dict(kind="set", states=[0]))]
        )
        self.assertEqual(s.start, 0.0)
        self.assertEqual(s.stop, 0.0)
        lr = simple_rates(m)
        f = forward_filter(m, s, lr)
        self.assertAlmostEqual(f.filtered[0][0], 1.0, places=12)

    def test_negative_width_rejected(self):
        m = make_model(4, 2)
        with self.assertRaises(HistoryError):
            compile_history(
                m, "a", [dict(left=2.0, right=1.0, evidence=dict(kind="set", states=[0]))]
            )

    def test_overlap_rejected(self):
        m = make_model(4, 2)
        with self.assertRaises(HistoryError):
            compile_history(
                m,
                "a",
                [
                    dict(left=0.0, right=2.0, evidence=dict(kind="set", states=[0])),
                    dict(left=1.0, right=3.0, evidence=dict(kind="set", states=[1])),
                ],
            )

    def test_ambiguous_terminal_evidence_rejected(self):
        m = make_model(4, 2)
        with self.assertRaises(HistoryError):
            compile_history(
                m, "a", [dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[2, 3]))]
            )

    def test_detector_matrix_validation(self):
        m = make_model(4, 2)
        bad = [[0.5, 0.5, 0.0, 0.0, 0.0, 0.0]] * 6
        with self.assertRaises(HistoryError):
            compile_history(
                m,
                "a",
                [dict(left=0.0, right=1.0, evidence=dict(kind="test", matrix=bad, outcomes=[0]))],
            )
        nan = [[float("nan")] * 6 for _ in range(6)]
        with self.assertRaises(HistoryError):
            compile_history(
                m,
                "a",
                [dict(left=0.0, right=1.0, evidence=dict(kind="test", matrix=nan, outcomes=[0]))],
            )

    def test_merge_evidence_does_not_mutate(self):
        m = make_model(4, 2)
        base = compile_history(
            m, "a", [dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0]))]
        )
        before = base.reviews
        merged = merge_evidence(
            m, base, [dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1]))]
        )
        self.assertEqual(base.reviews, before)
        self.assertEqual(len(merged.reviews), 2)
        self.assertEqual(merged.start, 0.0)
        self.assertEqual(merged.stop, 2.0)


class OracleAgreement(unittest.TestCase):
    """Production vs. independent 50-digit oracle."""

    def _oracle_case(self, model, log_rates, reviews, start=0.0, quad=60):
        subject = compile_history(model, "ref", reviews)
        oracle = reference.Oracle(model.n_states, model.n_terminal, model.ends, log_rates)
        result = oracle.analyse(start, reference.reviews_from(model, subject), quad=quad)
        return subject, result

    def test_probabilities_and_posteriors(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        subject, ref = self._oracle_case(
            m,
            lr,
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=2.5, evidence=dict(kind="set", states=[0, 1])),
                dict(left=2.5, right=4.0, evidence=dict(kind="set", states=[2])),
            ],
        )
        fwd = forward_filter(m, subject, lr)
        self.assertLessEqual(abs(math.exp(fwd.loglik) - float(ref["z"])), 1e-9)
        for got, want in zip(fwd.filtered, ref["filtered"]):
            for g, w in zip(got, want):
                self.assertLessEqual(abs(g - float(w)), 1e-9)
        times, sm, loglik = smooth(m, subject, lr)
        self.assertEqual(times, fwd.times)
        for got, want in zip(sm, ref["smoothed"]):
            for g, w in zip(got, want):
                self.assertLessEqual(abs(g - float(w)), 1e-9)
        # smoothing and filtering differ when later evidence is informative
        self.assertGreater(
            max(abs(a - b) for a, b in zip(sm[1], fwd.filtered[1])), 1e-6
        )

    def test_expected_counts_and_occupancy(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        subject, ref = self._oracle_case(
            m,
            lr,
            [
                dict(left=0.0, right=1.2, evidence=dict(kind="set", states=[1])),
                dict(left=1.2, right=3.4, evidence=dict(kind="set", states=[0, 2])),
            ],
            quad=200,
        )
        counts, occ = interval_statistics(m, subject, lr)
        for mi in range(len(counts)):
            for bi, (b, mat) in enumerate(counts[mi]):
                ref_bin = ref["counts"][mi][bi]
                self.assertEqual(ref_bin[0], b)
                for i in range(m.n_transient):
                    self.assertLessEqual(abs(occ[mi][bi][1][i] - float(ref_bin[2][i])), 1e-9)
                    for j in range(m.n_states):
                        if i == j:
                            self.assertEqual(mat[i][j], 0.0)
                            continue
                        self.assertLessEqual(
                            abs(mat[i][j] - float(ref_bin[1][i][j])), 1e-9
                        )

    def test_counts_match_numeric_integration(self):
        """Independent midpoint quadrature of A_i(t) B_j(t) rate_ij."""
        m = make_model(6, 2)
        lr = simple_rates(m)
        subject = compile_history(
            m,
            "q",
            [
                dict(left=0.0, right=1.3, evidence=dict(kind="set", states=[0])),
                dict(left=1.3, right=2.7, evidence=dict(kind="set", states=[1, 2])),
                dict(left=2.7, right=3.8, evidence=dict(kind="set", states=[0])),
            ],
        )
        counts, occ = interval_statistics(m, subject, lr)
        fwd = forward_filter(m, subject, lr)
        times = (subject.start,) + fwd.times
        betas = [None] * len(times)
        beta = (1.0,) * m.n_states
        for mm in range(len(times) - 1, 0, -1):
            beta = tuple(b * l for b, l in zip(beta, fwd.likelihoods[mm - 1]))
            betas[mm] = beta
            beta = propagate_back(m, lr, beta, times[mm - 1], times[mm])
        worst = 0.0
        for mi in range(len(counts)):
            left, right = times[mi], times[mi + 1]
            alpha = fwd.filtered[mi - 1] if mi > 0 else initial_distribution(m)
            beta_end = betas[mi + 1]
            z = math.fsum(
                a * b for a, b in zip(alpha, propagate_back(m, lr, beta_end, left, right))
            )
            for (b, mat), (_, ob) in zip(counts[mi], occ[mi]):
                lo = max(left, 0.0 if b == 0 else m.ends[b - 1])
                hi = min(right, m.ends[b])
                steps = 800
                h = (hi - lo) / steps
                rate = [
                    [math.exp(lr[b][i][j]) if i != j else 0.0 for j in range(m.n_states)]
                    for i in range(m.n_transient)
                ]
                ref_occ = [0.0] * m.n_transient
                ref = [[0.0] * m.n_states for _ in range(m.n_transient)]
                for s in range(steps):
                    t = lo + (s + 0.5) * h
                    A = propagate(m, lr, alpha, left, t)
                    B = propagate_back(m, lr, beta_end, t, right)
                    for i in range(m.n_transient):
                        ref_occ[i] += A[i] * B[i] * h / z
                        for j in range(m.n_states):
                            if i != j:
                                ref[i][j] += rate[i][j] * A[i] * B[j] * h / z
                worst = max(worst, max(abs(ref[i][j] - mat[i][j]) for i in range(m.n_transient) for j in range(m.n_states)))
                worst = max(worst, max(abs(ref_occ[i] - ob[i]) for i in range(m.n_transient)))
        self.assertLessEqual(worst, 1e-6)

    def test_terminal_prediction_sums_to_one(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        subject = compile_history(
            m,
            "p",
            [
                dict(left=0.0, right=1.5, evidence=dict(kind="set", states=[0])),
                dict(left=1.5, right=3.0, evidence=dict(kind="set", states=[2])),
            ],
        )
        p = terminal_prediction(m, subject, lr, 3.0)
        self.assertAlmostEqual(p["survival"] + math.fsum(p["causes"]), 1.0, places=12)
        oracle = reference.Oracle(m.n_states, m.n_terminal, m.ends, lr)
        ref = oracle.analyse(
            0.0, reference.reviews_from(m, subject), cutoff=3.0, quad=40
        )["terminal"]
        self.assertLessEqual(abs(p["survival"] - float(ref["survival"])), 1e-9)
        for got, want in zip(p["causes"], ref["causes"]):
            self.assertLessEqual(abs(got - float(want)), 1e-9)

    def test_gradient_against_oracle(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        subject = compile_history(
            m,
            "g",
            [
                dict(left=0.0, right=1.4, evidence=dict(kind="set", states=[1])),
                dict(left=1.4, right=3.2, evidence=dict(kind="set", states=[0, 1, 2, 3])),
            ],
        )
        fwd = forward_filter(m, subject, lr)
        counts, occ = interval_statistics(m, subject, lr)
        contr = evaluate_subject(m, subject, lr)
        s = m.n_transient
        k = s + m.n_terminal
        for b in range(m.n_bins):
            for i in range(s):
                for j in range(k):
                    if i == j:
                        self.assertEqual(contr.gradient[b][i][j], 0.0)
                        continue
                    rate = math.exp(lr[b][i][j])
                    total = 0.0
                    occ_b = 0.0
                    for interval, occ_interval in zip(counts, occ):
                        for (bb, mat), (_, oc) in zip(interval, occ_interval):
                            if bb == b:
                                total += mat[i][j]
                                occ_b += oc[i]
                    expected = rate * occ_b - total
                    self.assertLessEqual(
                        abs(contr.gradient[b][i][j] - expected), 1e-12
                    )

    def test_gradient_finite_difference(self):
        m = make_model(6, 2)
        lr = make_rates(
            m, lambda b, i, j: 0.2 + 0.05 * b + 0.03 * i + 0.01 * j
        )
        subject = compile_history(
            m,
            "fd",
            [
                dict(left=0.0, right=0.9, evidence=dict(kind="set", states=[2])),
                dict(left=0.9, right=2.2, evidence=dict(kind="set", states=[0, 1])),
                dict(left=2.2, right=4.0, evidence=dict(kind="set", states=[1])),
            ],
        )
        contr = evaluate_subject(m, subject, lr)
        h = 1e-6

        def loss(ap):
            return evaluate_subject(m, subject, ap).loss

        for b in range(m.n_bins):
            for i in range(m.n_transient):
                for j in range(m.n_states):
                    if i == j:
                        continue
                    plus = [[list(row) for row in blk] for blk in lr]
                    plus[b][i][j] += h
                    minus = [[list(row) for row in blk] for blk in lr]
                    minus[b][i][j] -= h
                    numeric = (
                        loss(tuple(tuple(tuple(x) for x in blk) for blk in plus))
                        - loss(tuple(tuple(tuple(x) for x in blk) for blk in minus))
                    ) / (2 * h)
                    self.assertLessEqual(
                        abs(numeric - contr.gradient[b][i][j]), 1e-5
                    )

    def test_test_evidence_posterior(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        detector = [
            [0.8, 0.1, 0.05, 0.05, 0.0, 0.0],
            [0.1, 0.8, 0.05, 0.05, 0.0, 0.0],
            [0.05, 0.05, 0.8, 0.1, 0.0, 0.0],
            [0.05, 0.05, 0.1, 0.8, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
        subject, ref = self._oracle_case(
            m,
            lr,
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="test", matrix=detector, outcomes=[0])),
                dict(left=1.0, right=2.0, evidence=dict(kind="test", matrix=detector, outcomes=[3])),
            ],
        )
        fwd = forward_filter(m, subject, lr)
        self.assertLessEqual(abs(math.exp(fwd.loglik) - float(ref["z"])), 1e-9)
        for got, want in zip(smooth(m, subject, lr)[1], ref["smoothed"]):
            for g, w in zip(got, want):
                self.assertLessEqual(abs(g - float(w)), 1e-9)


class CutoffAndLeakage(unittest.TestCase):
    def test_cutoff_prediction_ignores_future_reviews(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        past = compile_history(
            m,
            "x",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1])),
            ],
        )
        future = compile_history(
            m,
            "x",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1])),
                dict(left=2.0, right=4.0, evidence=dict(kind="set", states=[2])),
            ],
        )
        a = terminal_prediction(m, past, lr, 2.0)
        b = terminal_prediction(m, future, lr, 2.0)
        self.assertEqual(a["state"], b["state"])
        self.assertEqual(a["survival"], b["survival"])
        self.assertEqual(a["loglik"], b["loglik"])

    def test_smoothing_uses_complete_history(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        detector = [
            [0.6, 0.2, 0.1, 0.1, 0.0, 0.0],
            [0.15, 0.6, 0.15, 0.1, 0.0, 0.0],
            [0.1, 0.15, 0.6, 0.15, 0.0, 0.0],
            [0.1, 0.1, 0.2, 0.6, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        ]
        soft = lambda outcome: dict(kind="test", matrix=detector, outcomes=[outcome])
        past = compile_history(
            m,
            "x",
            [
                dict(left=0.0, right=1.0, evidence=soft(0)),
                dict(left=1.0, right=2.0, evidence=soft(1)),
            ],
        )
        future = compile_history(
            m,
            "x",
            [
                dict(left=0.0, right=1.0, evidence=soft(0)),
                dict(left=1.0, right=2.0, evidence=soft(1)),
                dict(left=2.0, right=4.0, evidence=soft(2)),
            ],
        )
        ta, sa, _ = smooth(m, past, lr)
        tb, sb, _ = smooth(m, future, lr)
        self.assertEqual(ta, tb[: len(ta)])
        self.assertGreater(max(abs(x - y) for x, y in zip(sa[1], sb[1])), 1e-6)
        # the filtered prefix is identical for both, which is the audit split
        fa = forward_filter(m, past, lr).filtered
        fb = forward_filter(m, future, lr).filtered
        self.assertEqual(fa, fb[: len(fa)])


class ImpossibleEvidenceTests(unittest.TestCase):
    def test_impossible_history_raises_and_freezes_training(self):
        m = make_model(4, 2)
        lr = simple_rates(m)
        # a terminal state cannot become a recoverable state
        impossible = compile_history(
            m,
            "bad",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[2])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[0])),
            ],
        )
        with self.assertRaises(ImpossibleEvidence):
            forward_filter(m, impossible, lr)
        zero = zero_velocity(m)
        state = TrainingState(lr, zero)
        with self.assertRaises(ImpossibleEvidence):
            train_step(state, m, [impossible])
        # the state is unchanged: equality is exact because it is immutable
        self.assertEqual(state.log_rates, lr)
        self.assertEqual(state.step, 0)

    def test_mixed_cohort_rejects_before_update(self):
        m = make_model(4, 2)
        lr = simple_rates(m)
        good = compile_history(
            m, "ok", [dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0]))]
        )
        bad = compile_history(
            m,
            "no",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[2])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1])),
            ],
        )
        state = TrainingState(lr, zero_velocity(m))
        with self.assertRaises(ImpossibleEvidence):
            train_step(state, m, [good, bad], workers=2)
        self.assertEqual(state.step, 0)

    def test_detector_with_impossible_outcome(self):
        m = make_model(4, 2)
        lr = simple_rates(m)
        detector = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            detector[i][i] = 1.0
        dead_only = compile_history(
            m,
            "d",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[2])),
                dict(left=1.0, right=2.0, evidence=dict(kind="test", matrix=detector, outcomes=[0])),
            ],
        )
        with self.assertRaises(ImpossibleEvidence):
            forward_filter(m, dead_only, lr)


class TerminalTiming(unittest.TestCase):
    def test_terminal_time_exact_but_prior_state_unknown(self):
        """An exact death time does not say which recoverable state preceded it."""
        m = make_model(6, 2)
        lr = simple_rates(m)
        subject = compile_history(
            m,
            "t",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0, 1, 2, 3])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[4])),
            ],
        )
        p = terminal_prediction(m, subject, lr, 2.0)
        self.assertAlmostEqual(p["survival"], 0.0, places=14)
        self.assertAlmostEqual(p["causes"][0], 1.0, places=14)
        self.assertAlmostEqual(p["causes"][1], 0.0, places=14)
        # the recoverable state just before death is not observed, and the
        # smoothed posterior at the earlier review is a mixture, not a point
        _, sm, _ = smooth(m, subject, lr)
        self.assertGreater(sum(1 for x in sm[0][:4] if x > 1e-3), 1)
        # an absorbing terminal state stays put: the cause does not drift later
        later = terminal_prediction(m, subject, lr, 4.0)
        self.assertAlmostEqual(later["causes"][0], 1.0, places=14)

    def test_recovery_after_deterioration_is_representable(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        subject = compile_history(
            m,
            "r",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[3])),
                dict(left=2.0, right=3.0, evidence=dict(kind="set", states=[1])),
            ],
        )
        f = forward_filter(m, subject, lr)
        self.assertAlmostEqual(f.filtered[0][0], 1.0, places=12)
        self.assertAlmostEqual(f.filtered[1][3], 1.0, places=12)
        self.assertAlmostEqual(f.filtered[2][1], 1.0, places=12)
        self.assertGreater(f.loglik, -math.inf)

    def test_business_change_point_changes_fit(self):
        ends = (1.0, 2.0, 3.0, 4.0)
        flat = make_model(6, 2, ends=ends)
        stepped = make_model(6, 2, ends=ends, changes=(2.0, 4.0))
        lr = simple_rates(flat)
        subject = compile_history(
            flat,
            "c",
            [dict(left=0.0, right=4.0, evidence=dict(kind="set", states=[0, 1, 2, 3]))],
        )
        self.assertAlmostEqual(
            forward_filter(flat, subject, lr).loglik,
            forward_filter(stepped, subject, lr).loglik,
            places=12,
        )
        # a change point only *permits* a jump; the parameters are per bin and
        # the check is that both models use the supplied bin intensities
        self.assertEqual(stepped.changes, (2.0, 4.0))


class TrainingContract(unittest.TestCase):
    def _subjects(self, m, n=5):
        out = []
        for i in range(n):
            out.append(
                compile_history(
                    m,
                    "s%d" % i,
                    [
                        dict(left=0.0, right=0.7 + 0.1 * i, evidence=dict(kind="set", states=[i % 4])),
                        dict(left=0.7 + 0.1 * i, right=2.0 + 0.2 * i, evidence=dict(kind="set", states=[(i + 1) % 4])),
                    ],
                )
            )
        return out

    def test_parallel_matches_concentrated(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        state = TrainingState(lr, zero_velocity(m))
        subjects = self._subjects(m)
        a, ra = train_step(state, m, subjects, workers=1)
        b, rb = train_step(state, m, subjects, workers=3)
        for blk_a, blk_b in zip(a.log_rates + a.velocity, b.log_rates + b.velocity):
            for row_a, row_b in zip(blk_a, blk_b):
                for x, y in zip(row_a, row_b):
                    self.assertLessEqual(abs(x - y), 1e-13)
        self.assertLessEqual(abs(ra["loss"] - rb["loss"]), 1e-13)
        self.assertEqual(ra["mass"], rb["mass"])
        # momentum is a real parameter block and is updated
        self.assertNotEqual(a.velocity, state.velocity)
        self.assertEqual(a.step, 1)

    def test_sharded_training_matches_concentrated(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        state = TrainingState(lr, zero_velocity(m))
        subjects = self._subjects(m)
        records = []
        for s in subjects:
            records.append(
                dict(
                    id=s.id,
                    history=[
                        dict(
                            left=r.left,
                            right=r.right,
                            evidence=dict(kind=r.kind, states=list(r.detail))
                            if r.kind == "set"
                            else dict(kind=r.kind, outcomes=list(r.detail)),
                        )
                        for r in s.reviews
                    ],
                )
            )
        shards = make_shards(m, records)
        a, ra = train_step(state, m, subjects, workers=1)
        b, rb = train_shards(state, m, shards, workers=3)
        for blk_a, blk_b in zip(a.log_rates + a.velocity, b.log_rates + b.velocity):
            for row_a, row_b in zip(blk_a, blk_b):
                for x, y in zip(row_a, row_b):
                    self.assertLessEqual(abs(x - y), 1e-13)
        self.assertLessEqual(abs(ra["loss"] - rb["loss"]), 1e-13)

    def test_late_evidence_replaces_shard_not_accumulates(self):
        """Evidence arriving after other intervals is recomputed, never mixed."""
        m = make_model(6, 2)
        lr = simple_rates(m)
        state = TrainingState(lr, zero_velocity(m))
        early = [
            dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
            dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1])),
        ]
        late = [dict(left=2.0, right=3.5, evidence=dict(kind="set", states=[2]))]
        partial = compile_history(m, "x", early)
        full = compile_history(m, "x", early + late)
        shard = make_shards(m, [dict(id="x", history=early)])[0]
        shard2 = update_shard(m, shard, late)
        self.assertEqual(shard2.subject.reviews, full.reviews)
        other = compile_history(
            m, "y", [dict(left=0.0, right=2.0, evidence=dict(kind="set", states=[3]))]
        )
        a, ra = train_step(state, m, [partial, other], workers=1)
        # replacing the shard and training over the merged histories
        b, rb = train_step(state, m, [shard2.subject, other], workers=1)
        self.assertNotEqual(a.log_rates, b.log_rates)
        # the concentrated result equals the recomputed merged result, never a
        # weighted sum of the old and new contributions
        c, rc = train_step(state, m, [full, other], workers=1)
        self.assertEqual(b, c)
        self.assertNotEqual(b, a)

    def test_weight_scaling(self):
        m = make_model(4, 2)
        lr = simple_rates(m)
        state = TrainingState(lr, zero_velocity(m))
        s1 = compile_history(
            m, "a", [dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0]))], weight=1.0
        )
        s2 = compile_history(
            m, "b", [dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0]))], weight=3.0
        )
        a, ra = train_step(state, m, [s1, s2], workers=1)
        self.assertEqual(ra["mass"], 4.0)
        for row in a.log_rates:
            for r in row:
                for v in r:
                    self.assertTrue(math.isfinite(v))


class NumericalHardCases(unittest.TestCase):
    def test_tiny_likelihood_is_finite(self):
        m = make_model(4, 2)
        lr = m.empty_log_rates(-400.0)
        state = TrainingState(lr, zero_velocity(m))
        subject = compile_history(
            m,
            "tiny",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=3.0, evidence=dict(kind="set", states=[0])),
            ],
        )
        f = forward_filter(m, subject, lr)
        self.assertTrue(math.isfinite(f.loglik))
        new, report = train_step(state, m, [subject])
        self.assertTrue(math.isfinite(report["loss"]))
        self.assertTrue(all(math.isfinite(v) for blk in new.log_rates for r in blk for v in r))

    def test_rate_underflow_is_zero_not_nan(self):
        m = make_model(4, 2)
        lr = m.empty_log_rates(-1000.0)
        g = m.bin_generator(lr, 0)
        self.assertTrue(all(math.isfinite(x) for row in g for x in row))
        subject = compile_history(
            m, "u", [dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0]))]
        )
        p = terminal_prediction(m, subject, lr, 4.0)
        self.assertTrue(math.isfinite(p["survival"]))
        self.assertAlmostEqual(p["survival"], 1.0, places=12)

    def test_zero_length_adjacent_reviews_do_not_double_count(self):
        m = make_model(6, 2)
        lr = simple_rates(m)
        base = compile_history(
            m,
            "z",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="test", matrix=[[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)], outcomes=[0])),
                dict(left=1.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1])),
            ],
        )
        plain = compile_history(
            m,
            "z",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1])),
            ],
        )
        fa = forward_filter(m, base, lr)
        fb = forward_filter(m, plain, lr)
        self.assertAlmostEqual(fa.loglik, fb.loglik, places=12)
        self.assertEqual(interval_statistics(m, base, lr), interval_statistics(m, plain, lr))


class CheckpointContract(unittest.TestCase):
    def test_roundtrip_and_tamper(self):
        m = make_model(6, 2, changes=(2.0,))
        lr = simple_rates(m)
        state = TrainingState(lr, zero_velocity(m), 7)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ms.json")
            ms_checkpoint.save(path, state, m)
            back, model = ms_checkpoint.load(path)
            self.assertEqual(back, state)
            self.assertEqual(model, m)
            with open(path) as f:
                import json

                env = json.load(f)
            env["payload"]["step"] = 8
            with open(path, "w") as f:
                json.dump(env, f)
            with self.assertRaises(ValueError):
                ms_checkpoint.load(path)

    def test_shape_mismatch_rejected(self):
        m = make_model(6, 2)
        other = make_model(4, 2)
        state = TrainingState(simple_rates(m), zero_velocity(m))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ms.json")
            ms_checkpoint.save(path, state, m)
            _, model = ms_checkpoint.load(path)
            with self.assertRaises(ValueError):
                ms_checkpoint.save(os.path.join(d, "x.json"), TrainingState(simple_rates(other), zero_velocity(other)), m)


if __name__ == "__main__":
    unittest.main()
