"""Distributed per-interval evaluation and review-stream tests."""

import json
import math
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

from survival.multistate import (  # noqa: E402
    HistoryError,
    ImpossibleEvidence,
    MultiStateModel,
    ReviewCohort,
    ReviewStream,
    compile_history,
    forward_filter,
)
from survival.multistate.distributed import evaluate_distributed, plan_subject  # noqa: E402
from survival.multistate.objective import evaluate_subject  # noqa: E402
from survival.multistate.sharding import make_shards, update_shard  # noqa: E402


def rates(model):
    return tuple(
        tuple(
            tuple(
                0.0 if i == j else math.log(0.18 + 0.04 * i + 0.02 * j + 0.01 * b)
                for j in range(model.n_states)
            )
            for i in range(model.n_transient)
        )
        for b in range(model.n_bins)
    )


def subject(model):
    return compile_history(
        model,
        "x",
        [
            dict(left=0.0, right=1.2, evidence=dict(kind="set", states=[0])),
            dict(left=1.2, right=2.4, evidence=dict(kind="set", states=[0, 1])),
            dict(left=2.4, right=3.9, evidence=dict(kind="set", states=[2])),
        ],
    )


class DistributedIntervals(unittest.TestCase):
    def test_pieces_cover_every_interval_and_bin(self):
        m = MultiStateModel(6, 2, (1.0, 2.0, 3.0, 4.0))
        plan = plan_subject(m, subject(m))
        self.assertEqual(plan.boundaries, (0.0, 1.2, 2.4, 3.9))
        self.assertEqual(
            [(p.interval, p.bin) for p in plan.pieces],
            [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 3)],
        )

    def test_matches_concentrated_in_several_processes(self):
        m = MultiStateModel(6, 2, (1.0, 2.0, 3.0, 4.0))
        lr = rates(m)
        subj = subject(m)
        base = evaluate_subject(m, subj, lr)
        dist = evaluate_distributed(m, subj, lr, workers=3)
        self.assertLessEqual(abs(base.loss - dist["loss"]), 1e-13)
        for blk_a, blk_b in zip(base.gradient, dist["gradient"]):
            for ra, rb in zip(blk_a, blk_b):
                for a, b in zip(ra, rb):
                    self.assertLessEqual(abs(a - b), 1e-13)
        self.assertGreaterEqual(len(dist["pids"]), 2)
        self.assertEqual(dist["intervals"], 3)

    def test_interval_pieces_owned_by_distinct_processes(self):
        """Different review intervals of one subject are held elsewhere."""
        m = MultiStateModel(6, 2, (1.0, 2.0, 3.0, 4.0))
        lr = rates(m)
        dist = evaluate_distributed(m, subject(m), lr, workers=2)
        self.assertGreaterEqual(len(dist["pids"]), 2)
        self.assertEqual(dist["pieces"], 6)

    def test_late_interval_evidence_recomputes_whole_chain(self):
        m = MultiStateModel(6, 2, (1.0, 2.0, 3.0, 4.0))
        lr = rates(m)
        early = [
            dict(left=0.0, right=1.2, evidence=dict(kind="set", states=[0])),
            dict(left=1.2, right=2.4, evidence=dict(kind="set", states=[0, 1])),
        ]
        late = [dict(left=2.4, right=3.9, evidence=dict(kind="set", states=[2]))]
        partial = compile_history(m, "x", early)
        full = compile_history(m, "x", early + late)
        a = evaluate_distributed(m, partial, lr, workers=2)
        b = evaluate_distributed(m, full, lr, workers=2)
        c = evaluate_distributed(m, full, lr, workers=1)
        self.assertGreater(abs(a["loss"] - b["loss"]), 1e-6)
        self.assertLessEqual(abs(b["loss"] - c["loss"]), 1e-13)
        for blk_b, blk_c in zip(b["gradient"], c["gradient"]):
            for rb, rc in zip(blk_b, blk_c):
                for x, y in zip(rb, rc):
                    self.assertLessEqual(abs(x - y), 1e-13)

    def test_impossible_sequence_raises(self):
        m = MultiStateModel(4, 2, (1.0, 2.0, 3.0, 4.0))
        lr = rates(m)
        bad = compile_history(
            m,
            "bad",
            [
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[2])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[0])),
            ],
        )
        with self.assertRaises(ImpossibleEvidence):
            evaluate_distributed(m, bad, lr, workers=2)


class ReviewStreaming(unittest.TestCase):
    def _record(self, sid="a"):
        return dict(
            id=sid,
            history=[
                dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0])),
                dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1])),
            ],
        )

    def test_chunk_safe_utf8(self):
        m = MultiStateModel(4, 2, (1.0, 2.0, 3.0, 4.0))
        raw = (json.dumps(self._record("对象"), ensure_ascii=False) + "\n").encode("utf-8")
        for cut in range(len(raw) + 1):
            cohort = ReviewCohort(m)
            stream = ReviewStream(cohort)
            stream.feed(raw[:cut])
            stream.feed(b"")
            stream.feed(raw[cut:])
            stream.finish()
            self.assertEqual(cohort.snapshot()[0].id, "对象")

    def test_truncated_record_publishes_nothing(self):
        m = MultiStateModel(4, 2, (1.0, 2.0, 3.0, 4.0))
        cohort = ReviewCohort(m)
        stream = ReviewStream(cohort)
        raw = (json.dumps(self._record()) + "\n").encode()
        stream.feed(raw[:-1])
        with self.assertRaises(HistoryError):
            stream.finish()
        self.assertEqual(cohort.snapshot(), ())
        with self.assertRaises(HistoryError):
            stream.feed(raw)

    def test_atomic_conflicting_revision_rejected(self):
        m = MultiStateModel(4, 2, (1.0, 2.0, 3.0, 4.0))
        cohort = ReviewCohort(m)
        cohort.publish([self._record()])
        changed = self._record()
        changed["history"][1]["evidence"] = dict(kind="set", states=[0])
        with self.assertRaises(HistoryError):
            cohort.publish([changed])
        self.assertEqual(len(cohort.snapshot()), 1)
        higher = self._record()
        higher["revision"] = 1
        higher["history"][1]["evidence"] = dict(kind="set", states=[0])
        cohort.publish([higher])
        self.assertEqual(cohort.snapshot()[0].revision, 1)
        stale = self._record()
        with self.assertRaises(HistoryError):
            cohort.publish([stale])

    def test_rejects_nonfinite_and_extra_fields(self):
        m = MultiStateModel(4, 2, (1.0, 2.0, 3.0, 4.0))
        cohort = ReviewCohort(m)
        for bad in (
            dict(id="a", history=[], extra=1),
            dict(id="a", history=[{"left": 0.0, "right": 1.0, "evidence": dict(kind="set", states=[0]), "x": 1}]),
            dict(id="a", history=[{"left": 0.0, "right": float("nan"), "evidence": dict(kind="set", states=[0])}]),
        ):
            with self.assertRaises((HistoryError, ValueError)):
                cohort.publish([bad])

    def test_shard_update_requires_full_recompute(self):
        m = MultiStateModel(4, 2, (1.0, 2.0, 3.0, 4.0))
        shard = make_shards(
            m,
            [
                dict(
                    id="z",
                    history=[dict(left=0.0, right=1.0, evidence=dict(kind="set", states=[0]))],
                )
            ],
        )[0]
        new = update_shard(
            m,
            shard,
            [dict(left=1.0, right=2.0, evidence=dict(kind="set", states=[1]))],
            revision=1,
        )
        self.assertEqual(shard.subject.revision, 0)
        self.assertEqual(len(shard.subject.reviews), 1)
        self.assertEqual(new.subject.revision, 1)
        self.assertEqual(len(new.subject.reviews), 2)


if __name__ == "__main__":
    unittest.main()
