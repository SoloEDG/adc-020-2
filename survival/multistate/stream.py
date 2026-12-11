"""Review-history ingress and per-subject publishing.

Records are UTF-8 NDJSON: ``id``, ``history`` (list of reviews), optional
``weight`` and ``revision``.  A complete record is parsed before anything is
published; a malformed record marks the stream as failed and publishes
nothing, so a partial or impossible history can never enter a cohort.

The cohort owns the published revision of each subject.  Revisions replace
each other atomically; conflicts are rejected.  The cohort never groups the
raw review sequences of different subjects for bulk collection: callers take a
subject at a time from :meth:`ReviewCohort.subjects`, which is exactly the
unit that a worker process needs.
"""

import json
import math

from .model import HistoryError, compile_history


class ReviewStream:
    """Chunk-safe NDJSON ingress for review histories."""

    def __init__(self, cohort, max_record=4 * 1024 * 1024):
        self.cohort = cohort
        self.max_record = int(max_record)
        self._pending = bytearray()
        self.closed = False
        self.failed = False

    def feed(self, block):
        if self.closed or self.failed:
            raise HistoryError("stream unavailable")
        if not isinstance(block, (bytes, bytearray)):
            raise HistoryError("bytes block required")
        count = 0
        try:
            start = 0
            while start < len(block):
                end = block.find(b"\n", start)
                stop = len(block) if end < 0 else end
                if len(self._pending) + stop - start > self.max_record:
                    raise HistoryError("record too long")
                self._pending.extend(block[start:stop])
                start = stop + 1
                if end >= 0:
                    if not self._pending:
                        raise HistoryError("empty record")
                    record = json.loads(
                        self._pending.decode("utf-8"),
                        parse_constant=lambda s: (_ for _ in ()).throw(
                            HistoryError("non-finite JSON constant")
                        ),
                    )
                    if not isinstance(record, dict):
                        raise HistoryError("record object required")
                    self.cohort.publish([record])
                    self._pending.clear()
                    count += 1
            return count
        except Exception:
            self.failed = True
            raise

    def finish(self):
        if self.failed or self.closed:
            raise HistoryError("stream unavailable")
        self.closed = True
        if self._pending:
            raise HistoryError("truncated record: trailing newline required")


class ReviewCohort:
    """Owns the published revision of each subject's compiled history."""

    def __init__(self, model):
        self.model = model
        self._rows = {}

    def publish(self, records):
        model = self.model
        proposed = dict(self._rows)
        for record in records:
            if not isinstance(record, dict):
                raise HistoryError("record object required")
            allowed = {"id", "history", "weight", "revision"}
            if set(record) - allowed:
                raise HistoryError("unsupported record fields")
            try:
                sid = record["id"]
                history = record["history"]
            except KeyError:
                raise HistoryError("record id and history required")
            weight = record.get("weight", 1.0)
            revision = record.get("revision", 0)
            if not isinstance(history, (list, tuple)) or not history:
                raise HistoryError("review history required")
            subject = compile_history(model, sid, history, weight, revision)
            old = proposed.get(sid)
            if old is not None:
                if revision < old.revision:
                    raise HistoryError("stale revision")
                if revision == old.revision and old != subject:
                    raise HistoryError("revision conflict")
            proposed[sid] = subject
        self._rows = proposed

    def snapshot(self):
        return tuple(self._rows[k] for k in sorted(self._rows))

    def subjects(self, keys=None):
        """Yield one compiled subject at a time, in stable order."""
        for k in sorted(self._rows) if keys is None else keys:
            yield self._rows[k]

    def __len__(self):
        return len(self._rows)


def encode_record(subject):
    """Canonical NDJSON line (without newline) for a compiled subject."""
    payload = dict(
        id=subject.id,
        history=[
            dict(
                left=r.left,
                right=r.right,
                evidence=dict(kind=r.kind, states=list(r.detail))
                if r.kind == "set"
                else dict(kind=r.kind, outcomes=list(r.detail)),
            )
            for r in subject.reviews
        ],
        weight=subject.weight,
        revision=subject.revision,
    )
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
