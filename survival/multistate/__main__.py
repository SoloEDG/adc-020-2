"""Command line driver for the multi-state review-history model.

Usage::

    python -m survival.multistate data.jsonl --states 6 --terminal 2 \
        --ends 1,2,4,8 --changes 4 --steps 3 --workers 2 \
        --cutoff 6 --checkpoint /tmp/model.json --out /tmp/report.json

The input is NDJSON, one subject per line::

    {"id": "...", "weight": 1.0, "revision": 0, "history": [
        {"left": 0.0, "right": 1.5, "evidence": {"kind": "set", "states": [0, 1]}},
        {"left": 1.5, "right": 3.0, "evidence": {"kind": "test",
         "matrix": [[...], ...], "outcomes": [0]}}
    ]}

The report contains the training loss history, per-review true-state
posteriors (filtered and smoothed, reported separately), expected transition
counts per bin, and the terminal-cause prediction at the cutoff.  Nothing
after the cutoff is used by the prediction.
"""

import argparse
import json
import math
import sys

from .checkpoint import load, save
from .model import HistoryError, MultiStateModel
from .training import TrainingState, train_step
from .prediction import terminal_prediction
from .forward import forward_filter, smooth
from .counts import expected_by_bin
from .stream import ReviewCohort, ReviewStream


def _parse_floats(text):
    return tuple(float(x) for x in text.split(",") if x.strip())


def build_model(args):
    return MultiStateModel(
        args.states, args.terminal, _parse_floats(args.ends), _parse_floats(args.changes) if args.changes else ()
    )


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m survival.multistate")
    p.add_argument("input")
    p.add_argument("--states", type=int, default=6)
    p.add_argument("--terminal", type=int, default=2)
    p.add_argument("--ends", default="1,2,4,8")
    p.add_argument("--changes", default="")
    p.add_argument("--init", type=float, default=-2.0)
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.8)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cutoff", type=float, default=None)
    p.add_argument("--checkpoint")
    p.add_argument("--out")
    args = p.parse_args(argv)

    model = build_model(args)
    cohort = ReviewCohort(model)
    stream = ReviewStream(cohort)
    with open(args.input, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            stream.feed(block)
    stream.finish()
    subjects = cohort.snapshot()
    if not subjects:
        raise SystemExit("no complete subjects in input")

    state = TrainingState(
        model.empty_log_rates(args.init),
        tuple(
            tuple(tuple(0.0 for _ in row) for row in block) for block in model.empty_log_rates(0.0)
        ),
    )
    if args.checkpoint:
        try:
            state, restored_model = load(args.checkpoint)
            if restored_model != model:
                raise SystemExit("checkpoint model does not match the requested model")
        except FileNotFoundError:
            pass

    history = []
    for _ in range(args.steps):
        state, report = train_step(
            state, model, subjects, workers=args.workers, lr=args.lr, momentum=args.momentum
        )
        history.append(report)

    cutoff = args.cutoff if args.cutoff is not None else model.ends[-1]
    reviews = []
    counts = []
    predictions = []
    for s in subjects:
        fwd = forward_filter(model, s, state.log_rates, cutoff)
        _, smoothed, _ = smooth(model, s, state.log_rates, cutoff)
        reviews.append(
            dict(
                id=s.id,
                times=list(fwd.times),
                filtered=[list(x) for x in fwd.filtered],
                smoothed=[list(x) for x in smoothed],
                loglik=fwd.loglik,
            )
        )
        by_bin = expected_by_bin(model, s, state.log_rates, cutoff)
        counts.append(
            dict(
                id=s.id,
                bins=[
                    dict(index=b, transitions=[list(r) for r in mat], occupancy=list(occ))
                    for b, (mat, occ) in enumerate(by_bin)
                ],
            )
        )
        pred = terminal_prediction(model, s, state.log_rates, cutoff)
        predictions.append(
            dict(
                id=s.id,
                cutoff=pred["cutoff"],
                survival=pred["survival"],
                causes=list(pred["causes"]),
            )
        )

    report = dict(
        model=dict(
            states=model.n_states,
            terminal=model.n_terminal,
            ends=list(model.ends),
            changes=list(model.changes),
        ),
        training=history,
        subjects=len(subjects),
        reviews=reviews,
        counts=counts,
        predictions=predictions,
        cutoff=cutoff,
    )
    text = json.dumps(report, allow_nan=False, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")
    else:
        sys.stdout.write(text)
        sys.stdout.write("\n")
    if args.checkpoint:
        save(args.checkpoint, state, model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
