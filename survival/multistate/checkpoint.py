"""Crash-safe checkpoint for the multi-state training state.

The checkpoint stores the complete immutable training state (parameters,
momentum, step) together with the time grid and the model shape, wrapped in a
canonical JSON envelope with a SHA-256 digest.  Loading rejects any mismatch
of digest, version, shape or grid, so a stale or corrupted file cannot resume
a training run silently.
"""

import hashlib
import json
import os
import tempfile

from .model import MultiStateModel
from .training import TrainingState


VERSION = 1


def _canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )


def save(path, state, model):
    """Atomically write ``state`` and ``model`` to ``path``."""
    if not isinstance(model, MultiStateModel):
        raise ValueError("model required")
    model.validate_log_rates(state.log_rates)
    payload = dict(
        version=VERSION,
        n_states=model.n_states,
        n_terminal=model.n_terminal,
        ends=list(model.ends),
        changes=list(model.changes),
        log_rates=[[list(row) for row in block] for block in state.log_rates],
        velocity=[[list(row) for row in block] for block in state.velocity],
        step=state.step,
    )
    envelope = dict(payload=payload, sha256=hashlib.sha256(_canonical(payload)).hexdigest())
    folder = os.path.dirname(os.path.abspath(path))
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".multistate-checkpoint-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(envelope, f, allow_nan=False, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load(path):
    """Read and verify a checkpoint; returns ``(state, model)``."""
    with open(path, encoding="utf-8") as f:
        envelope = json.load(f)
    payload = envelope["payload"]
    if hashlib.sha256(_canonical(payload)).hexdigest() != envelope["sha256"]:
        raise ValueError("checkpoint integrity")
    if payload.get("version") != VERSION:
        raise ValueError("checkpoint version")
    model = MultiStateModel(
        payload["n_states"],
        payload["n_terminal"],
        tuple(payload["ends"]),
        tuple(payload["changes"]),
    )
    state = TrainingState(
        tuple(tuple(tuple(float(x) for x in row) for row in block) for block in payload["log_rates"]),
        tuple(tuple(tuple(float(x) for x in row) for row in block) for block in payload["velocity"]),
        payload["step"],
    )
    model.validate_log_rates(state.log_rates)
    return state, model
