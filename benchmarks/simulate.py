"""Synthetic review-history generator (deterministic, seedable).

Produces review histories whose true latent trajectory follows the model's
Markov chain.  Reviews are converted to evidence under an explicit policy:

* ``set`` reviews confirm that the true state is in a given subset (for the
  simulation we emit the singleton true state, or a superset when the policy
  asks for a coarser confirmation),
* ``test`` reviews emit a detector outcome sampled from a known
  misclassification matrix.

No review history is *collected* centrally: :func:`write_records` writes one
NDJSON record per subject, and the training driver hands individual subjects
to individual worker processes.
"""

import json
import math
import random


def simulate_chain(model, rates, rng, stop):
    """Sample a latent trajectory on ``[0, stop]`` from true intensities.

    ``rates[b][i][j]`` are true intensities (not logs).  Returns the times and
    states of every transition, ending with the state at ``stop``.
    """
    s = model.n_transient
    n = model.n_states
    t = 0.0
    state = rng.randrange(s)
    path = [(0.0, state)]
    while t < stop and state < s:
        b = model.bin_of(t)
        b = min(b, model.n_bins - 1)
        total = sum(rates[min(b, len(rates) - 1)][state])
        if total <= 0.0:
            break
        dt = rng.expovariate(total)
        nxt = t + dt
        if nxt >= stop:
            t = stop
            break
        u = rng.random() * total
        acc = 0.0
        dest = None
        for j, r in enumerate(rates[min(b, len(rates) - 1)][state]):
            if j == state:
                continue
            acc += r
            if u <= acc:
                dest = j
                break
        if dest is None:
            break
        t = nxt
        state = dest
        path.append((t, state))
    return path


def state_at(path, t):
    state = path[0][1]
    for when, s in path:
        if when <= t:
            state = s
        else:
            break
    return state


def make_subject(
    model,
    true_rates,
    rng,
    n_reviews,
    test_matrix=None,
    coarse=None,
    settle=0.0,
):
    """Simulate one subject's review history.

    ``n_reviews`` reviews are laid out on an irregular grid over the full time
    window; ``settle`` is a minimum gap.  ``test_matrix`` enables detector
    evidence at every other review; ``coarse`` names a state group that is
    confirmed together, modelling an imperfect but deterministic panel.

    A review whose right endpoint is at or after the terminal transition
    confirms the terminal state, exactly as a real follow-up would.  A review
    at or before the terminal transition confirms a recoverable state or a set
    of them.
    """
    stop = model.ends[-1]
    path = simulate_chain(model, true_rates, rng, stop)
    terminal_at = None
    for when, st in path:
        if st >= model.n_transient:
            terminal_at = when
            break
    # review times: sorted, strictly inside (0, stop]
    cuts = sorted(rng.uniform(settle + 1e-9, stop - 1e-9) for _ in range(n_reviews))
    times = []
    for t in cuts:
        if not times or t - times[-1] > 1e-9:
            times.append(t)
        else:
            times.append(min(stop - 1e-9, times[-1] + 1e-6))
    times = sorted(set(times))
    reviews = []
    prev = 0.0
    for k, t in enumerate(times):
        st = state_at(path, t)
        kind = "test" if (test_matrix is not None and k % 2 == 1) else "set"
        if kind == "test":
            row = test_matrix[st]
            u = rng.random()
            acc = 0.0
            outcome = len(row) - 1
            for j, prob in enumerate(row):
                acc += prob
                if u <= acc:
                    outcome = j
                    break
            reviews.append(dict(left=prev, right=t, evidence=dict(kind="test", matrix=test_matrix, outcomes=[outcome])))
        else:
            if st < model.n_transient and coarse is not None:
                states = list(coarse.get(st, [st]))
            else:
                states = [st]
            reviews.append(dict(left=prev, right=t, evidence=dict(kind="set", states=states)))
        prev = t
    return dict(id=None, history=reviews)


def make_cohort(model, true_rates, seed, n_subjects, n_reviews, test_matrix=None, coarse=None):
    rng = random.Random(seed)
    out = []
    for i in range(n_subjects):
        rec = make_subject(model, true_rates, rng, n_reviews, test_matrix, coarse)
        rec["id"] = "s%05d" % i
        rec["weight"] = 1.0
        rec["revision"] = 0
        out.append(rec)
    return out


def write_records(path, records):
    """Write one NDJSON line per subject, complete records only."""
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
            f.write("\n")
