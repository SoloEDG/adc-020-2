"""Independent high-precision oracle for the multi-state model.

Shares no code with :mod:`survival.multistate`.  Everything is done in
50-digit :class:`decimal.Decimal` arithmetic:

* matrix exponential by scaling-and-squaring of a Taylor series,
* posterior propagation bin by bin using those exact per-bin matrices,
* expected transition counts by composite Simpson quadrature of
  ``rate_ij * A_i(t) * B_j(t)`` on a fine grid,

which is a genuinely different algorithm from the production
block-exponential integral.  It is slow and only used by the tests.
"""

import decimal
from decimal import Decimal as D

decimal.getcontext().prec = 50

ZERO = D(0)
ONE = D(1)


def identity(n):
    return tuple(tuple(ONE if i == j else ZERO for j in range(n)) for i in range(n))


def mm(a, b):
    n = len(a)
    m = len(b[0])
    return tuple(
        tuple(sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(m))
        for i in range(n)
    )


def mscale(a, s):
    return tuple(tuple(x * s for x in row) for row in a)


def madd(a, b):
    return tuple(tuple(x + y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def expm(a, t):
    n = len(a)
    norm = max(sum(abs(x) for x in row) for row in a) * abs(t)
    s = 0
    while norm > D("0.25"):
        norm /= 2
        s += 1
    at = mscale(a, t / (D(2) ** s))
    p = identity(n)
    acc = identity(n)
    for k in range(1, 90):
        p = mscale(mm(p, at), ONE / D(k))
        acc = madd(acc, p)
        if max(max(abs(x) for x in row) for row in p) < D("1e-40"):
            break
    for _ in range(s):
        acc = mm(acc, acc)
    return acc


def generator(log_rates, b, n_transient, n_terminal):
    n = n_transient + n_terminal
    q = [[ZERO] * n for _ in range(n)]
    for i in range(n_transient):
        total = ZERO
        for j in range(n):
            if i == j:
                continue
            q[i][j] = D(str(log_rates[b][i][j])).exp()
            total += q[i][j]
        q[i][i] = -total
    return tuple(tuple(r) for r in q)


def rates(log_rates, b, n_transient, n_terminal):
    n = n_transient + n_terminal
    return tuple(
        tuple(ZERO if i == j else D(str(log_rates[b][i][j])).exp() for j in range(n))
        for i in range(n_transient)
    )


class Oracle:
    def __init__(self, n_states, n_terminal, ends, log_rates):
        self.n = n_states
        self.t = n_terminal
        self.s = n_states - n_terminal
        self.ends = tuple(D(str(x)) for x in ends)
        self.log_rates = log_rates

    def _gen(self, b):
        return generator(self.log_rates, b, self.s, self.t)

    def _rates(self, b):
        return rates(self.log_rates, b, self.s, self.t)

    def _bins(self, left, right):
        out = []
        for b, hi in enumerate(self.ends):
            lo = ZERO if b == 0 else self.ends[b - 1]
            a = max(left, lo)
            c = min(right, hi)
            if c > a:
                out.append((b, a, c))
        return out

    def advance(self, row, left, right):
        r = tuple(row)
        for b, a, c in self._bins(left, right):
            e = expm(self._gen(b), c - a)
            r = tuple(sum(r[i] * e[i][j] for i in range(self.n)) for j in range(self.n))
        return r

    def retreat(self, col, left, right):
        cvec = tuple(col)
        for b, a, c in reversed(self._bins(left, right)):
            e = expm(self._gen(b), c - a)
            cvec = tuple(sum(e[i][j] * cvec[j] for j in range(self.n)) for i in range(self.n))
        return cvec

    # -- review processing ---------------------------------------------
    @staticmethod
    def _lik(review):
        return tuple(D(str(x)) for x in review)

    def _forward(self, start, times, liks):
        row = tuple(D(1) / D(self.s) if i < self.s else ZERO for i in range(self.n))
        fwd = []
        z = ONE
        prev = D(str(start))
        for t, lik in zip(times, liks):
            if t > prev:
                row = self.advance(row, prev, t)
            row = tuple(row[i] * lik[i] for i in range(self.n))
            s = sum(row)
            if s == 0:
                raise ZeroDivisionError("impossible evidence")
            z *= s
            row = tuple(x / s for x in row)
            fwd.append(row)
            prev = t
        return fwd, z

    def _backward(self, times, liks):
        """Return (after, strict) backward messages.

        ``after[m]`` includes the evidence at ``times[m]``; ``strict[m]``
        contains only later evidence and is what the smoother multiplies with
        the filtered posterior (which already includes evidence at ``m``).
        """
        cur = tuple(ONE for _ in range(self.n))
        after = [None] * len(times)
        strict = [None] * len(times)
        for m in range(len(times) - 1, -1, -1):
            strict[m] = cur
            cur = tuple(cur[i] * liks[m][i] for i in range(self.n))
            after[m] = cur
            if m > 0:
                cur = self.retreat(cur, times[m - 1], times[m])
        return after, strict

    def loglik(self, start, reviews):
        """Just the negative log evidence probability (training objective)."""
        times = [D(str(t)) for t, _ in reviews]
        liks = [self._lik(l) for _, l in reviews]
        _, z = self._forward(start, times, liks)
        return -z.ln()

    def analyse(self, start, reviews, cutoff=None, quad=240):
        """``reviews``: list of ``(time, likelihood-tuple)`` already merged."""
        times = [D(str(t)) for t, _ in reviews]
        liks = [self._lik(l) for _, l in reviews]
        fwd, z = self._forward(start, times, liks)
        betas, strict = self._backward(times, liks)
        smoothed = []
        for m in range(len(times)):
            v = tuple(fwd[m][i] * strict[m][i] for i in range(self.n))
            s = sum(v)
            smoothed.append(tuple(x / s for x in v))
        out = dict(
            z=z,
            times=times,
            filtered=tuple(fwd),
            smoothed=tuple(smoothed),
            counts=self._counts(start, times, liks, fwd, betas, quad),
        )
        if cutoff is not None:
            out["terminal"] = self._terminal(start, times, liks, cutoff)
        return out

    def _counts(self, start, times, liks, fwd, betas, quad):
        bounds = [D(str(start))] + list(times)
        n = self.n
        prior = tuple(D(1) / D(self.s) if i < self.s else ZERO for i in range(n))
        intervals = []
        for m in range(1, len(bounds)):
            left, right = bounds[m - 1], bounds[m]
            alpha = fwd[m - 2] if m >= 2 else prior
            beta = betas[m - 1]
            z = sum(alpha[i] * self.retreat(beta, left, right)[i] for i in range(n))
            per_bin = []
            for b, a, c in self._bins(left, right):
                aa = self.advance(alpha, left, a) if a > left else alpha
                bb = self.retreat(beta, c, right) if c < right else beta
                counts, occ = self._simpson(b, aa, bb, a, c, quad)
                per_bin.append(
                    (
                        b,
                        [[counts[i][j] / z for j in range(n)] for i in range(self.s)],
                        [occ[i] / z for i in range(self.s)],
                    )
                )
            intervals.append(tuple(per_bin))
        return tuple(intervals)

    def _simpson(self, b, alpha, beta, a, c, steps):
        n = self.n
        h = (c - a) / D(steps)
        q = self._gen(b)
        rt = self._rates(b)
        # node messages, computed by exact bin-wise propagation from a and c
        alphas = [None] * (steps + 1)
        row = tuple(alpha)
        for k in range(steps):
            e = expm(q, h)
            row = tuple(sum(row[i] * e[i][j] for i in range(n)) for j in range(n))
            alphas[k + 1] = row
        alphas[0] = tuple(alpha)
        betas = [None] * (steps + 1)
        col = tuple(beta)
        for k in range(steps, 0, -1):
            e = expm(q, h)
            col = tuple(sum(e[i][j] * col[j] for j in range(n)) for i in range(n))
            betas[k - 1] = col
        betas[steps] = tuple(beta)
        counts = [[ZERO] * n for _ in range(self.s)]
        occ = [ZERO] * self.s
        for k in range(steps + 1):
            if k == 0 or k == steps:
                w = ONE
            elif k % 2:
                w = D(4)
            else:
                w = D(2)
            scale = w * h / D(3)
            A = alphas[k]
            B = betas[k]
            for i in range(self.s):
                occ[i] += scale * A[i] * B[i]
                for j in range(n):
                    if i != j:
                        counts[i][j] += scale * rt[i][j] * A[i] * B[j]
        return counts, occ

    def _terminal(self, start, times, liks, cutoff):
        cutoff = D(str(cutoff))
        row = tuple(D(1) / D(self.s) if i < self.s else ZERO for i in range(self.n))
        prev = D(str(start))
        for t, lik in zip(times, liks):
            if t > cutoff:
                break
            if t > prev:
                row = self.advance(row, prev, t)
            row = tuple(row[i] * lik[i] for i in range(self.n))
            s = sum(row)
            row = tuple(x / s for x in row)
            prev = t
        if prev < cutoff:
            row = self.advance(row, prev, cutoff)
            s = sum(row)
            row = tuple(x / s for x in row)
        return dict(survival=sum(row[i] for i in range(self.s)), causes=tuple(row[i] for i in range(self.s, self.n)), state=row)


def reviews_from(model, subject):
    """Convert a production subject into oracle ``(time, likelihood)`` pairs."""
    return [(t, tuple(lik)) for t, lik in subject.checkpoints()]
