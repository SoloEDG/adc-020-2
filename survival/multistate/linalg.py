"""Dense linear algebra for the multi-state model (standard library only).

Matrices are tuples of tuples of floats, row major.  ``expm_pair`` computes
``exp(A t)`` and the integral

    K = integral_0^t exp(A (t-u)) R exp(A u) du

for the *same* ``A`` on both sides, using scaling and squaring of a truncated
Taylor series.  It is used for transition matrices (``R = 0``) and for
expected transition counts (``R`` a rank-one outer product), so a bin needs a
single exponentiation for both purposes.
"""

import math


def zeros(n):
    return tuple((0.0,) * n for _ in range(n))


def identity(n):
    return tuple(tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n))


def mat_mul(a, b):
    """Product of two square matrices."""
    n = len(a)
    out = []
    for i in range(n):
        ai = a[i]
        row = []
        for j in range(n):
            acc = 0.0
            for k in range(n):
                acc += ai[k] * b[k][j]
            row.append(acc)
        out.append(tuple(row))
    return tuple(out)


def mat_add(a, b):
    return tuple(tuple(x + y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def mat_scale(a, s):
    return tuple(tuple(x * s for x in row) for row in a)


def row_mat(v, a):
    n = len(v)
    return tuple(math.fsum(v[k] * a[k][j] for k in range(n)) for j in range(n))


def mat_col(a, v):
    return tuple(math.fsum(x * y for x, y in zip(row, v)) for row in a)


def outer(u, v):
    """``u`` column, ``v`` row."""
    return tuple(tuple(x * y for y in v) for x in u)


def max_abs(a):
    m = 0.0
    for row in a:
        for x in row:
            if abs(x) > m:
                m = abs(x)
    return m


def row_sum_norm(a):
    return max(math.fsum(abs(x) for x in row) for row in a)


def _series(a, r, t, terms):
    """Taylor series for ``exp([[a,r],[0,a]] t)``.  Returns ``(E, K)``.

    With ``C = [[a,r],[0,a]]`` and ``T_k = C^k t^k / k!``, the top-left and
    top-right blocks satisfy

        P_k = P_{k-1} (a t) / k,
        Q_k = (P_{k-1} (r t) + Q_{k-1} (a t)) / k.

    The order matters because ``a`` and ``r`` do not commute.
    """
    n = len(a)
    at = mat_scale(a, t)
    rt = mat_scale(r, t)
    p = identity(n)
    q = zeros(n)
    e = identity(n)
    ksum = zeros(n)
    for k in range(1, terms):
        q = mat_scale(mat_add(mat_mul(p, rt), mat_mul(q, at)), 1.0 / k)
        p = mat_scale(mat_mul(p, at), 1.0 / k)
        e = mat_add(e, p)
        ksum = mat_add(ksum, q)
        if k > 3 and max_abs(p) + max_abs(q) < 1e-20 * max(1.0, max_abs(e)):
            break
    return e, ksum


def expm_pair(a, r, t, terms=20):
    """Return ``(exp(a t), integral_0^t exp(a(t-u)) r exp(a u) du)``."""
    n = len(a)
    if not math.isfinite(t) or t < 0.0:
        raise ValueError("invalid exponent interval")
    if t == 0.0:
        return identity(n), zeros(n)
    norm = (row_sum_norm(a) + row_sum_norm(r)) * t
    if norm == 0.0:
        return identity(n), zeros(n)
    # choose s so that the scaled norm is at most 1/4
    s = 0
    while norm > 0.25:
        norm *= 0.5
        s += 1
    factor = math.ldexp(1.0, -s)
    e, k = _series(a, r, t * factor, terms)
    for _ in range(s):
        k = mat_add(mat_mul(e, k), mat_mul(k, e))
        e = mat_mul(e, e)
    return e, k


def expm(a, t, terms=20):
    return expm_pair(a, zeros(len(a)), t, terms)[0]


def solve(a, b):
    """Solve ``a x = b`` with partial pivoting."""
    n = len(a)
    aug = [list(row) + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-300:
            raise ValueError("singular system")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pv = aug[col][col]
        for r in range(col + 1, n):
            f = aug[r][col] / pv
            if f:
                for c in range(col, n + 1):
                    aug[r][c] -= f * aug[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        acc = aug[i][n]
        for j in range(i + 1, n):
            acc -= aug[i][j] * x[j]
        x[i] = acc / aug[i][i]
    return tuple(x)
