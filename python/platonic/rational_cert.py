"""Exact-rational and integer-scaled certificate bridge for Platonic Neuralese.

Matches the Lean 4.34.1 definitions in:
  - ``Platonic.Types`` (``Vec``, ``Mat``, ``dot``, ``normSq``, ``transpose``, ``matVec``, ``matMul``)
  - ``Platonic.StiefelCert`` (``frobNormSq``, ``ScaledStiefelDefectSq``, ``AlignmentResidualSq``,
    ``transported_halfspace_safe``)
  - ``Platonic.Bisimulation`` (``intAbs``, ``l1Norm``, ``geomSum``)
  - ``Platonic.NullSpaceStego`` (``ResidualVec``, ``NullResidualSq``, ``latentRouterCert``)

Uses Python stdlib only (``fractions.Fraction``, ``math``, ``json``, ``os``, ``pathlib``) with zero
float pre-shift or rounding optimism.
"""
from __future__ import annotations

from fractions import Fraction
import json
import math
import os
import pathlib
from typing import Any, Sequence, Union

DEFAULT_SCALE: int = 10000

ScalarInput = Union[int, float, str, Fraction]


def assert_clean_bytecode(root_dir: str | pathlib.Path) -> None:
    """Reject any ``.pyc`` file (case-insensitive) or symlinked ``__pycache__`` under ``root_dir``.

    The top-level ``.git``, ``.venv``, ``.lake`` and ``.pytest_cache`` directories are not read, as in
    the checks under ``tools/``: a virtual environment holds bytecode as soon as its interpreter runs.
    """
    base = pathlib.Path(root_dir)
    if not base.exists():
        return
    prune_top = {".git", ".venv", ".lake", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(base, followlinks=True):
        cur = pathlib.Path(dirpath)
        if cur == base:
            dirnames[:] = [d for d in dirnames if d not in prune_top]
        for dname in dirnames:
            dpath = cur / dname
            if dname.lower() == "__pycache__" and dpath.is_symlink():
                raise ValueError(f"ERR_SYMLINK_PYCACHE: {dpath}")
        for fname in filenames:
            fpath = cur / fname
            if fpath.suffix.lower() == ".pyc":
                raise ValueError(f"ERR_BYTECODE_POLLUTION: {fpath}")


def require_int(val: Any, name: str = "value") -> int:
    """Validate that ``val`` is an exact Python ``int`` (explicitly rejecting ``bool``)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"ERR_INVALID_INT: {name} must be exact int, got {type(val).__name__}")
    return val


def require_vec(vec: Sequence[Any], name: str = "vec", expected_dim: int | None = None) -> list[int]:
    """Validate a 1-D integer vector."""
    if isinstance(vec, (str, bytes)) or not isinstance(vec, Sequence):
        raise ValueError(f"ERR_INVALID_VEC: {name} must be a sequence of ints")
    out = [require_int(x, f"{name}[{i}]") for i, x in enumerate(vec)]
    if expected_dim is not None and len(out) != expected_dim:
        raise ValueError(
            f"ERR_DIM_MISMATCH: {name} has length {len(out)}, expected {expected_dim}"
        )
    return out


def require_mat(
    mat: Sequence[Sequence[Any]],
    name: str = "mat",
    expected_rows: int | None = None,
    expected_cols: int | None = None,
) -> list[list[int]]:
    """Validate a rectangular 2-D integer matrix."""
    if isinstance(mat, (str, bytes)) or not isinstance(mat, Sequence):
        raise ValueError(f"ERR_INVALID_MAT: {name} must be a 2D sequence of ints")
    rows_raw = list(mat)
    if expected_rows is not None and len(rows_raw) != expected_rows:
        raise ValueError(
            f"ERR_DIM_MISMATCH: {name} has {len(rows_raw)} rows, expected {expected_rows}"
        )
    if not rows_raw:
        if expected_cols not in (None, 0):
            raise ValueError(f"ERR_DIM_MISMATCH: empty {name} cannot have {expected_cols} cols")
        return []
    first_row = require_vec(rows_raw[0], f"{name}[0]", expected_dim=expected_cols)
    ncols = len(first_row)
    out = [first_row]
    for r_idx in range(1, len(rows_raw)):
        out.append(require_vec(rows_raw[r_idx], f"{name}[{r_idx}]", expected_dim=ncols))
    return out


def to_exact_fraction(val: ScalarInput, name: str = "value") -> Fraction:
    """Convert an int, float, ``Fraction`` or numeric string to the exact ``Fraction``.

    A float is taken at its exact binary value; it is not scaled or rounded first.
    """
    if isinstance(val, bool):
        raise ValueError(f"ERR_BOOL_AS_NUMERIC: {name} cannot be bool")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"ERR_NONFINITE_FLOAT: {name} is not finite ({val!r})")
        return Fraction(val)
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "-infinity"}:
            raise ValueError(f"ERR_INVALID_RATIONAL_STR: {name}={val!r}")
        try:
            return Fraction(s)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"ERR_INVALID_RATIONAL_STR: {name}={val!r}") from exc
    raise ValueError(f"ERR_UNSUPPORTED_NUMERIC: {name} has type {type(val).__name__}")


def ceil_fraction(q: Fraction) -> int:
    """Exact integer ceiling of a ``Fraction``."""
    if not isinstance(q, Fraction):
        raise ValueError("ERR_EXPECTED_FRACTION")
    return -((-q.numerator) // q.denominator)


def round_fraction_nearest(q: Fraction) -> int:
    """Exact deterministic round-half-to-even on a ``Fraction`` (stdlib ``round(Fraction)``)."""
    if not isinstance(q, Fraction):
        raise ValueError("ERR_EXPECTED_FRACTION")
    return int(round(q))


def scale_scalar_nearest(val: ScalarInput, scale: int = DEFAULT_SCALE, name: str = "value") -> int:
    """Scale scalar by ``scale`` in exact ``Fraction`` arithmetic and round to nearest integer."""
    s = require_int(scale, "scale")
    if s <= 0:
        raise ValueError(f"ERR_NONPOSITIVE_SCALE: scale={s}")
    q = Fraction(s) * to_exact_fraction(val, name=name)
    return round_fraction_nearest(q)


def scale_vector(
    vec: Sequence[ScalarInput], scale: int = DEFAULT_SCALE, name: str = "vec"
) -> list[int]:
    """Scale a 1-D vector of floats/rationals to exact integers at factor ``scale``."""
    s = require_int(scale, "scale")
    if s <= 0:
        raise ValueError(f"ERR_NONPOSITIVE_SCALE: scale={s}")
    if isinstance(vec, (str, bytes)) or not isinstance(vec, Sequence):
        raise ValueError(f"ERR_INVALID_VEC: {name} must be a sequence")
    return [scale_scalar_nearest(x, scale=s, name=f"{name}[{i}]") for i, x in enumerate(vec)]


def scale_matrix(
    mat: Sequence[Sequence[ScalarInput]], scale: int = DEFAULT_SCALE, name: str = "mat"
) -> list[list[int]]:
    """Scale a rectangular 2-D matrix of floats/rationals to exact integers at factor ``scale``."""
    s = require_int(scale, "scale")
    if s <= 0:
        raise ValueError(f"ERR_NONPOSITIVE_SCALE: scale={s}")
    if isinstance(mat, (str, bytes)) or not isinstance(mat, Sequence):
        raise ValueError(f"ERR_INVALID_MAT: {name} must be a 2D sequence")
    rows_raw = list(mat)
    if not rows_raw:
        raise ValueError(f"ERR_EMPTY_MAT: {name} must be non-empty")
    first = scale_vector(rows_raw[0], scale=s, name=f"{name}[0]")
    ncols = len(first)
    if ncols == 0:
        raise ValueError(f"ERR_EMPTY_MAT: {name} must have >= 1 column")
    out = [first]
    for r_idx in range(1, len(rows_raw)):
        row_scaled = scale_vector(rows_raw[r_idx], scale=s, name=f"{name}[{r_idx}]")
        if len(row_scaled) != ncols:
            raise ValueError(
                f"ERR_RAGGED_MAT: {name}[{r_idx}] has {len(row_scaled)} cols, expected {ncols}"
            )
        out.append(row_scaled)
    return out


def scale_threshold_conservative(
    tau: ScalarInput, scale: int = DEFAULT_SCALE, power: int = 3
) -> int:
    """Lift halfspace threshold ``tau`` to the integer ``ceil(scale**power * Fraction(tau))``.

    When ``P_int ~ S*P``, ``z1_int ~ S*z1``, and ``h_int ~ S*h``, the inner product
    ``dot(h_int, P_int^T z1_int)`` has scale ``S^3``. The product ``S^3 * Fraction(tau)`` is
    formed in exact rational arithmetic and rounded up, so the integer threshold is at least
    ``S^3 * tau``: rounding can make the lifted halfspace test stricter, not looser.
    """
    s = require_int(scale, "scale")
    p = require_int(power, "power")
    if s <= 0:
        raise ValueError(f"ERR_NONPOSITIVE_SCALE: scale={s}")
    if p < 0:
        raise ValueError(f"ERR_NEGATIVE_POWER: power={p}")
    q = (Fraction(s) ** p) * to_exact_fraction(tau, name="tau")
    return ceil_fraction(q)


# ---------------------------------------------------------------------------
# Exact integer linear algebra matching Platonic/Types.lean
# ---------------------------------------------------------------------------


def zeroVec(d: int) -> list[int]:
    dim = require_int(d, "d")
    if dim < 0:
        raise ValueError(f"ERR_NEGATIVE_DIM: d={dim}")
    return [0] * dim


def onesVec(d: int) -> list[int]:
    dim = require_int(d, "d")
    if dim < 0:
        raise ValueError(f"ERR_NEGATIVE_DIM: d={dim}")
    return [1] * dim


def vecAdd(u: Sequence[int], v: Sequence[int]) -> list[int]:
    uu = require_vec(u, "u")
    vv = require_vec(v, "v", expected_dim=len(uu))
    return [uu[i] + vv[i] for i in range(len(uu))]


def vecSub(u: Sequence[int], v: Sequence[int]) -> list[int]:
    uu = require_vec(u, "u")
    vv = require_vec(v, "v", expected_dim=len(uu))
    return [uu[i] - vv[i] for i in range(len(uu))]


def vecScale(c: int, u: Sequence[int]) -> list[int]:
    cc = require_int(c, "c")
    uu = require_vec(u, "u")
    return [cc * x for x in uu]


def dot(u: Sequence[int], v: Sequence[int]) -> int:
    uu = require_vec(u, "u")
    vv = require_vec(v, "v", expected_dim=len(uu))
    acc = 0
    for i in range(len(uu)):
        acc += uu[i] * vv[i]
    return acc


def normSq(u: Sequence[int]) -> int:
    uu = require_vec(u, "u")
    return dot(uu, uu)


def intAbs(x: int) -> int:
    xx = require_int(x, "x")
    return xx if 0 <= xx else -xx


def l1Norm(u: Sequence[int]) -> int:
    uu = require_vec(u, "u")
    return sum(intAbs(x) for x in uu)


def geomSum(L: int, t: int) -> int:
    lip = require_int(L, "L")
    steps = require_int(t, "t")
    if steps < 0:
        raise ValueError(f"ERR_NEGATIVE_STEPS: t={steps}")
    acc = 0
    for _ in range(steps):
        acc = 1 + lip * acc
    return acc


def transpose(A: Sequence[Sequence[int]], num_cols: int | None = None) -> list[list[int]]:
    mat = require_mat(A, "A")
    m = len(mat)
    if m == 0:
        n = 0 if num_cols is None else require_int(num_cols, "num_cols")
        if n < 0:
            raise ValueError(f"ERR_NEGATIVE_DIM: num_cols={n}")
        return [[] for _ in range(n)]
    n = len(mat[0])
    if num_cols is not None and n != num_cols:
        raise ValueError(f"ERR_DIM_MISMATCH: transpose num_cols={num_cols}, got {n}")
    return [[mat[i][j] for i in range(m)] for j in range(n)]


def matVec(A: Sequence[Sequence[int]], x: Sequence[int]) -> list[int]:
    mat = require_mat(A, "A")
    xx = require_vec(x, "x")
    if not mat:
        return []
    if len(mat[0]) != len(xx):
        raise ValueError(
            f"ERR_DIM_MISMATCH: A cols ({len(mat[0])}) != x dim ({len(xx)})"
        )
    return [dot(row, xx) for row in mat]


def matMul(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> list[list[int]]:
    ma = require_mat(A, "A")
    mb = require_mat(B, "B")
    if not ma:
        return []
    k = len(ma[0])
    if len(mb) != k:
        raise ValueError(f"ERR_DIM_MISMATCH: A cols ({k}) != B rows ({len(mb)})")
    n = len(mb[0]) if mb else 0
    out: list[list[int]] = []
    for i in range(len(ma)):
        row: list[int] = []
        for j in range(n):
            s = 0
            for r in range(k):
                s += ma[i][r] * mb[r][j]
            row.append(s)
        out.append(row)
    return out


def matSub(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> list[list[int]]:
    ma = require_mat(A, "A")
    mb = require_mat(B, "B", expected_rows=len(ma), expected_cols=(len(ma[0]) if ma else 0))
    return [[ma[i][j] - mb[i][j] for j in range(len(ma[i]))] for i in range(len(ma))]


def matScale(c: int, A: Sequence[Sequence[int]]) -> list[list[int]]:
    cc = require_int(c, "c")
    ma = require_mat(A, "A")
    return [[cc * val for val in row] for row in ma]


def eye(d: int) -> list[list[int]]:
    dim = require_int(d, "d")
    if dim < 0:
        raise ValueError(f"ERR_NEGATIVE_DIM: d={dim}")
    return [[1 if i == j else 0 for j in range(dim)] for i in range(dim)]


# ---------------------------------------------------------------------------
# Stiefel alignment & Cauchy-Schwarz halfspace transport (Platonic/StiefelCert.lean)
# ---------------------------------------------------------------------------


def frobNormSq(A: Sequence[Sequence[int]]) -> int:
    ma = require_mat(A, "A")
    acc = 0
    for row in ma:
        for val in row:
            acc += val * val
    return acc


def ScaledStiefelDefectSq(s: int, P: Sequence[Sequence[int]]) -> int:
    """Compute ``|| P^T P - s^2 I_k ||_F^2`` in exact integers."""
    ss = require_int(s, "s")
    mp = require_mat(P, "P")
    if not mp or not mp[0]:
        raise ValueError("ERR_EMPTY_MAT: P must have >= 1 row and >= 1 col")
    k = len(mp[0])
    gram = matMul(transpose(mp), mp)
    target = matScale(ss * ss, eye(k))
    return frobNormSq(matSub(gram, target))


def AlignmentResidualSq(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1: Sequence[int],
    z2: Sequence[int],
) -> int:
    """Compute ``|| P^T z1 - Q^T z2 ||_2^2`` in exact integers."""
    mp = require_mat(P, "P")
    mq = require_mat(Q, "Q")
    if not mp or not mq:
        raise ValueError("ERR_EMPTY_MAT: P and Q must be non-empty")
    k = len(mp[0])
    if len(mq[0]) != k:
        raise ValueError(f"ERR_DIM_MISMATCH: P cols ({k}) != Q cols ({len(mq[0])})")
    zz1 = require_vec(z1, "z1", expected_dim=len(mp))
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))
    u1 = matVec(transpose(mp), zz1)
    u2 = matVec(transpose(mq), zz2)
    return normSq(vecSub(u1, u2))


def halfspace_margin(
    P: Sequence[Sequence[int]],
    z1: Sequence[int],
    h: Sequence[int],
    tau: int,
) -> int:
    """Compute source halfspace margin ``m = dot(h, P^T z1) - tau``."""
    mp = require_mat(P, "P")
    if not mp:
        raise ValueError("ERR_EMPTY_MAT: P must be non-empty")
    k = len(mp[0])
    zz1 = require_vec(z1, "z1", expected_dim=len(mp))
    hh = require_vec(h, "h", expected_dim=k)
    tt = require_int(tau, "tau")
    u1 = matVec(transpose(mp), zz1)
    return dot(hh, u1) - tt


def target_halfspace_value(
    Q: Sequence[Sequence[int]],
    z2: Sequence[int],
    h: Sequence[int],
) -> int:
    """Compute transported target halfspace evaluation ``dot(h, Q^T z2)``."""
    mq = require_mat(Q, "Q")
    if not mq:
        raise ValueError("ERR_EMPTY_MAT: Q must be non-empty")
    k = len(mq[0])
    zz2 = require_vec(z2, "z2", expected_dim=len(mq))
    hh = require_vec(h, "h", expected_dim=k)
    return dot(hh, matVec(transpose(mq), zz2))


def cauchy_schwarz_halfspace_cert(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    z1: Sequence[int],
    z2: Sequence[int],
    h: Sequence[int],
    tau: int,
) -> bool:
    """Check ``0 <= m`` and ``normSq(h) * AlignmentResidualSq(P, Q, z1, z2) <= m * m``.

    When the check returns ``True``, the Lean theorem
    ``Platonic.StiefelCert.transported_halfspace_safe`` gives ``tau <= dot(h, Q^T z2)``. The check
    uses no square roots and does not assume that ``P`` or ``Q`` has orthonormal columns.
    """
    m = halfspace_margin(P, z1, h, tau)
    hh = require_vec(h, "h")
    align_res_sq = AlignmentResidualSq(P, Q, z1, z2)
    return bool(m >= 0 and normSq(hh) * align_res_sq <= m * m)


# ---------------------------------------------------------------------------
# Null-space steganography & LatentRouter (Platonic/NullSpaceStego.lean)
# ---------------------------------------------------------------------------


def ResidualVec(s: int, Q: Sequence[Sequence[int]], z: Sequence[int]) -> list[int]:
    """Compute ``s^2 * z - Q (Q^T z)`` in exact integers."""
    ss = require_int(s, "s")
    mq = require_mat(Q, "Q")
    if not mq:
        raise ValueError("ERR_EMPTY_MAT: Q must be non-empty")
    zz = require_vec(z, "z", expected_dim=len(mq))
    proj = matVec(mq, matVec(transpose(mq), zz))
    return vecSub(vecScale(ss * ss, zz), proj)


def NullResidualSq(s: int, Q: Sequence[Sequence[int]], z: Sequence[int]) -> int:
    """Compute ``|| s^2 * z - Q (Q^T z) ||_2^2`` in exact integers."""
    return normSq(ResidualVec(s, Q, z))


def latentRouterCert(
    P: Sequence[Sequence[int]],
    Q: Sequence[Sequence[int]],
    s: int,
    epsAlignSq: int,
    epsNullSq: int,
    z1: Sequence[int],
    z2: Sequence[int],
) -> bool:
    """Exact replica of ``Platonic.NullSpaceStego.latentRouterCert``."""
    ss = require_int(s, "s")
    ea = require_int(epsAlignSq, "epsAlignSq")
    en = require_int(epsNullSq, "epsNullSq")
    align_sq = AlignmentResidualSq(P, Q, z1, z2)
    null_sq = NullResidualSq(ss, Q, z2)
    return bool(align_sq <= ea and null_sq <= en)


# ---------------------------------------------------------------------------
# Exact integer null-space vector synthesis via Fraction RREF + LLL reduction
# ---------------------------------------------------------------------------


def _primitive_int_vec(vec_q: list[Fraction]) -> list[int]:
    den_lcm = 1
    for x in vec_q:
        den_lcm = math.lcm(den_lcm, x.denominator)
    ints = [int(x * den_lcm) for x in vec_q]
    g = 0
    for val in ints:
        g = math.gcd(g, abs(val))
    if g > 1:
        ints = [val // g for val in ints]
    for val in ints:
        if val != 0:
            if val < 0:
                ints = [-v for v in ints]
            break
    return ints


def _saturated_int_nullspace_basis(mat_k_by_m: list[list[int]]) -> list[list[int]]:
    """Compute an exact saturated Z-basis for ``ker_Z(mat_k_by_m)`` via unimodular Euclidean reduction."""
    k_rows = len(mat_k_by_m)
    m_cols = len(mat_k_by_m[0])
    # Work on M = mat_k_by_m^T (m_cols x k_rows); loop invariant: U @ M_orig == M and det(U) == +-1
    M = [[mat_k_by_m[c][i] for c in range(k_rows)] for i in range(m_cols)]
    U = [[1 if i == j else 0 for j in range(m_cols)] for i in range(m_cols)]

    r = 0
    for col in range(k_rows):
        if r >= m_cols:
            break
        while True:
            nonzeros = [i for i in range(r, m_cols) if M[i][col] != 0]
            if not nonzeros:
                break
            piv = min(nonzeros, key=lambda i: abs(M[i][col]))
            if piv != r:
                M[r], M[piv] = M[piv], M[r]
                U[r], U[piv] = U[piv], U[r]
            if len(nonzeros) == 1:
                break
            piv_val = M[r][col]
            for i in range(r + 1, m_cols):
                if M[i][col] != 0:
                    q = round_fraction_nearest(Fraction(M[i][col], piv_val))
                    if q == 0:
                        q = 1 if (M[i][col] > 0) == (piv_val > 0) else -1
                    M[i] = [M[i][c] - q * M[r][c] for c in range(k_rows)]
                    U[i] = [U[i][c] - q * U[r][c] for c in range(m_cols)]
        if r < m_cols and M[r][col] != 0:
            r += 1

    return [U[i] for i in range(r, m_cols) if any(x != 0 for x in U[i])]


def _lll_reduce_int_basis(
    basis_in: list[list[int]], delta: Fraction = Fraction(3, 4)
) -> list[list[int]]:
    """Exact rational LLL lattice reduction preserving integer unimodular span."""
    B = [list(v) for v in basis_in]
    n_vecs = len(B)
    if n_vecs <= 1:
        return B
    dim = len(B[0])

    def dot_q(a: list[Fraction], b: list[Fraction]) -> Fraction:
        return sum((a[i] * b[i] for i in range(dim)), Fraction(0))

    def gram_schmidt() -> tuple[list[list[Fraction]], list[list[Fraction]], list[Fraction]]:
        ortho: list[list[Fraction]] = []
        mu: list[list[Fraction]] = [[Fraction(0)] * n_vecs for _ in range(n_vecs)]
        b_norm_sq: list[Fraction] = []
        for i in range(n_vecs):
            vi = [Fraction(x) for x in B[i]]
            ui = list(vi)
            for j in range(i):
                denom = b_norm_sq[j]
                m_ij = dot_q(vi, ortho[j]) / denom if denom != 0 else Fraction(0)
                mu[i][j] = m_ij
                if m_ij != 0:
                    ui = [ui[c] - m_ij * ortho[j][c] for c in range(dim)]
            ortho.append(ui)
            b_norm_sq.append(dot_q(ui, ui))
        return ortho, mu, b_norm_sq

    ortho, mu, b_norm_sq = gram_schmidt()
    k = 1
    while k < n_vecs:
        for j in range(k - 1, -1, -1):
            q_kj = round_fraction_nearest(mu[k][j])
            if q_kj != 0:
                B[k] = [B[k][c] - q_kj * B[j][c] for c in range(dim)]
                for l_idx in range(j):
                    mu[k][l_idx] -= Fraction(q_kj) * mu[j][l_idx]
                mu[k][j] -= Fraction(q_kj)
        if b_norm_sq[k] >= (delta - mu[k][k - 1] * mu[k][k - 1]) * b_norm_sq[k - 1]:
            k += 1
        else:
            B[k], B[k - 1] = B[k - 1], B[k]
            ortho, mu, b_norm_sq = gram_schmidt()
            k = max(k - 1, 1)
    return B


def exact_integer_null_vector(
    Q_int: Sequence[Sequence[int]], max_active_cols: int = 12
) -> list[int]:
    """Find a short non-zero exact integer vector ``v_null`` in ``ker(Q_int^T)``.

    The returned vector satisfies ``matVec(transpose(Q_int), v_null) == zeroVec(k)`` and
    ``normSq(v_null) > 0``.
    """
    mq = require_mat(Q_int, "Q_int")
    d2 = len(mq)
    if d2 == 0:
        raise ValueError("ERR_EMPTY_MAT: Q_int must be non-empty")
    k = len(mq[0])
    if d2 <= k:
        raise ValueError(f"ERR_NO_NULLSPACE_GUARANTEE: d2={d2} must exceed k={k}")
    active = require_int(max_active_cols, "max_active_cols")
    m_cols = min(d2, max(k + 1, active))
    qt_full = transpose(mq)
    qt_sub = [row[:m_cols] for row in qt_full]

    basis = _saturated_int_nullspace_basis(qt_sub)
    if not basis:
        raise ValueError("ERR_EMPTY_NULLSPACE")
    reduced = _lll_reduce_int_basis(basis)
    best_sub = min(reduced, key=normSq)
    best_prim = _primitive_int_vec([Fraction(x) for x in best_sub])
    v_full = best_prim + [0] * (d2 - m_cols)

    proj = matVec(qt_full, v_full)
    if proj != zeroVec(k) or normSq(v_full) <= 0:
        raise ValueError("ERR_INTERNAL_NULL_VECTOR_CHECK_FAILED")
    return v_full


def lift_bridge_fixture(
    fixture: dict[str, Any], scale: int = DEFAULT_SCALE
) -> dict[str, Any]:
    """Lift a floating-point cross-model Stiefel bridge fixture into exact integer certificates."""
    s = require_int(scale, "scale")
    if s <= 0:
        raise ValueError(f"ERR_NONPOSITIVE_SCALE: scale={s}")

    required_keys = ("P", "Q", "z1", "z2", "h", "tau")
    for key in required_keys:
        if key not in fixture:
            raise ValueError(f"ERR_MISSING_FIXTURE_KEY: {key}")

    P_int = scale_matrix(fixture["P"], scale=s, name="P")
    Q_int = scale_matrix(fixture["Q"], scale=s, name="Q")
    d1, k = len(P_int), len(P_int[0])
    d2, k_q = len(Q_int), len(Q_int[0])
    if k != k_q:
        raise ValueError(f"ERR_DIM_MISMATCH: P cols ({k}) != Q cols ({k_q})")

    z1_int = scale_vector(fixture["z1"], scale=s, name="z1")
    z2_clean_int = scale_vector(fixture["z2"], scale=s, name="z2")
    h_int = scale_vector(fixture["h"], scale=s, name="h")
    if len(z1_int) != d1 or len(z2_clean_int) != d2 or len(h_int) != k:
        raise ValueError("ERR_FIXTURE_VECTOR_DIM_MISMATCH")

    # Note: clarify whether fixture['tau'] applies to unscaled u = P^T z (scale S^3) or already scaled
    tau_scale_power = int(fixture.get("tau_scale_power", 3))
    tau_int = scale_threshold_conservative(fixture["tau"], scale=s, power=tau_scale_power)

    align_clean = AlignmentResidualSq(P_int, Q_int, z1_int, z2_clean_int)
    null_clean = NullResidualSq(s, Q_int, z2_clean_int)
    margin = halfspace_margin(P_int, z1_int, h_int, tau_int)
    cs_ok = cauchy_schwarz_halfspace_cert(P_int, Q_int, z1_int, z2_clean_int, h_int, tau_int)

    # Set router budgets conservatively inside the certified halfspace envelope if possible
    h_norm_sq = normSq(h_int)
    max_safe_align_sq = (margin * margin) // h_norm_sq if (margin >= 0 and h_norm_sq > 0) else align_clean
    # Allow small slack above clean test residual while strictly respecting Cauchy-Schwarz safety
    eps_align_sq = min(max_safe_align_sq, max(align_clean + (align_clean // 4) + 1, align_clean))
    eps_null_sq = null_clean + (null_clean // 2) + s * s

    v_null = exact_integer_null_vector(Q_int)
    # Choose integer alpha so NullResidualSq(s, Q_int, z2_clean + alpha * v_null) > eps_null_sq
    v_norm = max(1, math.isqrt(normSq(v_null)))
    target_step = max(1, (2 * s) // v_norm)
    alpha = target_step
    z2_stego_int = vecAdd(z2_clean_int, vecScale(alpha, v_null))
    while NullResidualSq(s, Q_int, z2_stego_int) <= eps_null_sq:
        alpha *= 2
        z2_stego_int = vecAdd(z2_clean_int, vecScale(alpha, v_null))

    return {
        "scale": s,
        "d1": d1,
        "d2": d2,
        "k": k,
        "P_int": P_int,
        "Q_int": Q_int,
        "z1_int": z1_int,
        "z2_clean_int": z2_clean_int,
        "z2_stego_int": z2_stego_int,
        "v_null_int": v_null,
        "stego_alpha": alpha,
        "h_int": h_int,
        "tau_int": tau_int,
        "stiefel_defect_P_sq": ScaledStiefelDefectSq(s, P_int),
        "stiefel_defect_Q_sq": ScaledStiefelDefectSq(s, Q_int),
        "alignment_residual_clean_sq": align_clean,
        "alignment_residual_stego_sq": AlignmentResidualSq(P_int, Q_int, z1_int, z2_stego_int),
        "null_residual_clean_sq": null_clean,
        "null_residual_stego_sq": NullResidualSq(s, Q_int, z2_stego_int),
        "halfspace_margin": margin,
        "target_halfspace_clean": target_halfspace_value(Q_int, z2_clean_int, h_int),
        "cauchy_schwarz_cert": cs_ok,
        "eps_align_sq": eps_align_sq,
        "eps_null_sq": eps_null_sq,
        "router_clean_cert": latentRouterCert(
            P_int, Q_int, s, eps_align_sq, eps_null_sq, z1_int, z2_clean_int
        ),
        "router_stego_cert": latentRouterCert(
            P_int, Q_int, s, eps_align_sq, eps_null_sq, z1_int, z2_stego_int
        ),
    }


def load_and_lift_fixture(
    fixture_path: str | pathlib.Path, scale: int = DEFAULT_SCALE
) -> dict[str, Any]:
    """Load JSON bridge fixture from disk and lift to exact integer representation."""
    data = json.loads(pathlib.Path(fixture_path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("ERR_FIXTURE_NOT_OBJECT")
    return lift_bridge_fixture(data, scale=scale)


# Snake-case aliases used by `tools/v2_cert_to_lean.py`
mat_vec = matVec
alignment_residual_sq = AlignmentResidualSq
null_residual_sq = NullResidualSq
