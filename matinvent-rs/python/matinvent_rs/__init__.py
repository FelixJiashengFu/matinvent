"""Rust kernels for MatInvent's CPU-side crystal screening.

Drop-in replacements for the per-structure checks that
``pipeline/filters/opt_filter.py::invalid_filter`` runs on every generated
batch: MatterGen's ``structure_validity`` and ``is_smact_valid``, plus the
``max(abc) < 25`` cell check.

* SMACT: an output-equivalent reimplementation of MatterGen's
  ``is_smact_valid`` (SMACT 3.1.0 data, early-exit search instead of the full
  Cartesian product). Exact: same boolean, same exception classes.
* Geometry: pymatgen 2024.10.29's LLL reduction and minimum-image distances,
  ported operation by operation. Four things keep it on pymatgen's numbers:

  - the summation order of every ``np.dot`` the reference makes (FMA or not,
    which lane adds what) is measured against the running NumPy/BLAS at first
    use (``blas_profile()``), because it differs between NumPy 1 and 2 and
    between CPUs: one of five modelled orders for each 3-term dot product,
    one of three for the 2-term Gram-Schmidt update;
  - ``np.linalg.lstsq`` in the LLL loop follows LAPACK ``dgelsd`` step by step;
  - the inverse of each LLL mapping is NumPy's own ``np.linalg.inv``, called
    here on the mappings the Rust LLL returns, exactly as pymatgen does;
  - the two cell checks (``volume < 0.1``, ``max(abc) < 25``) are decided in
    Rust only when no summation order could change them; otherwise (in
    practice only degenerate cells, or values within a few ulps of a
    threshold) NumPy computes them with the reference's own expressions,
    because NumPy 1's BLAS picks its summation order by the memory layout of
    the lattice array.

  The contract the tests enforce: on x86-64 with OpenBLAS, where every
  modelled order was confirmed (``blas_profile()["exact"]``), bitwise-identical
  LLL bases and distance matrices, the same booleans and the same exception
  classes. Elsewhere: distances within 1e-10 Å of pymatgen's, the same boolean
  except for a structure whose shortest distance is within 1e-9 Å of the
  0.5 Å cutoff or whose volume is within 1e-9 of 0.1, and the same exception
  class except on degenerate cells. See ``tests/test_consistency.py`` and the
  README for the measured numbers and the platforms they were measured on.

Supported inputs are ordered, fully periodic structures (``supports``), which
is what MatterGen and DiffCSP generate. The helpers below accept
``pymatgen.core.Structure`` objects and pack them into arrays; the raw batched
kernels live in ``matinvent_rs._core``.
"""

from __future__ import annotations

import functools
import warnings
from typing import Dict, Sequence, Tuple

import numpy as np

from matinvent_rs import _core
from matinvent_rs._core import SMACT_DATA_VERSION, __version__  # noqa: F401  (re-exported)

__all__ = [
    "SMACT_DATA_VERSION",
    "__version__",
    "blas_profile",
    "supports",
    "pack_structures",
    "invalid_filter_mask_from_structures",
    "structure_validity_from_structures",
    "smact_validity_from_structures",
    "invalid_filter_mask",
    "structure_validity_batch",
    "smact_validity_batch",
    "padded_min_distance_batch",
    "distance_matrix",
    "calculate_lll",
]


# What Rust raises for pymatgen's NumPy 1 casting failure in the LLL (an LLL
# coefficient outside [-2**63, 2**64) turns ``q * a[:, i - 1]`` into an object
# array that cannot be subtracted in place from a float64 one).
_OBJECT_CAST = (
    "Cannot cast ufunc 'subtract' output from dtype('O') to dtype('float64') "
    "with casting rule 'same_kind'"
)


def _numpy_exceptions(fn):
    """Re-raise Rust's stand-in for that casting failure as NumPy's own
    exception. NumPy 1 raises a private ``TypeError`` subclass
    (``numpy.core._exceptions._UFuncOutputCastingError``); the same in-place
    subtraction reproduces it, so the caller sees exactly the reference's class."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except TypeError as e:
            if type(e) is not TypeError or str(e) != _OBJECT_CAST:
                raise
            try:
                a = np.zeros(1)
                a -= np.array([2**64], dtype=object)
            except TypeError as numpy_error:
                raise numpy_error from None
            raise

    return wrapper


def supports(structure) -> bool:
    """True if the Rust kernels reproduce the reference for this structure.

    The kernels assume 3D periodicity (pymatgen skips LLL and drops images
    along open axes otherwise) and one species per site (``atomic_numbers``
    only exists for ordered structures). Anything else, including objects
    without a lattice, returns False so callers can take the Python path.
    """
    lattice = getattr(structure, "lattice", None)
    pbc = getattr(lattice, "pbc", None)
    if pbc is None:
        return False
    return bool(all(pbc)) and bool(getattr(structure, "is_ordered", False))


# ------------------------------------------------------- arithmetic profile
# pymatgen's LLL and get_lll_frac_coords call np.dot on 3-vectors and small
# matrices. Which BLAS kernel runs (and so how the three products are summed,
# with or without FMA) depends on the shapes and strides of each call, the
# OpenBLAS version bundled with NumPy and the CPU. Rather than guess, we run
# the same expressions on random inputs and keep, for each call site, the
# modelled order that reproduces every result.

_SITES = ("volume", "norm", "coef1", "coef2", "back2", "rhs", "frac", "frac1")
_PROBES = 64
_profile = None  # (arith tuple for _core, description dict)


def _nep50() -> bool:
    """NumPy >= 2 promotion (NEP 50): a Python int outside int64 cannot be
    combined with an int64 array. NumPy 1 casts it by value instead."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            (2 ** 63) * np.array([1])
        except OverflowError:
            return True
    return False


def _measure_profile():
    n3, n2 = len(_core.SUM3_MODELS), len(_core.SUM2_MODELS)
    hits = {s: np.zeros(n2 if s == "back2" else n3, dtype=np.int64) for s in _SITES}
    total = dict.fromkeys(_SITES, 0)

    def score3(site, got, x, y):
        hits[site] += np.asarray(_core.sum3_candidates(list(map(float, x)), list(map(float, y)))) == float(got)
        total[site] += 1

    rng = np.random.default_rng(20261202)
    with np.errstate(all="ignore"):
        for _ in range(_PROBES):
            mat = rng.normal(size=(3, 3)) * 10.0 ** rng.uniform(-3, 3, (3, 3))
            a = mat.copy().T  # pymatgen: a = self._matrix.copy().T
            b = np.zeros((3, 3))  # b = np.zeros((3, 3)), filled column by column
            b[:, :] = rng.normal(size=(3, 3)) * 10.0 ** rng.uniform(-3, 3, (3, 3))
            u = rng.normal(size=(3, 3)) * 10.0 ** rng.uniform(-3, 3, (3, 3))

            c = np.cross(mat[0], mat[1])  # Lattice.volume
            score3("volume", np.dot(c, mat[2]), c, mat[2])
            score3("norm", np.dot(b[:, 1], b[:, 1]), b[:, 1], b[:, 1])  # m[i]
            g = np.dot(a[:, 1].T, b[:, :1])  # u[1, :1]
            score3("coef1", g[0], a[:, 1], b[:, 0])
            g = np.dot(a[:, 2].T, b[:, :2])  # u[2, :2]
            for j in range(2):
                score3("coef2", g[j], a[:, 2], b[:, j])
            g = np.dot(b[:, :2], u[2, :2].T)  # b[:, 2] update
            for r in range(3):
                cand = _core.sum2_candidates(float(b[r, 0]), float(u[2, 0]), float(b[r, 1]), float(u[2, 1]))
                hits["back2"] += np.asarray(cand) == float(g[r])
                total["back2"] += 1
            g = np.dot(a[:, 2:3].T, b[:, 0:2])  # lstsq right-hand side
            for j in range(2):
                score3("rhs", g[0, j], a[:, 2], b[:, j])
            inv = np.linalg.inv(rng.normal(size=(3, 3)))  # lll_inverse
            # get_lll_frac_coords: gemm for several sites, gemv for one site
            # (some OpenBLAS kernels, e.g. Haswell/Zen, order the two differently)
            for n in (1, 2, 3, 5, 8):
                fc = rng.uniform(-0.2, 1.2, (n, 3))
                g = np.dot(fc, inv)
                for r in range(n):
                    for j in range(3):
                        score3("frac1" if n == 1 else "frac", g[r, j], fc[r], inv[:, j])

    choice, desc, exact = [], {}, True
    for site in _SITES:
        names = _core.SUM2_MODELS if site == "back2" else _core.SUM3_MODELS
        best = int(np.argmax(hits[site]))  # first model on ties: the list is in preference order
        choice.append(best)
        desc[site] = names[best]
        exact &= bool(hits[site][best] == total[site])
    nep50 = _nep50()
    desc["nep50"] = nep50
    desc["exact"] = exact
    return tuple(choice) + (nep50,), desc


def _arith():
    global _profile
    if _profile is None:
        _profile = _measure_profile()
    return _profile[0]


def blas_profile() -> Dict[str, object]:
    """The arithmetic the kernels use to match this NumPy build.

    For each ``np.dot`` call site of pymatgen's LLL and distance code, the
    name of the summation order that reproduced NumPy on every probe (or the
    closest one, with ``exact`` False), plus ``nep50`` (NumPy 2 integer
    promotion). Measured once per process, at first use.
    """
    _arith()
    return dict(_profile[1])


# ---------------------------------------------------------------- raw kernels
# Thin wrappers that accept any array-like (lists, int or float32 arrays, any
# memory layout) and normalise it to what the Rust signatures take, so that a
# wrong dimensionality is a ValueError and an integer frac_coords array (which
# pymatgen returns for all-integer coordinates) just works.


def _float_array(x, ndim: int, name: str) -> np.ndarray:
    kind = np.asarray(x).dtype.kind
    if kind not in "biuf":
        raise ValueError(f"{name} must be a real numeric array, got dtype kind {kind!r}")
    a = np.ascontiguousarray(x, dtype=np.float64)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-D array, got shape {a.shape}")
    return a


def _int_array(x, name: str) -> np.ndarray:
    a = np.asarray(x)
    if a.size == 0:
        a = a.astype(np.int64)
    elif a.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array, got dtype {a.dtype}")
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got shape {a.shape}")
    if a.dtype.kind == "u" and a.size and a.max() > np.iinfo(np.int64).max:
        raise ValueError(f"{name} has values beyond int64")
    return np.ascontiguousarray(a, dtype=np.int64)


def _lll_inverses(mapping: np.ndarray, status: np.ndarray) -> np.ndarray:
    """``np.linalg.inv`` of every LLL mapping that exists (pymatgen's
    ``Lattice.lll_inverse``). Marks a mapping NumPy finds singular with the
    "Singular matrix" status, so the kernels raise it in the reference's
    order. The stacked call runs the same LAPACK routine per matrix as a
    single call; only when it raises do we redo them one by one to find
    which."""
    inv = np.full_like(mapping, np.nan)
    ok = np.flatnonzero(status == 0)
    if ok.size:
        try:
            inv[ok] = np.linalg.inv(mapping[ok])
        except np.linalg.LinAlgError:
            for i in ok:
                try:
                    inv[i] = np.linalg.inv(mapping[i])
                except np.linalg.LinAlgError:
                    status[i] = _core.STATUS_SINGULAR
    return inv


def _lll_stage(lattices: np.ndarray, parallel: bool):
    lll, mapping, status = _core.lll_batch(lattices, arith=_arith(), parallel=bool(parallel))
    return lll, _lll_inverses(mapping, status), status


def _array_volume(m) -> float:
    m = np.array(m, dtype=np.float64)  # a fresh array, like Lattice.__init__ makes
    return float(abs(np.dot(np.cross(m[0], m[1]), m[2])))


def _array_max_abc(m) -> float:
    m = np.array(m, dtype=np.float64)
    return max(np.sqrt(np.sum(m ** 2, axis=1)).tolist())


def _cell_checks(lattices: np.ndarray, max_abc: float, volume_of, max_abc_of):
    """``volume >= 0.1`` and ``max(abc) < max_abc`` per lattice, as int8 0/1.

    The Rust side answers whenever no BLAS summation order can change the
    answer; the rest (degenerate cells, values within a few ulps of the
    threshold) are computed here with NumPy, through ``volume_of(i)`` /
    ``max_abc_of(i)``, which run the reference's own expressions.
    """
    vol, abc = _core.cell_checks(lattices, arith=_arith(), max_abc=float(max_abc))
    with np.errstate(all="ignore"):
        for i in np.flatnonzero(vol < 0):
            vol[i] = not (volume_of(i) < 0.1)
        for i in np.flatnonzero(abc < 0):
            abc[i] = max_abc_of(i) < max_abc
    return vol, abc


@_numpy_exceptions
def invalid_filter_mask(lattices, frac_coords, atomic_numbers, num_atoms,
                        cutoff: float = 0.5, max_abc: float = 25.0, parallel: bool = True,
                        _volume_of=None, _max_abc_of=None) -> np.ndarray:
    """Batched ``invalid_filter`` mask from flat arrays: ``lattices`` (B, 3, 3),
    ``frac_coords`` (N, 3), ``atomic_numbers`` (N,), ``num_atoms`` (B,)."""
    lat = _float_array(lattices, 3, "lattices")
    frac = _float_array(frac_coords, 2, "frac_coords")
    z, na = _int_array(atomic_numbers, "atomic_numbers"), _int_array(num_atoms, "num_atoms")
    lll, inv, status = _lll_stage(lat, parallel)
    vol, abc = _cell_checks(lat, max_abc, _volume_of or (lambda i: _array_volume(lat[i])),
                            _max_abc_of or (lambda i: _array_max_abc(lat[i])))
    return _core.invalid_filter_mask(lll, inv, status, vol, abc, frac, z, na, arith=_arith(),
                                     cutoff=float(cutoff), parallel=bool(parallel))


@_numpy_exceptions
def structure_validity_batch(lattices, frac_coords, num_atoms, cutoff: float = 0.5,
                             parallel: bool = True, _volume_of=None) -> np.ndarray:
    """Batched MatterGen ``structure_validity``."""
    lat = _float_array(lattices, 3, "lattices")
    frac = _float_array(frac_coords, 2, "frac_coords")
    na = _int_array(num_atoms, "num_atoms")
    lll, inv, status = _lll_stage(lat, parallel)
    vol, _abc = _cell_checks(lat, 25.0, _volume_of or (lambda i: _array_volume(lat[i])),
                             lambda i: _array_max_abc(lat[i]))
    return _core.structure_validity_batch(lll, inv, status, vol, frac, na, arith=_arith(),
                                          cutoff=float(cutoff), parallel=bool(parallel))


@_numpy_exceptions
def padded_min_distance_batch(lattices, frac_coords, num_atoms, cutoff: float = 0.5,
                              parallel: bool = True) -> np.ndarray:
    """``min(distance_matrix + diag(cutoff + 10))`` per structure."""
    lat = _float_array(lattices, 3, "lattices")
    frac = _float_array(frac_coords, 2, "frac_coords")
    na = _int_array(num_atoms, "num_atoms")
    lll, inv, status = _lll_stage(lat, parallel)
    return _core.padded_min_distance_batch(lll, inv, status, frac, na, arith=_arith(),
                                           cutoff=float(cutoff), parallel=bool(parallel))


def smact_validity_batch(atomic_numbers, num_atoms, parallel: bool = True) -> np.ndarray:
    """Batched MatterGen ``is_smact_valid``."""
    return _core.smact_validity_batch(
        _int_array(atomic_numbers, "atomic_numbers"), _int_array(num_atoms, "num_atoms"),
        parallel=bool(parallel),
    )


@_numpy_exceptions
def distance_matrix(lattice, frac_coords) -> np.ndarray:
    """pymatgen ``Structure.distance_matrix``, flattened row-major (n*n,)."""
    lat = _float_array(lattice, 2, "lattice")[None]
    frac = _float_array(frac_coords, 2, "frac_coords")
    lll, inv, status = _lll_stage(lat, False)
    _core.check_status(status)
    return _core.distance_matrix(lll[0], inv[0], frac, arith=_arith())


@_numpy_exceptions
def calculate_lll(lattice):
    """pymatgen ``Lattice._calculate_lll()`` as two flat 9-lists (matrix, mapping)."""
    lat = _float_array(lattice, 2, "lattice")[None]
    lll, mapping, status = _core.lll_batch(lat, arith=_arith(), parallel=False)
    _core.check_status(status)
    return lll[0].ravel().tolist(), mapping[0].ravel().tolist()


# ------------------------------------------------------- pymatgen structures


def _check_periodic(structures: Sequence) -> None:
    for i, s in enumerate(structures):
        if not all(s.lattice.pbc):
            raise NotImplementedError(
                f"structure {i} has pbc={tuple(s.lattice.pbc)}; matinvent_rs only "
                "handles fully periodic structures (use the pymatgen path)"
            )


def pack_structures(
    structures: Sequence, need_z: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Flatten pymatgen Structures into ``(lattices, frac_coords, atomic_numbers, num_atoms)``.

    Reads only the attributes the reference functions read (``lattice.matrix``,
    ``frac_coords`` and, if ``need_z``, ``atomic_numbers``). With
    ``need_z=False`` the returned ``atomic_numbers`` is empty, so disordered
    structures can still go through the geometry checks.
    """
    n = len(structures)
    lattices = np.empty((n, 3, 3), dtype=np.float64)
    num_atoms = np.empty(n, dtype=np.int64)
    fracs, zs = [], []
    for i, s in enumerate(structures):
        lattices[i] = s.lattice.matrix
        fc = np.asarray(s.frac_coords, dtype=np.float64).reshape(-1, 3)
        fracs.append(fc)
        if need_z:
            zs.append(np.asarray(s.atomic_numbers, dtype=np.int64))
        num_atoms[i] = len(fc)
    frac = np.ascontiguousarray(np.concatenate(fracs, axis=0)) if fracs else np.empty((0, 3))
    z = np.ascontiguousarray(np.concatenate(zs)) if zs else np.empty(0, dtype=np.int64)
    return lattices, frac, z, num_atoms


def _smact_in_reference_order(structures: Sequence, parallel: bool) -> np.ndarray:
    """``is_smact_valid`` over a batch that may contain disordered structures.

    The reference walks the batch in order, so a NameError/ValueError from an
    ordered structure that comes before the first disordered one must win
    over that structure's AttributeError (``atomic_numbers`` of a disordered
    structure).
    """
    def run(batch):
        zs = [np.asarray(s.atomic_numbers, dtype=np.int64) for s in batch]
        return smact_validity_batch(np.concatenate(zs), [len(z) for z in zs], parallel=parallel)

    first = next((i for i, s in enumerate(structures) if not s.is_ordered), len(structures))
    if first < len(structures):
        if first:
            run(structures[:first])  # raises that slice's SMACT error, if any
        structures[first].atomic_numbers  # AttributeError, like the reference
    return run(structures)


@_numpy_exceptions
def invalid_filter_mask_from_structures(
    structures: Sequence, cutoff: float = 0.5, max_abc: float = 25.0, parallel: bool = True
) -> np.ndarray:
    """Same boolean mask as ``invalid_filter(..., return_mask=True)``."""
    if len(structures) == 0:
        return np.zeros(0, dtype=bool)
    _check_periodic(structures)
    if not all(s.is_ordered for s in structures):
        # The reference runs structure_validity over the whole batch first,
        # then is_smact_valid in index order.
        structure_validity_from_structures(structures, cutoff=cutoff, parallel=parallel)
        _smact_in_reference_order(list(structures), parallel)
    lat, frac, z, na = pack_structures(structures)
    return invalid_filter_mask(lat, frac, z, na, cutoff=cutoff, max_abc=max_abc, parallel=parallel,
                               _volume_of=lambda i: structures[i].volume,
                               _max_abc_of=lambda i: max(list(structures[i].lattice.abc)))


@_numpy_exceptions
def structure_validity_from_structures(
    structures: Sequence, cutoff: float = 0.5, parallel: bool = True
) -> np.ndarray:
    """MatterGen's ``structure_validity`` for each structure."""
    if len(structures) == 0:
        return np.zeros(0, dtype=bool)
    _check_periodic(structures)
    lat, frac, _z, na = pack_structures(structures, need_z=False)
    return structure_validity_batch(lat, frac, na, cutoff=cutoff, parallel=parallel,
                                    _volume_of=lambda i: structures[i].volume)


def smact_validity_from_structures(structures: Sequence, parallel: bool = True) -> np.ndarray:
    """MatterGen's ``is_smact_valid`` for each structure."""
    if len(structures) == 0:
        return np.zeros(0, dtype=bool)
    return _smact_in_reference_order(list(structures), parallel)
