"""Rust kernels vs. the Python reference (pymatgen 2024.10.29, SMACT 3.1.0,
MatterGen @ 5bb2b39). Run with ``pytest -q tests``.

``MATINVENT_RS_FUZZ`` scales the number of random structures per family
(default 400). ``MATINVENT_RS_REPORT=out.json`` writes the agreement
statistics (see conftest.py). ``MATINVENT_RS_STRICT=1`` demands the bitwise
reference-platform behaviour on any platform (to probe a new BLAS).

What is exact and what is not
-----------------------------
* SMACT: exact. Same boolean for every input, same exception class.
* Geometry: the port reproduces pymatgen's arithmetic, including the BLAS
  summation order of every ``np.dot`` (measured at first use,
  ``mrs.blas_profile()``), LAPACK's ``dgelsd`` for the ``lstsq`` in the LLL,
  and NumPy's own ``np.linalg.inv`` for the LLL mapping. Where all of that is
  known to hold (``REFERENCE_PLATFORM``: every measured order matched exactly
  and LAPACK is OpenBLAS's), the tests demand bitwise-identical LLL bases and
  distance matrices and identical booleans with no tolerance. Elsewhere the
  contract is: distances within 1e-10 Å, identical booleans except for
  structures whose shortest distance is within ``TIE_BAND`` of the cutoff (or
  whose volume is within ``TIE_BAND`` of 0.1), and the same exceptions except
  on degenerate cells.
"""
import os
import platform
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from pymatgen.core import DummySpecies, Lattice, Structure

sys.path.insert(0, os.path.dirname(__file__))

import matinvent_rs as mrs  # noqa: E402
import structgen  # noqa: E402
from conftest import record  # noqa: E402
from reference_mattergen import (  # noqa: E402
    invalid_filter_reference,
    is_smact_valid,
    structure_validity,
)

N = int(os.environ.get("MATINVENT_RS_FUZZ", "400"))
SEED = 20261202
CUTOFF = 0.5


def _blas_names():
    """Names of the BLAS/LAPACK NumPy was built against (NumPy 1.26 reports
    the LAPACK dependency under an internal name, so look at both)."""
    try:
        deps = np.show_config(mode="dicts")["Build Dependencies"]
        return " ".join(str(deps[k].get("name", "")) for k in ("blas", "lapack")).lower()
    except Exception:  # noqa: BLE001  (older NumPy, unusual builds)
        return ""


PROFILE = mrs.blas_profile()
REFERENCE_PLATFORM = (bool(PROFILE["exact"]) and "openblas" in _blas_names()) or (
    os.environ.get("MATINVENT_RS_STRICT", "") == "1"
)
TIE_BAND = 0.0 if REFERENCE_PLATFORM else 1e-9


@pytest.fixture(scope="module", params=list(structgen.FAMILIES))
def family(request):
    rng = np.random.default_rng(SEED + sum(map(ord, request.param)))
    structs = structgen.FAMILIES[request.param](rng, N)
    record(request.param, n=len(structs))
    return request.param, structs


def _padded_min(s):
    d = s.distance_matrix
    return float((d + np.diag(np.full(len(s), CUTOFF + 10.0))).min())


def _near_tie(s):
    """Off the reference platform, a flip this close to a threshold is allowed.
    On it the band is zero and nothing is excused, not even an exact tie."""
    if TIE_BAND <= 0:
        return False
    return abs(_padded_min(s) - CUTOFF) <= TIE_BAND or abs(s.volume - 0.1) <= TIE_BAND


def _compare_bools(name, structs, ref, got, key):
    bad = np.flatnonzero(np.asarray(ref) != np.asarray(got))
    unexplained = [int(i) for i in bad if not _near_tie(structs[i])]
    record(name, **{f"{key}_mismatch": int(bad.size), f"{key}_unexplained": len(unexplained)})
    assert not unexplained, f"{name}: {len(unexplained)} {key} mismatches away from a tie, first {unexplained[:5]}"


def test_smact_data_version():
    from importlib.metadata import version

    assert mrs.SMACT_DATA_VERSION == version("smact"), (
        "element table was generated from a different SMACT; "
        "re-run scripts/gen_element_data.py"
    )


def test_lll_agrees_with_pymatgen(family):
    """Same LLL basis and mapping, bit for bit on the reference platform. (On
    others a rounding tie decided by the last bit of a BLAS/LAPACK result may
    pick a different, equally valid basis; the distances must still agree,
    which test_distance_matrix_matches_pymatgen checks.)"""
    name, structs = family
    mismatched, worst = 0, 0.0
    for s in structs:
        ref_m, ref_map = Lattice(s.lattice.matrix)._calculate_lll()
        m, mp_ = mrs.calculate_lll(s.lattice.matrix)
        if not np.array_equal(np.array(mp_).reshape(3, 3), ref_map):
            mismatched += 1
            continue
        scale = max(1.0, float(np.abs(ref_m).max()))
        worst = max(worst, float(np.abs(np.array(m).reshape(3, 3) - ref_m).max()) / scale)
    record(name, lll_map_mismatch=mismatched, lll_worst_rel=worst)
    if REFERENCE_PLATFORM:
        assert mismatched == 0 and worst == 0.0, (name, mismatched, worst)
    else:
        assert mismatched <= max(1, len(structs) // 100), f"{name}: {mismatched} LLL mappings differ"
        assert worst <= 1e-12, f"{name}: LLL matrix differs by {worst:.3e} (relative)"


def test_distance_matrix_matches_pymatgen(family):
    name, structs = family
    worst, identical = 0.0, 0
    for s in structs:
        ref = s.distance_matrix
        got = mrs.distance_matrix(s.lattice.matrix, s.frac_coords).reshape(ref.shape)
        worst = max(worst, float(np.max(np.abs(got - ref), initial=0.0)))
        identical += bool(np.array_equal(got, ref))
    record(name, dist_worst=worst, dist_bitwise_identical=identical)
    if REFERENCE_PLATFORM:
        assert identical == len(structs), f"{name}: {len(structs) - identical} distance matrices differ"
    assert worst <= 1e-10, f"{name}: max |Δd| = {worst:.3e} Å"


def test_structure_validity_matches(family):
    name, structs = family
    ref = [structure_validity(s) for s in structs]
    got = mrs.structure_validity_from_structures(structs)
    _compare_bools(name, structs, ref, got, "validity")


def test_smact_matches(family):
    name, structs = family
    ref = np.array([is_smact_valid(s) for s in structs])
    got = mrs.smact_validity_from_structures(structs)
    bad = np.flatnonzero(ref != got)
    record(name, smact_mismatch=int(bad.size))
    assert bad.size == 0, f"{name}: {bad.size} mismatches, first {bad[:5]}"


def test_invalid_filter_mask_matches(family):
    name, structs = family
    ref = invalid_filter_reference(structs, use_pool=False)
    got = mrs.invalid_filter_mask_from_structures(structs)
    _compare_bools(name, structs, ref, got, "mask")
    serial = mrs.invalid_filter_mask_from_structures(structs, parallel=False)
    np.testing.assert_array_equal(serial, got)


def test_known_lstsq_tie():
    """A cell where pymatgen's size-reduction coefficient is exactly 1/2 and is
    computed with ``np.linalg.lstsq``. LAPACK's ``dgelsd`` returns
    1.4999999999999998 rather than 1.5 here, so ``round`` picks a basis that
    the exact division ``p / m`` would not. The port follows dgelsd's
    arithmetic and must pick the same basis; whatever happens, the physics
    must not change: same distances, same verdict."""
    m = np.array([[0.0, 7, 0], [2.5, 0, 0], [3.75, 0, 5]])
    s = Structure(m, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    same_basis = np.array_equal(Lattice(m).lll_mapping,
                                np.array(mrs.calculate_lll(m)[1]).reshape(3, 3))
    record("lstsq_tie", same_basis=bool(same_basis))
    if REFERENCE_PLATFORM:
        assert same_basis
    got_d = mrs.distance_matrix(m, s.frac_coords).reshape(2, 2)
    np.testing.assert_allclose(got_d, s.distance_matrix, rtol=0, atol=1e-12)
    assert bool(mrs.structure_validity_from_structures([s])[0]) == structure_validity(s)


def test_exact_boundaries():
    """The comparisons themselves, at each threshold and one ulp either side:
    distance == cutoff is valid (strict <), volume == 0.1 is valid, and
    max(abc) == 25 is filtered out (strict <)."""
    import math

    def two_atoms(d):  # 2 Å cell: the frac -> Cartesian product is exact
        return Structure(np.eye(3) * 2.0, ["Na", "Cl"], [[0, 0, 0], [d / 2, 0, 0]])

    def thin_cell(v):
        return Structure(np.diag([v, 1.0, 1.0]), ["Na"], [[0, 0, 0]])

    d_lo, d_hi = math.nextafter(0.5, 0), math.nextafter(0.5, 1)
    v_lo, v_hi = math.nextafter(0.1, 0), math.nextafter(0.1, 1)
    cases = [
        two_atoms(d_lo), two_atoms(0.5), two_atoms(d_hi),
        thin_cell(v_lo), thin_cell(0.1), thin_cell(v_hi),
        Structure(np.diag([math.nextafter(25.0, 0), 5, 5]), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
        Structure(np.eye(3) * 25.0, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),  # abc == 25
        Structure(np.diag([math.nextafter(25.0, 30), 5, 5]), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]]),
    ]
    # the reference really computes the intended values
    assert [float(s.distance_matrix[0, 1]) for s in cases[:3]] == [d_lo, 0.5, d_hi]
    assert [float(s.volume) for s in cases[3:6]] == [v_lo, 0.1, v_hi]
    ref_v = [structure_validity(s) for s in cases]
    ref_m = invalid_filter_reference(cases, use_pool=False)
    assert ref_v[:6] == [False, True, True, False, True, True]
    assert list(ref_m[6:]) == [True, False, False]
    np.testing.assert_array_equal(mrs.structure_validity_from_structures(cases), ref_v)
    np.testing.assert_array_equal(mrs.invalid_filter_mask_from_structures(cases), ref_m)
    lat, frac, z, na = mrs.pack_structures(cases)
    np.testing.assert_array_equal(mrs.invalid_filter_mask(lat, frac, z, na), ref_m)


def test_volume_follows_the_lattice_memory_layout():
    """pymatgen's volume is ``np.dot(np.cross(m[0], m[1]), m[2])`` on the
    lattice array itself, and NumPy 1's OpenBLAS sums it in a different order
    for a Fortran-ordered matrix. For a large, nearly coplanar cell that order
    decides between a volume of 0 and of millions. Whatever NumPy does, the
    Rust path must give the reference's answer for both layouts."""
    lat = np.array([[-6040200.962433005, -36241205.77459803, 12080401.92486601],
                    [-48321607.69946404, 253688440.4221862, -66442210.586763054],
                    [-24160803.84973202, 36241205.77459803, -6040200.962433005]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for m in (np.ascontiguousarray(lat), np.asfortranarray(lat)):
            s = Structure(Lattice(m), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
            assert s.lattice.matrix.flags.c_contiguous == m.flags.c_contiguous
            assert bool(mrs.structure_validity_from_structures([s])[0]) == structure_validity(s)
            assert bool(mrs.invalid_filter_mask_from_structures([s])[0]) == \
                bool(invalid_filter_reference([s], use_pool=False)[0])


def test_blas_profile():
    p = mrs.blas_profile()
    assert set(p) == {"volume", "norm", "coef1", "coef2", "back2", "rhs", "frac", "frac1",
                      "nep50", "exact"}
    assert p["nep50"] == (int(np.__version__.split(".")[0]) >= 2)
    record("platform", numpy=np.__version__, blas=_blas_names(), machine=platform.machine(),
           **{k: str(v) for k, v in p.items()})


def _cpu_flags():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


# OpenBLAS x86-64 kernel families and the CPU features they need.
_KERNELS = {
    "Prescott": {"pni"},
    "Nehalem": {"ssse3", "sse4_2"},
    "Sandybridge": {"avx"},
    "Haswell": {"avx2", "fma"},
    "Zen": {"avx2", "fma"},
    "SkylakeX": {"avx512f", "avx512cd", "avx512bw", "avx512dq", "avx512vl"},
}


@pytest.mark.parametrize("kernel", list(_KERNELS))
def test_other_openblas_kernels(kernel):
    """The summation orders differ between OpenBLAS kernels (and so between
    CPUs). Force each kernel family this CPU can run (OPENBLAS_CORETYPE, in a
    fresh process) and demand that calibration finds an exact model and that
    LLL mappings, distance matrices and verdicts are bitwise identical."""
    import json
    import subprocess

    if not (sys.platform.startswith("linux") and platform.machine() == "x86_64"
            and "openblas" in _blas_names()):
        pytest.skip("needs Linux x86-64 with OpenBLAS")
    if not _KERNELS[kernel] <= _cpu_flags():
        pytest.skip(f"this CPU cannot run the {kernel} kernels")
    env = dict(os.environ, OPENBLAS_CORETYPE=kernel)
    env.pop("MATINVENT_RS_STRICT", None)
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_check.py")
    res = subprocess.run([sys.executable, script, str(max(30, N // 8))], env=env,
                         capture_output=True, text=True, timeout=600)
    assert res.returncode == 0, res.stderr[-2000:]
    out = json.loads(res.stdout.strip().splitlines()[-1])
    record(f"kernel_{kernel}", **{k: (str(v) if isinstance(v, dict) else v) for k, v in out.items()})
    assert out["profile"]["exact"], out["profile"]
    assert (out["lll"], out["dist"], out["validity"], out["mask"]) == (0, 0, 0, 0), out


def test_stacked_inverse_equals_single_inverses():
    """The wrapper inverts all LLL mappings with one stacked np.linalg.inv;
    pymatgen inverts them one at a time. Same LAPACK call per matrix."""
    rng = np.random.default_rng(5)
    mats = []
    for _ in range(300):
        u = np.eye(3)
        for _ in range(rng.integers(1, 8)):
            i, j = rng.choice(3, 2, replace=False)
            u[i] += float(rng.integers(-40, 41)) * u[j]
        mats.append(u[rng.permutation(3)])
    stacked = np.linalg.inv(np.array(mats))
    for m, inv in zip(mats, stacked):
        assert np.array_equal(np.linalg.inv(m), inv)


# ---------------------------------------------------------------- SMACT, exhaustive

def test_every_binary_composition():
    """All A_x B_y with 1 <= Z_A < Z_B <= 103 (every element SMACT 3.1.0 has
    data for) and x, y in 1..4: 84,048 compositions."""
    zs, na, ref = [], [], []
    for a in range(1, 104):
        for b in range(a + 1, 104):
            for x in range(1, 5):
                for y in range(1, 5):
                    atoms = [a] * x + [b] * y
                    zs += atoms
                    na.append(len(atoms))
                    ref.append(is_smact_valid(SimpleNamespace(atomic_numbers=atoms)))
    got = mrs.smact_validity_batch(np.array(zs, dtype=np.int64), np.array(na, dtype=np.int64))
    ref = np.array(ref)
    record("binaries", n=len(ref), smact_mismatch=int((ref != got).sum()), valid=int(ref.sum()))
    np.testing.assert_array_equal(got, ref)


def test_every_unary():
    for z in range(1, 104):
        for k in (1, 2, 5):
            atoms = [z] * k
            ref = is_smact_valid(SimpleNamespace(atomic_numbers=atoms))
            got = mrs.smact_validity_batch(np.array(atoms, dtype=np.int64), np.array([k]))
            assert bool(got[0]) == ref, z


# ---------------------------------------------------------------- exceptions

def _raises(f):
    try:
        f()
    except Exception as e:  # noqa: BLE001
        return type(e)
    return None


_FC2 = [[0, 0, 0], [0.5, 0.5, 0.5]]
_ERROR_CASES = {
    "transactinide": lambda: Structure(np.eye(3) * 5, ["Rf", "O"], _FC2),
    "transactinide_unary": lambda: Structure(np.eye(3) * 5, ["Og"], [[0, 0, 0]]),
    "dummy_species": lambda: Structure(np.eye(3) * 5, [DummySpecies("X"), "O"], _FC2),
    "no_sites": lambda: Structure(np.eye(3) * 5, [], np.zeros((0, 3))),
    "nan_lattice": lambda: Structure(np.full((3, 3), np.nan), ["Na", "Cl"], _FC2),
    "inf_lattice": lambda: Structure(np.diag([5.0, 5.0, np.inf]), ["Na", "Cl"], _FC2),
    "zero_lattice": lambda: Structure(np.zeros((3, 3)), ["Na", "Cl"], _FC2),
    "coplanar_lattice": lambda: Structure(np.array([[5.0, 0, 0], [0, 5, 0], [5, 5, 0]]),
                                          ["Na", "Cl"], _FC2),
    # Third vector a real (not integer) combination of the first two: the LLL
    # mapping grows to ~1e11 and is singular in floating point, so
    # np.linalg.inv raises LinAlgError("Singular matrix").
    "coplanar_real_combination": lambda: Structure(
        np.array([[5.141089819249094, 2.5135770570813247, 0.8592997107156773],
                  [-3.279493290287533, 0.011120887228895822, -0.5879948071217114],
                  [4.180316283140232, 2.2448402956690883, 0.6937516066404352]]),
        ["Na", "Cl"], [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]]),
    # |b|^2 underflows to 0 for the third vector: lstsq on a non-finite
    # system later fails with LinAlgError("SVD did not converge ...").
    "subnormal_basis_vector": lambda: Structure(
        np.array([[-1.1199309903461216, -6.740291982753181, 3.787849415287785],
                  [-1.4130038626042771, -3.372937527329507, 3.5623935282241708],
                  [2.994e-321, 0, 0]]), ["Na", "Cl"], [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]]),
    # Size-reduction coefficient beyond int64 against basis vector 0: under
    # NumPy 2 (NEP 50) `q * np.array([1])` raises OverflowError; under NumPy 1
    # q is cast by value and only q >= 2**64 fails (TypeError, see below).
    "length_ratio_beyond_int64": lambda: Structure(
        np.array([[1e-19, 0, 0], [5, 5, 0], [0, 0, 1e18]]), ["Na", "Cl"], _FC2),
    "coefficient_2_pow_63": lambda: Structure(
        np.array([[1.0, 0, 0], [2.0 ** 63, 1, 0], [0, 0, 1]]), ["Na", "Cl"], _FC2),
    "coefficient_1e300": lambda: Structure(
        np.array([[1.0, 0, 0], [1e300, 1, 0], [0, 0, 1]]), ["Na", "Cl"], _FC2),
    # Exactly coplanar few-Å cell whose LLL hits a Gram-Schmidt coefficient
    # that lstsq returns as -0.5 and p / m as -0.5000000000000001.
    "coplanar_integer_combination": lambda: Structure(
        np.array([[-5.5, 2.2, -4.4], [-1.1, 0, 2.2], [3.3000000000000003, -1.1, 1.1]]), ["Na", "Cl"], _FC2),
    # Entries near the float64 limit: the LLL mapping overflows to inf and
    # np.linalg.inv of it fails.
    "mapping_overflows": lambda: Structure(
        np.array([[1.0, 0, 0], [-2.4925406972338307e+224, -1.679163380359241e+297, 1.1874234197650952],
                  [-87997.0, 1.0, 0.0]]), ["Na", "Cl"], _FC2),
}


def _same_exception(ref_t, rs_t):
    """Exactly the same class, including NumPy 1's private casting error
    (numpy.core._exceptions._UFuncOutputCastingError)."""
    return ref_t is rs_t


def _outcome(f):
    try:
        return ("ok", f())
    except Exception as e:  # noqa: BLE001
        return ("exc", type(e))


def _same_outcome(ref, rs):
    if ref[0] == "exc" or rs[0] == "exc":
        return ref[0] == rs[0] == "exc" and _same_exception(ref[1], rs[1])
    return np.array_equal(np.asarray(ref[1]).ravel(), np.asarray(rs[1]).ravel())


# Cases whose outcome hinges on the last bit of BLAS/LAPACK arithmetic inside
# the LLL (degenerate cells): only guaranteed where the model is exact.
_PLATFORM_DEPENDENT = {"coplanar_lattice", "coplanar_real_combination", "subnormal_basis_vector",
                       "coplanar_integer_combination", "mapping_overflows", "coefficient_2_pow_63"}


@pytest.mark.parametrize("case", list(_ERROR_CASES))
def test_errors_like_reference(case):
    """Where the reference raises, Rust raises the same exception class
    (including numpy.linalg.LinAlgError for singular cells); where it does
    not, the same answer."""
    s = _ERROR_CASES[case]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pairs = [
            (lambda: invalid_filter_reference([s], use_pool=False),
             lambda: mrs.invalid_filter_mask_from_structures([s])),
            (lambda: structure_validity(s), lambda: mrs.structure_validity_from_structures([s])),
            (lambda: is_smact_valid(s), lambda: mrs.smact_validity_from_structures([s])),
        ]
        for ref_f, rs_f in pairs:
            ref, rs = _outcome(ref_f), _outcome(rs_f)
            if not _same_outcome(ref, rs) and case in _PLATFORM_DEPENDENT and not REFERENCE_PLATFORM:
                pytest.xfail(f"{case}: {ref} vs {rs} (BLAS/LAPACK model not exact here)")
            assert _same_outcome(ref, rs), (case, ref, rs)


def test_error_precedence_matches_reference():
    """invalid_filter runs structure_validity over the whole batch before
    is_smact_valid, so a bad lattice anywhere wins over a bad element."""
    ok = Structure(np.eye(3) * 5, ["Na", "Cl"], _FC2)
    rf = _ERROR_CASES["transactinide"]()
    nan = _ERROR_CASES["nan_lattice"]()
    disordered = Structure(np.eye(3) * 5, [{"Fe": 0.5, "Ni": 0.5}, "O"], _FC2)
    singular = _ERROR_CASES["coplanar_real_combination"]()
    for batch in ([ok, rf, nan], [ok, nan, rf], [rf, ok], [ok, rf, disordered], [disordered, rf],
                  [rf, singular], [disordered, singular], [ok, disordered, nan]):
        ref_t = _raises(lambda: invalid_filter_reference(batch, use_pool=False))
        rs_t = _raises(lambda: mrs.invalid_filter_mask_from_structures(batch))
        assert ref_t is not None and rs_t is ref_t, (ref_t, rs_t)
    for batch in ([ok, rf, disordered], [disordered, rf]):
        ref_t = _raises(lambda: [is_smact_valid(s) for s in batch])
        assert _raises(lambda: mrs.smact_validity_from_structures(batch)) is ref_t


_EXTREME_FRAC = [[[0, 0, 0]], [[0, 0, 0], [0.5, 0.5, 0.5]],
                 [[0.1, 0.2, 0.3], [0.6, 0.1, 0.9], [0.3, 0.8, 0.4]]]


def _reference_inverse_is_finite(m):
    """pymatgen's Cython distance loop dereferences an unset index when the
    LLL coordinates are not finite (a segfault, not an exception), so cells
    whose reference inverse is not finite cannot be compared in-process."""
    try:
        with np.errstate(all="ignore"):
            return bool(np.isfinite(Lattice(m).lll_inverse).all())
    except Exception:  # noqa: BLE001  (the LLL or the inverse raises: comparable)
        return True


@pytest.mark.parametrize("gen", list(structgen.EXTREME))
def test_extreme_lattices_same_outcome(gen):
    """Degenerate and pathological cells (coplanar, basis ratios near 2**63,
    entries near the float64 limit, strongly non-reduced): both sides return
    the same verdict or raise the same exception, through structure_validity
    and through invalid_filter. Off the reference platform this depends on
    LAPACK internals (LinAlgError or not for a numerically singular cell), so
    mismatches are only recorded there."""
    rng = np.random.default_rng(SEED + sum(map(ord, gen)))
    n = max(50, N // 2)
    bad, skipped = [], 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(n):
            m = structgen.EXTREME[gen](rng)
            fc = _EXTREME_FRAC[rng.integers(3)]
            if not _reference_inverse_is_finite(m):
                skipped += 1
                continue
            s = Structure(Lattice(m), ["Na"] * len(fc), fc)
            for ref_f, rs_f in [
                (lambda: structure_validity(s), lambda: bool(mrs.structure_validity_from_structures([s])[0])),
                (lambda: bool(invalid_filter_reference([s], use_pool=False)[0]),
                 lambda: bool(mrs.invalid_filter_mask_from_structures([s])[0])),
            ]:
                ref, rs = _outcome(ref_f), _outcome(rs_f)
                if not _same_outcome(ref, rs):
                    bad.append((m.tolist(), fc, ref, rs))
    record(f"extreme_{gen}", n=n, skipped_nonfinite_inverse=skipped, outcome_mismatch=len(bad))
    if REFERENCE_PLATFORM:
        assert not bad, bad[:3]


def test_out_of_range_z_beats_unknown_element():
    with pytest.raises(ValueError):
        mrs.smact_validity_batch(np.array([104, 119]), np.array([2]))
    with pytest.raises(NameError):
        mrs.smact_validity_batch(np.array([104, 8]), np.array([2]))


def _parallel_kernel_in_child(q):
    rng = np.random.default_rng(3)
    lat, frac, z, na = mrs.pack_structures(structgen.realistic(rng, 64))
    q.put(int(mrs.invalid_filter_mask(lat, frac, z, na, parallel=True).sum()))


def test_parallel_kernels_survive_fork():
    """Rayon's global pool has no threads in a fork()ed child; the kernels
    must notice and run serially there instead of hanging."""
    import multiprocessing as mp

    if "fork" not in mp.get_all_start_methods():
        pytest.skip("no fork on this platform")
    rng = np.random.default_rng(3)
    lat, frac, z, na = mrs.pack_structures(structgen.realistic(rng, 64))
    want = int(mrs.invalid_filter_mask(lat, frac, z, na, parallel=True).sum())  # parent owns the pool
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_parallel_kernel_in_child, args=(q,))
    p.start()
    p.join(60)
    if p.is_alive():
        p.kill()
        pytest.fail("parallel kernel hung in a forked child")
    assert p.exitcode == 0 and q.get(timeout=5) == want


def test_unsupported_structures():
    open_c = Structure(Lattice(np.eye(3) * 5, pbc=(True, True, False)), ["O", "O"],
                       [[0, 0, 0.02], [0, 0, 0.98]])
    assert not mrs.supports(open_c)
    with pytest.raises(NotImplementedError):
        mrs.structure_validity_from_structures([open_c])
    with pytest.raises(NotImplementedError):
        mrs.invalid_filter_mask_from_structures([open_c])

    disordered = Structure(np.eye(3) * 5, [{"Fe": 0.5, "Ni": 0.5}, "O"], _FC2)
    assert not mrs.supports(disordered)
    # Geometry only needs coordinates, like the reference.
    assert bool(mrs.structure_validity_from_structures([disordered])[0]) == structure_validity(disordered)
    # Both paths need atomic_numbers for SMACT and fail the same way.
    assert _raises(lambda: is_smact_valid(disordered)) is AttributeError
    assert _raises(lambda: mrs.invalid_filter_mask_from_structures([disordered])) is AttributeError


# ---------------------------------------------------------------- raw kernels

def test_memory_layout_does_not_matter():
    """The Rust layer itself (bypassing the Python wrappers, which copy to C
    order) reads Fortran-ordered and strided arrays correctly."""
    core = mrs._core
    rng = np.random.default_rng(1)
    structs = structgen.realistic(rng, 50)
    lat, frac, z, na = mrs.pack_structures(structs)
    lll, inv, status = mrs._lll_stage(lat, True)
    vol, abc = core.cell_checks(lat)
    assert (vol >= 0).all() and (abc >= 0).all()
    want = core.invalid_filter_mask(lll, inv, status, vol, abc, frac, z, na)
    np.testing.assert_array_equal(want, mrs.invalid_filter_mask(lat, frac, z, na))
    frac_f = np.asfortranarray(frac)
    lll_t = np.ascontiguousarray(lll.transpose(0, 2, 1)).transpose(0, 2, 1)  # non-C strides
    inv_t = np.ascontiguousarray(inv.transpose(0, 2, 1)).transpose(0, 2, 1)
    z_strided = np.repeat(z, 2)[::2]
    na_strided = np.repeat(na, 2)[::2]
    assert not frac_f.flags.c_contiguous and not lll_t.flags.c_contiguous
    np.testing.assert_array_equal(
        core.invalid_filter_mask(lll_t, inv_t, status, vol, abc, frac_f, z_strided, na_strided), want)
    np.testing.assert_array_equal(
        core.structure_validity_batch(lll_t, inv_t, status, vol, frac_f, na),
        core.structure_validity_batch(lll, inv, status, vol, frac, na))
    lat_f = core.lll_batch(np.asfortranarray(lat.reshape(-1, 3)).reshape(-1, 3, 3))
    np.testing.assert_array_equal(lat_f[1], core.lll_batch(lat)[1])
    # The public wrappers accept lists and integer arrays too.
    s = Structure(np.eye(3) * 5, ["Fe"], [[0, 0, 0]])  # frac_coords is int64 here
    assert mrs.distance_matrix(s.lattice.matrix, s.frac_coords).tolist() == [0.0]
    assert mrs.smact_validity_batch([11, 17], [2]).tolist() == [True]
    # Unresolved cell checks are refused.
    with pytest.raises(ValueError):
        core.structure_validity_batch(lll, inv, status, np.full(len(na), -1, np.int8), frac, na)


@pytest.mark.parametrize(
    "call",
    [
        lambda: mrs.calculate_lll(np.eye(2)),
        lambda: mrs.calculate_lll(np.eye(4)),
        lambda: mrs.distance_matrix(np.eye(3) * 5, np.zeros((2, 2))),
        lambda: mrs.distance_matrix(np.eye(4) * 5, np.zeros((2, 3))),
        lambda: mrs.structure_validity_batch(np.eye(3)[None] * 5, np.zeros((3, 3)), np.array([2])),
        lambda: mrs.structure_validity_batch(np.eye(3)[None] * 5, np.zeros((2, 3)), np.array([1, 1])),
        lambda: mrs.structure_validity_batch(np.eye(3)[None] * 5, np.zeros((2, 3)), np.array([-2])),
        lambda: mrs.structure_validity_batch(
            np.repeat(np.eye(3)[None] * 5, 2, 0), np.zeros((2, 3)),
            np.array([2**62, 2**62], dtype=np.int64)),
        lambda: mrs.invalid_filter_mask(np.eye(3)[None] * 5, np.zeros((2, 3)), np.array([8]),
                                        np.array([2])),
        lambda: mrs.structure_validity_batch(np.eye(3) * 5, np.zeros((1, 3)), np.array([1])),
        lambda: mrs.smact_validity_batch(np.array([1.5]), np.array([1])),
        lambda: mrs.distance_matrix(np.eye(3, dtype=complex) * 5, np.zeros((1, 3))),
        lambda: mrs.distance_matrix(np.eye(3) * 5, np.array([["0", "0", "0"]])),
        lambda: mrs.smact_validity_batch(np.array([8]), np.array(1)),
    ],
)
def test_malformed_input_raises_value_error(call):
    with pytest.raises(ValueError):
        call()


def test_empty_batch():
    assert mrs.invalid_filter_mask_from_structures([]).shape == (0,)
    assert mrs.structure_validity_from_structures([]).shape == (0,)
    assert mrs.smact_validity_from_structures([]).shape == (0,)
