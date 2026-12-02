"""Random crystal generators for consistency tests and benchmarks.

No real MatterGen samples are available offline, so we fuzz with several
families chosen to stress the code paths that matter:

* ``realistic``: 1-5 distinct elements, 2-20 atoms, moderate cells. This is
  the timing workload ("MatterGen-like").
* ``skewed``: random Gaussian lattice matrices (strongly non-orthogonal),
  exercising every branch of pymatgen's LLL port.
* ``edge``: duplicated sites, coordinates on/just across cell faces
  (0, 1, -1e-17, 1 - 1e-16), tiny or huge cells, near-cutoff distances.
* ``hard_smact``: 4-6 elements with many oxidation states, the worst case
  for SMACT's full Cartesian-product enumeration.
* ``symmetric``: primitive bcc/fcc/rhombohedral/hexagonal/tetragonal/cubic
  cells with round lattice constants and atoms on special positions. These
  produce exact ties inside LLL (size-reduction coefficients of exactly 1/2)
  and exactly equal image distances, which is where floating-point
  summation order matters most.
* ``near_cutoff``: two atoms at 0.5 Å * (1 + eps), eps in {0, ±1e-12,
  ±1e-9, ±1e-6}: the validity cutoff itself.

``EXTREME`` holds lattice-only generators for degenerate and pathological
cells (exactly or nearly coplanar, basis-length ratios near 2^63, entries
near the float64 limit, strongly non-reduced bases). Generated crystals never
look like this; they exercise the error paths (``LinAlgError``,
``OverflowError``/``TypeError``) and the LAPACK emulation in the LLL.
"""
from __future__ import annotations

import numpy as np
from pymatgen.core import Lattice, Structure

# Elements MatterGen (Alex-MP-20) can emit: Z 1..83 plus some actinides, minus
# noble gases mostly. We keep noble gases at low weight to test that branch.
_COMMON = list(range(1, 84)) + [89, 90, 91, 92, 93, 94]
_NOBLE = {2, 10, 18, 36, 54, 86}
_MANY_OX = [5, 6, 7, 15, 16, 17, 22, 23, 24, 25, 26, 27, 28, 29, 33, 34, 35, 41, 42, 43,
            44, 45, 50, 51, 52, 53, 74, 75, 76, 77, 78, 82, 83]


def _elements(rng, k, pool=None):
    pool = _COMMON if pool is None else pool
    w = np.array([0.1 if z in _NOBLE else 1.0 for z in pool])
    return list(rng.choice(pool, size=k, replace=False, p=w / w.sum()))


def _lattice_from_params(rng, lo=3.0, hi=10.0, amin=60.0, amax=120.0):
    while True:
        a, b, c = rng.uniform(lo, hi, 3)
        al, be, ga = rng.uniform(amin, amax, 3)
        try:
            lat = Lattice.from_parameters(a, b, c, al, be, ga)
        except Exception:
            continue
        if np.isfinite(lat.volume) and lat.volume > 1.0:
            return lat.matrix


def _composition(rng, n_elem, n_atoms, elems):
    # every element at least once
    counts = np.ones(n_elem, dtype=int)
    for _ in range(n_atoms - n_elem):
        counts[rng.integers(n_elem)] += 1
    zs = []
    for z, c in zip(elems, counts):
        zs += [int(z)] * int(c)
    rng.shuffle(zs)
    return zs


def realistic(rng, n):
    out = []
    for _ in range(n):
        n_elem = int(rng.choice([1, 2, 3, 4, 5], p=[0.04, 0.26, 0.42, 0.24, 0.04]))
        n_atoms = int(rng.integers(max(n_elem, 2), 21))
        zs = _composition(rng, n_elem, n_atoms, _elements(rng, n_elem))
        m = _lattice_from_params(rng)
        out.append(Structure(m, zs, rng.random((n_atoms, 3))))
    return out


def skewed(rng, n):
    out = []
    while len(out) < n:
        m = rng.normal(size=(3, 3)) * rng.uniform(2.0, 12.0)
        if abs(np.linalg.det(m)) < 1e-3:
            continue
        n_elem = int(rng.integers(1, 5))
        n_atoms = int(rng.integers(max(n_elem, 1), 13))
        zs = _composition(rng, n_elem, n_atoms, _elements(rng, n_elem))
        fc = rng.uniform(-1.5, 2.5, (n_atoms, 3))
        out.append(Structure(m, zs, fc))
    return out


def edge(rng, n):
    out = []
    specials = np.array([0.0, 1.0, -1e-17, 1.0 - 1e-16, 0.5, -0.5, 2.0, 1e-12])
    for i in range(n):
        kind = i % 6
        n_elem = int(rng.integers(1, 4))
        n_atoms = int(rng.integers(max(n_elem, 2), 10))
        zs = _composition(rng, n_elem, n_atoms, _elements(rng, n_elem))
        if kind == 0:  # special coordinates
            m = _lattice_from_params(rng)
            fc = rng.choice(specials, size=(n_atoms, 3))
        elif kind == 1:  # duplicated site
            m = _lattice_from_params(rng)
            fc = rng.random((n_atoms, 3))
            fc[1] = fc[0]
        elif kind == 2:  # clash across a face
            m = _lattice_from_params(rng)
            fc = rng.random((n_atoms, 3))
            fc[1] = fc[0]
            fc[1, 0] = fc[0, 0] + 1.0 - rng.uniform(0, 0.15)
        elif kind == 3:  # large cell (abc 20-35 Å, straddling the 25 Å limit)
            m = _lattice_from_params(rng, 20.0, 35.0)
            fc = rng.random((n_atoms, 3))
        elif kind == 4:  # tiny / degenerate cell
            m = np.diag(rng.uniform(0.05, 1.5, 3))
            fc = rng.random((n_atoms, 3))
        else:  # very skewed (needle) cell
            m = _lattice_from_params(rng, 2.0, 15.0, 15.0, 165.0)
            fc = rng.random((n_atoms, 3))
        out.append(Structure(m, zs, fc))
    return out


def near_cutoff(rng, n, cutoff=0.5):
    """Two atoms in a big cubic cell at distance cutoff*(1 +/- eps)."""
    out = []
    for i in range(n):
        a = rng.uniform(6.0, 12.0)
        eps = rng.choice([-1e-9, -1e-12, 0.0, 1e-12, 1e-9, -1e-6, 1e-6])
        d = cutoff * (1 + eps)
        u = rng.normal(size=3)
        u /= np.linalg.norm(u)
        f0 = rng.random(3)
        f1 = f0 + u * d / a
        out.append(Structure(np.eye(3) * a, [8, 12], [f0, f1]))
    return out


def hard_smact(rng, n):
    out = []
    for _ in range(n):
        n_elem = int(rng.integers(4, 7))
        n_atoms = int(rng.integers(n_elem, 25))
        elems = _elements(rng, n_elem, _MANY_OX)
        zs = _composition(rng, n_elem, n_atoms, elems)
        out.append(Structure(_lattice_from_params(rng), zs, rng.random((n_atoms, 3))))
    return out


_SPECIAL = np.array([0.0, 0.5, 0.25, 0.75, 1 / 3, 2 / 3, 1 / 8])


def _symmetric_cell(rng):
    a = float(rng.choice([rng.uniform(2.0, 12.0), round(rng.uniform(2.0, 12.0), 1),
                          round(rng.uniform(2.0, 12.0), 2)]))
    c = float(round(rng.uniform(2.0, 15.0), 2))
    kind = rng.integers(7)
    if kind == 0:  # primitive bcc
        return a / 2 * np.array([[-1.0, 1, 1], [1, -1, 1], [1, 1, -1]])
    if kind == 1:  # primitive fcc
        return a / 2 * np.array([[0.0, 1, 1], [1, 0, 1], [1, 1, 0]])
    if kind == 2:
        return Lattice.rhombohedral(a, float(rng.choice([60.0, 90.0, 109.47122063449069,
                                                         rng.uniform(30, 110)]))).matrix
    if kind == 3:
        return Lattice.hexagonal(a, c).matrix
    if kind == 4:
        return Lattice.tetragonal(a, c).matrix
    if kind == 5:
        return np.eye(3) * a
    # orthorhombic cell given as a sheared but equivalent basis
    m = np.diag([a, c, float(round(rng.uniform(2.0, 15.0), 2))])
    shear = np.eye(3)
    shear[rng.integers(1, 3), 0] = rng.choice([-1.0, 1.0])
    return shear @ m


def symmetric(rng, n):
    out = []
    for _ in range(n):
        m = _symmetric_cell(rng)
        n_atoms = int(rng.integers(1, 9))
        n_elem = int(rng.integers(1, min(n_atoms, 3) + 1))
        zs = _composition(rng, n_elem, n_atoms, _elements(rng, n_elem))
        fc = rng.choice(_SPECIAL, size=(n_atoms, 3))
        out.append(Structure(m, zs, fc))
    return out


# ------------------------------------------------------------------ extremes


def _permute(rng, m):
    m = np.asarray(m, dtype=float)[rng.permutation(3)]
    if rng.random() < 0.3:
        m = m[:, rng.permutation(3)]
    return m


def _to_angstrom_scale(rng, m):
    """Rescale by a power of two (exact) so the longest row is 2-20 Å."""
    n = float(np.max(np.linalg.norm(m, axis=1)))
    if n == 0 or not np.isfinite(n):
        return m
    return m * 2.0 ** np.floor(np.log2(rng.uniform(2, 20) / n))


def coplanar_integer(rng):
    r0, r1 = rng.integers(-6, 7, 3), rng.integers(-6, 7, 3)
    a, b = rng.integers(-4, 5, 2)
    m = np.array([r0, r1, a * r0 + b * r1], dtype=float)
    if rng.random() < 0.5:  # nearly coplanar
        m[2, rng.integers(3)] += rng.choice([-1, 1]) * 10.0 ** rng.uniform(-17, -6)
    return _to_angstrom_scale(rng, _permute(rng, m))


def coplanar_rational(rng):
    r0 = rng.integers(-9, 10, 3) / rng.integers(1, 12)
    r1 = rng.integers(-9, 10, 3) / rng.integers(1, 12)
    a, b = rng.integers(-9, 10, 2) / rng.integers(1, 12, 2)
    return _to_angstrom_scale(rng, _permute(rng, np.array([r0, r1, a * r0 + b * r1])))


def coplanar_real(rng):
    r0, r1 = rng.normal(size=3) * 3, rng.normal(size=3) * 3
    a, b = rng.normal(size=2) * 2
    m = np.array([r0, r1, a * r0 + b * r1])
    if rng.random() < 0.5:
        m[2] += rng.normal(size=3) * 10.0 ** rng.uniform(-16, -2)
    return _permute(rng, m)


def scaled_degenerate(rng):
    """Any of the coplanar families at a random scale 1e-150..1e150."""
    gen = [coplanar_integer, coplanar_rational, coplanar_real][rng.integers(3)]
    return gen(rng) * 10.0 ** rng.uniform(-150, 150)


def ratio_2_63(rng):
    """Basis vector 1 ~ q * basis vector 0 with q near 2^63."""
    q = float(2 ** 63) * rng.uniform(0.98, 1.02) if rng.random() < 0.7 else \
        float(2 ** 63) + float(rng.choice([-1024, 0, 2048, 4096]))
    q = np.floor(q) + float(rng.choice([0.0, 0.5, 0.3]))
    a0 = rng.normal(size=3)
    a0 *= rng.uniform(0.5, 5) / np.linalg.norm(a0)
    perp = np.cross(a0, rng.normal(size=3))
    perp *= rng.uniform(0.5, 5) / np.linalg.norm(perp)
    a2 = rng.normal(size=3) * 3
    if rng.random() < 0.5:
        a2 = rng.choice([-1, 1]) * q * rng.uniform(0.5, 2) * a0 + rng.normal(size=3)
    m = np.array([a0, q * a0 + perp, a2])
    if rng.random() < 0.3:
        m = m * 10.0 ** rng.uniform(-100, 100)
    return _permute(rng, m)


def huge_entries(rng):
    """Entries near the float64 limit: overflow to inf inside the LLL."""
    q = float(rng.choice([-1, 1]) * np.floor(10 ** rng.uniform(0, 18.9)))
    y = float(rng.choice([-1, 1]) * 10 ** rng.uniform(250, 308))
    x = float(rng.choice([-1, 1]) * 10 ** rng.uniform(0, 308)) if rng.random() < 0.5 else float(rng.integers(-5, 6))
    m = np.array([[1.0, 0, 0], [q, 1.0, 0], [x, y, rng.uniform(0.5, 3)]])
    if rng.random() < 0.5:
        m[1, 2] = float(rng.choice([-1, 1]) * 10 ** rng.uniform(0, 18.9)) if rng.random() < 0.5 else 0.0
    return _permute(rng, m)


def nonreduced(rng):
    """A few-Å cell written in a basis U @ cell with a large unimodular U."""
    cell = np.diag(rng.uniform(2, 6, 3)) + rng.normal(size=(3, 3)) * 0.5
    u = np.eye(3)
    for _ in range(rng.integers(1, 6)):
        i, j = rng.choice(3, 2, replace=False)
        k = 10 ** int(rng.integers(1, 5))
        u[i] += float(rng.integers(-k, k + 1)) * u[j]
    return u @ cell


EXTREME = {
    "coplanar_integer": coplanar_integer,
    "coplanar_rational": coplanar_rational,
    "coplanar_real": coplanar_real,
    "scaled_degenerate": scaled_degenerate,
    "ratio_2_63": ratio_2_63,
    "huge_entries": huge_entries,
    "nonreduced": nonreduced,
}


FAMILIES = {
    "realistic": realistic,
    "skewed": skewed,
    "edge": edge,
    "near_cutoff": near_cutoff,
    "hard_smact": hard_smact,
    "symmetric": symmetric,
}
