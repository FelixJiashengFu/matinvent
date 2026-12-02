"""The two LongTimeMem optimisations must not change any output.

* ``div_filter``: occurrences are counted once per call instead of once per
  sample. Compared against the original per-sample ``value_counts()`` loop.
* ``save``: CIF strings of already-saved rows are cached (keyed by object
  identity; stored structures are never mutated after ``extend``). Compared
  against re-serialising every row, over several RL steps, byte for byte.

Needs only numpy, pandas and pymatgen (torch_geometric is stubbed: ltm.py
imports it for a type hint only).

    pytest -q tests/test_memory_equivalence.py
"""
import os
import sys
import types

import numpy as np
import pytest

sys.modules.setdefault("torch_geometric", types.ModuleType("torch_geometric"))
_tgd = types.ModuleType("torch_geometric.data")
_tgd.Data = object
sys.modules.setdefault("torch_geometric.data", _tgd)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pymatgen.core import Lattice, Structure  # noqa: E402

from memory.ltm import LongTimeMem  # noqa: E402

ELEMS = ["Li", "Na", "Mg", "Al", "O", "F", "S", "Cl", "Fe", "Cu"]


def random_structs(rng, n):
    out = []
    for _ in range(n):
        k = int(rng.integers(1, 3))
        el = list(rng.choice(ELEMS, size=k, replace=False))
        species = [el[int(rng.integers(k))] for _ in range(int(rng.integers(1, 4)))]
        out.append(Structure(Lattice.cubic(float(rng.uniform(3, 6))), species, rng.random((len(species), 3))))
    return out


def div_filter_original(self, strucs, rewards, tol=10, buff=20, method="composition", **kwargs):
    """Upstream LongTimeMem.div_filter (schwallergroup/matinvent @ 7b06d1b),
    copied verbatim with ``self`` passed explicitly."""
    assert tol < buff
    comps = [s.composition.reduced_formula for s in strucs]
    ele_comb = []
    for s in strucs:
        elements = set(str(e) for e in s.species)
        comb = tuple(sorted(elements))
        ele_comb.append(comb)

    if method == "composition":
        key = "comp"
        values = comps
    elif method == "element_comb":
        key = "ele_comb"
        values = ele_comb

    new_rewards = []
    penalty_idx = []
    tol_n = 0
    buff_n = 0
    for i, v in enumerate(values):
        occ = self.memory[key].value_counts().get(v, 0)
        if occ <= tol:
            new_rewards.append(rewards[i])
        elif occ > tol and occ < buff:
            new_rewards.append(
                rewards[i] * (buff - occ) / (buff - tol)
            )
            tol_n += 1
        else:
            new_rewards.append(0.0)
            penalty_idx.append(i)
            buff_n += 1

    return np.array(new_rewards), penalty_idx, tol_n, buff_n


@pytest.mark.parametrize("method", ["composition", "element_comb"])
def test_div_filter_identical(method):
    rng = np.random.default_rng(0)
    ltm = LongTimeMem()
    for step in range(12):
        strucs = random_structs(rng, 16)
        rewards = rng.random(16)
        ltm.extend(strucs, rewards, step)
        got = ltm.div_filter(strucs, rewards, tol=3, buff=6, method=method)
        ref = div_filter_original(ltm, strucs, rewards, tol=3, buff=6, method=method)
        np.testing.assert_array_equal(got[0], ref[0])
        assert got[1:] == ref[1:]


def test_save_identical(tmp_path):
    rng = np.random.default_rng(1)
    ltm = LongTimeMem()
    for step in range(5):
        strucs = random_structs(rng, 8)
        ltm.extend(strucs, rng.random(8), step)
        p_new = tmp_path / f"new_{step}.csv"
        ltm.save(str(p_new))

        df = ltm.memory.copy()
        df["cif"] = [s.to(fmt="cif") for s in df["struc"].values]
        p_ref = tmp_path / f"ref_{step}.csv"
        df.to_csv(p_ref, index=False, quoting=1)
        assert p_new.read_bytes() == p_ref.read_bytes()


def test_save_after_memory_replaced(tmp_path):
    """The CIF cache must not leak rows from a memory that was swapped out."""
    rng = np.random.default_rng(2)
    ltm = LongTimeMem()
    ltm.extend(random_structs(rng, 8), rng.random(8), 0)
    ltm.save(str(tmp_path / "a.csv"))
    other = LongTimeMem()
    other.extend(random_structs(rng, 10), rng.random(10), 0)
    ltm.memory = other.memory  # same type of object, different rows, longer
    ltm.save(str(tmp_path / "b.csv"))
    df = ltm.memory.copy()
    df["cif"] = [s.to(fmt="cif") for s in df["struc"].values]
    df.to_csv(tmp_path / "ref.csv", index=False, quoting=1)
    assert (tmp_path / "b.csv").read_bytes() == (tmp_path / "ref.csv").read_bytes()
