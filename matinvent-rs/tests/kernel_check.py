"""Bitwise check under one OpenBLAS kernel, run in a subprocess by
test_consistency.py::test_other_openblas_kernels.

OpenBLAS picks its kernels per CPU at load time (``OPENBLAS_CORETYPE``
overrides the choice), and the kernels sum small dot products in different
orders: an FMA chain on SkylakeX, plain adds on Sandybridge, a different order
for gemv than for gemm on Haswell/Zen. This script calibrates under whatever
kernel was loaded and compares LLL mappings, distance matrices and verdicts
with pymatgen/MatterGen bit for bit. Prints one JSON line.
"""
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matinvent_rs as mrs  # noqa: E402
import structgen  # noqa: E402
from pymatgen.core import Lattice, Structure  # noqa: E402
from reference_mattergen import invalid_filter_reference, structure_validity  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60


def main():
    out = dict(profile=mrs.blas_profile(), n=0, lll=0, dist=0, validity=0, mask=0)
    rng = np.random.default_rng(20261203)
    structs = []
    for gen in structgen.FAMILIES.values():
        structs += gen(rng, N)
    # single-site cells take NumPy's gemv path in get_lll_frac_coords
    for _ in range(N):
        lat = rng.normal(size=(3, 3)) * 3 + np.eye(3) * rng.uniform(2, 6)
        structs.append(Structure(Lattice(lat), ["Na"], [rng.random(3)]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in structs:
            _, ref_map = Lattice(s.lattice.matrix)._calculate_lll()
            _, mp_ = mrs.calculate_lll(s.lattice.matrix)
            out["lll"] += not np.array_equal(np.array(mp_).reshape(3, 3), ref_map)
            ref = s.distance_matrix
            got = mrs.distance_matrix(s.lattice.matrix, s.frac_coords).reshape(ref.shape)
            out["dist"] += not np.array_equal(got, ref)
        ref_v = np.array([structure_validity(s) for s in structs])
        out["validity"] = int((ref_v != mrs.structure_validity_from_structures(structs)).sum())
        ref_m = np.asarray(invalid_filter_reference(structs, use_pool=False))
        out["mask"] = int((ref_m != mrs.invalid_filter_mask_from_structures(structs)).sum())
    out["n"] = len(structs)
    out["lll"], out["dist"] = int(out["lll"]), int(out["dist"])
    print(json.dumps(out))


if __name__ == "__main__":
    main()
