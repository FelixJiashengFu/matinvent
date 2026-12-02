"""Benchmark MatInvent's invalid_filter: original Python (with and without the
multiprocessing.Pool it uses) vs the Rust kernels.

    python bench/bench_invalid_filter.py [--sizes 64 1024 10000] [--out results.json]

Sizes: 64 = one RL step with the default MatterGen config (eval_size 16 x 4
samples; DiffCSP uses 16 x 12 = 192); 1024 / 10000 = offline screening of a
large generated set. Times include packing the pymatgen Structures into arrays
for the Rust path. Each size is timed as the median of --repeat runs (one run
for n > 1024).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

import matinvent_rs as mrs  # noqa: E402
import structgen  # noqa: E402
from reference_mattergen import (  # noqa: E402
    invalid_filter_reference,
    is_smact_valid,
    structure_validity,
)


def timeit(fn, repeat):
    ts = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[64, 1024, 10000])
    ap.add_argument("--families", nargs="+", default=["realistic", "hard_smact"])
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = []
    for fam in args.families:
        for n in args.sizes:
            rng = np.random.default_rng(7)
            structs = structgen.FAMILIES[fam](rng, n)
            rep = args.repeat if n <= 1024 else 1

            t_sv, ref_sv = timeit(lambda: [structure_validity(s) for s in structs], rep)
            t_sm, ref_sm = timeit(lambda: [is_smact_valid(s) for s in structs], rep)
            t_ref_serial, ref_mask = timeit(lambda: invalid_filter_reference(structs, use_pool=False), rep)
            t_ref_pool, ref_mask_pool = timeit(lambda: invalid_filter_reference(structs, use_pool=True), rep)
            t_pack, _ = timeit(lambda: mrs.pack_structures(structs), rep)
            t_rs1, m1 = timeit(lambda: mrs.invalid_filter_mask_from_structures(structs, parallel=False), rep)
            t_rsp, mp_ = timeit(lambda: mrs.invalid_filter_mask_from_structures(structs, parallel=True), rep)
            t_rs_sv, rs_sv = timeit(lambda: mrs.structure_validity_from_structures(structs, parallel=False), rep)
            t_rs_sm, rs_sm = timeit(lambda: mrs.smact_validity_from_structures(structs, parallel=False), rep)

            assert np.array_equal(ref_mask, ref_mask_pool)
            assert np.array_equal(ref_mask, m1) and np.array_equal(ref_mask, mp_)
            assert np.array_equal(np.array(ref_sv), rs_sv) and np.array_equal(np.array(ref_sm), rs_sm)

            row = dict(
                family=fam,
                n=n,
                valid_fraction=float(np.mean(ref_mask)),
                py_structure_validity_s=t_sv,
                py_smact_s=t_sm,
                py_invalid_filter_serial_s=t_ref_serial,
                py_invalid_filter_pool_s=t_ref_pool,
                rs_pack_s=t_pack,
                rs_structure_validity_serial_s=t_rs_sv,
                rs_smact_serial_s=t_rs_sm,
                rs_invalid_filter_serial_s=t_rs1,
                rs_invalid_filter_parallel_s=t_rsp,
            )
            rows.append(row)
            print(
                f"{fam:10s} n={n:6d}  py(pool)={t_ref_pool*1e3:9.1f} ms  py(serial)={t_ref_serial*1e3:9.1f} ms  "
                f"rs(1 thr)={t_rs1*1e3:8.2f} ms  rs(par)={t_rsp*1e3:8.2f} ms  "
                f"speedup vs pool={t_ref_pool/t_rsp:7.1f}x  vs serial={t_ref_serial/t_rs1:7.1f}x",
                flush=True,
            )

    meta = dict(
        python=sys.version.split()[0],
        numpy=np.__version__,
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        matinvent_rs=mrs.__version__,
        smact_data=mrs.SMACT_DATA_VERSION,
        blas_profile=mrs.blas_profile(),
    )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(meta=meta, rows=rows), f, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
