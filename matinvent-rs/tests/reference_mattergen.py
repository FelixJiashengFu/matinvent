"""Verbatim reference implementations the Rust kernels are tested against.

* ``is_smact_valid``, ``smact_validity``, ``structure_validity``: copied
  unchanged from microsoft/mattergen @ 5bb2b397a36de85a8dc9583b7d1d6353989de72c
  (``mattergen/evaluation/metrics/structure.py``), the commit pinned in
  MatInvent's env.yml. MatterGen is MIT licensed, Copyright (c) Microsoft
  Corporation.
* ``invalid_filter_reference``: the body of MatInvent's
  ``pipeline/filters/opt_filter.py::invalid_filter`` (MIT, schwallergroup),
  with ``parallel_run`` kept as in the original so it can also be timed.

They are vendored (rather than imported) so the tests run without installing
MatterGen and its PyTorch stack.
"""
import itertools
import multiprocessing as mp
from collections import Counter

import numpy as np
import smact
from pymatgen.core.composition import Element
from pymatgen.core.structure import Structure
from smact.screening import pauling_test

def is_smact_valid(structure: Structure) -> bool:
    """
    Returns True if the structure is valid according to the
    smact validity checker else False.
    """
    elem_counter = Counter(structure.atomic_numbers)
    composition = [(elem, elem_counter[elem]) for elem in sorted(elem_counter.keys())]
    elems, counts = list(zip(*composition))
    counts = np.array(counts)
    counts = counts / np.gcd.reduce(counts)
    comps: tuple[int, ...] = tuple(np.array(counts).astype("int"))
    try:
        return smact_validity(comp=elems, count=comps, use_pauling_test=True, include_alloys=True)
    except TypeError:
        raise TypeError(
            f"SMACT validity checker failed. Check that all elements {structure.composition} present in the structure are also present in smact.element_dictionary()."
        )
    # HOTFIX: decode error sometimes occurrs the first time the smact_validity function is called, but not after that
    except UnicodeDecodeError:
        return smact_validity(comp=elems, count=comps, use_pauling_test=True, include_alloys=True)


def smact_validity(
    comp: tuple[int, ...] | tuple[str, ...],
    count: tuple[int, ...],
    use_pauling_test: bool = True,
    include_alloys: bool = True,
    include_cutoff: bool = False,
    use_element_symbol: bool = False,
) -> bool:
    """Computes SMACT validity.

    Args:
        comp: Tuple of atomic number or element names of elements in a crystal.
        count: Tuple of counts of elements in a crystal.
        use_pauling_test: Whether to use electronegativity test. That is, at least in one
            combination of oxidation states, the more positive the oxidation state of a site,
            the lower the electronegativity of the element for all pairs of sites.
        include_alloys: if True, returns True without checking charge balance or electronegativity
            if the crystal is an alloy (consisting only of metals) (default: True).
        include_cutoff: assumes valid crystal if the combination of oxidation states is more
            than 10^6 (default: False).

    Returns:
        True if the crystal is valid, False otherwise.
    """
    assert len(comp) == len(count)
    if use_element_symbol:
        elem_symbols = comp
    else:
        elem_symbols = tuple([str(Element.from_Z(Z=elem)) for elem in comp])  # type:ignore
    space = smact.element_dictionary(elem_symbols)
    smact_elems = [e[1] for e in space.items()]
    electronegs = [e.pauling_eneg for e in smact_elems]
    ox_combos = [e.oxidation_states for e in smact_elems]
    if len(set(elem_symbols)) == 1:
        return True
    if include_alloys:
        is_metal_list = [elem_s in smact.metals for elem_s in elem_symbols]
        if all(is_metal_list):
            return True

    threshold = np.max(count)
    compositions = []
    n_comb = np.prod([len(ls) for ls in ox_combos])
    # If the number of possible combinations is big, it'd take too much time to run the smact checker
    # In this case, we assume that at least one of the combinations is valid
    if n_comb > 1e6 and include_cutoff:
        return True
    for ox_states in itertools.product(*ox_combos):
        stoichs = [(c,) for c in count]
        # Test for charge balance
        cn_e, cn_r = smact.neutral_ratios(ox_states, stoichs=stoichs, threshold=threshold)
        # Electronegativity test
        if cn_e:
            if use_pauling_test:
                try:
                    electroneg_OK = pauling_test(ox_states, electronegs)
                except TypeError:
                    # if no electronegativity data, assume it is okay
                    electroneg_OK = True
            else:
                electroneg_OK = True
            if electroneg_OK:
                for ratio in cn_r:
                    compositions.append(tuple([elem_symbols, ox_states, ratio]))
    compositions = [(i[0], i[2]) for i in compositions]
    compositions = list(set(compositions))
    if len(compositions) > 0:
        return True
    else:
        return False


def structure_validity(structure: Structure, cutoff: float = 0.5) -> bool:
    dist_mat = structure.distance_matrix
    # Pad diagonal with a large number
    dist_mat = dist_mat + np.diag(np.ones(dist_mat.shape[0]) * (cutoff + 10.0))
    # Note: the threshold 0.1 comes from the CDVAE code
    # https://github.com/txie-93/cdvae/blob/f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea/scripts/eval_utils.py#L170
    if dist_mat.min() < cutoff or structure.volume < 0.1:
        return False
    else:
        return True


def parallel_run(func, args_list, num_workers: int = None):
    if num_workers is None:
        num_workers = mp.cpu_count()
    with mp.Pool(processes=num_workers) as pool:
        if isinstance(args_list[0], tuple):
            results = pool.starmap(func, args_list)
        else:
            results = pool.map(func, args_list)

    return results


def invalid_filter_reference(sample_struc, use_pool=True):
    """MatInvent's invalid_filter(..., return_mask=True)."""
    if use_pool:
        valid_comp = parallel_run(structure_validity, sample_struc)
        valid_struc = parallel_run(is_smact_valid, sample_struc)
    else:
        valid_comp = [structure_validity(s) for s in sample_struc]
        valid_struc = [is_smact_valid(s) for s in sample_struc]
    valid_cell = [
        max(list(s.lattice.abc)) < 25 for s in sample_struc
    ]
    mask = np.array(valid_comp) & np.array(valid_struc) & np.array(valid_cell)
    return mask
