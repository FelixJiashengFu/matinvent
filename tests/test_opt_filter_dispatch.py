"""pipeline/filters/opt_filter.py must give the same answers with and without
matinvent-rs: same mask (values, dtype, shape) or the same exception class,
for invalid_filter and for OptFilter.relax_and_filter's validity mask, and it
must fall back to Python whenever the Rust kernels do not apply.

opt_filter imports torch, omegaconf, huggingface_hub and MatterGen at module
level; they are stubbed here. structure_validity / is_smact_valid come from
the verbatim MatterGen copies in matinvent-rs/tests, and the process pool is
replaced by a sequential map (same results, no fork).

    pytest -q tests/test_opt_filter_dispatch.py

Each comparison also checks that the Rust kernels actually ran when the
batch is supported (and did not when it is not), so a silent fallback to
Python cannot make the test pass.
"""
import importlib.util
import os
import sys
import types
import warnings

import numpy as np
import pytest

mrs = pytest.importorskip("matinvent_rs")

from pymatgen.core import IStructure, Lattice, Molecule, Structure  # noqa: E402
from pymatgen.core.periodic_table import DummySpecies, Species  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(REPO, "matinvent-rs", "tests"))
import reference_mattergen as ref  # noqa: E402
import structgen  # noqa: E402


def _stub(name, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    sys.modules[name] = m
    _STUBBED.add(name)
    return m


class _Unavailable:
    @staticmethod
    def is_available():
        return False


class _FakeEvaluator:
    available_metrics = []

    def __init__(self, n):
        self.is_novel = self.is_unique = self.is_stable = np.ones(n, bool)

    @classmethod
    def from_structures_and_energies(cls, structures, **kw):
        return cls(len(structures))

    def compute_metrics(self, metrics):
        return {}


def _load_opt_filter():
    """Import opt_filter with its heavy dependencies stubbed, then take the
    stubs out of sys.modules again so later tests in the session see the real
    packages (or their absence)."""
    before = set(sys.modules)
    try:
        return _exec_opt_filter()
    finally:
        for name in set(sys.modules) - before:
            if name in _STUBBED:
                del sys.modules[name]


_STUBBED = set()


def _exec_opt_filter():
    _stub("torch", cuda=_Unavailable, backends=types.SimpleNamespace(mps=_Unavailable), device=lambda d: d)
    _stub("omegaconf", OmegaConf=types.SimpleNamespace(create=lambda kw: kw))
    _stub("huggingface_hub", hf_hub_download=lambda **kw: None)
    for name in ["mattergen", "mattergen.evaluation", "mattergen.evaluation.reference",
                 "mattergen.evaluation.metrics", "mattergen.evaluation.utils"]:
        _stub(name)
    _stub("mattergen.evaluation.reference.reference_dataset_serializer", LMDBGZSerializer=object)
    _stub("mattergen.evaluation.metrics.evaluator", MetricsEvaluator=_FakeEvaluator)
    _stub("mattergen.evaluation.metrics.structure",
          structure_validity=ref.structure_validity, is_smact_valid=ref.is_smact_valid)
    _stub("mattergen.evaluation.utils.relaxation", relax_structures=None)
    _stub("mattergen.evaluation.utils.structure_matcher",
          DefaultDisorderedStructureMatcher=object, DefaultOrderedStructureMatcher=object)
    spec = importlib.util.spec_from_file_location(
        "_opt_filter_under_test", os.path.join(REPO, "pipeline", "filters", "opt_filter.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def seq_parallel_run(func, args_list, num_workers=None):
        if isinstance(args_list[0], tuple):
            return [func(*a) for a in args_list]
        return [func(a) for a in args_list]

    mod.parallel_run = seq_parallel_run
    return mod


opt_filter = _load_opt_filter()


def _optfilter():
    of = object.__new__(opt_filter.OptFilter)
    of.metrics, of.relax, of.silent, of.device = ["validity"], False, True, "cpu"
    of.structure_matcher = of.reference = None
    return of


def _outcome(fn):
    try:
        v = fn()
    except Exception as e:  # noqa: BLE001
        return ("exc", type(e))
    v = np.asarray(v)
    return ("ok", v.dtype, v.shape, v.tolist())


_RUST_ENTRY_POINTS = ["invalid_filter_mask_from_structures", "structure_validity_from_structures"]


def _both(fn, batch, monkeypatch):
    """Run ``fn`` through the dispatching code and through the Python path,
    and check that the Rust kernels really ran exactly when they should."""
    calls = []
    with monkeypatch.context() as m:
        for name in _RUST_ENTRY_POINTS:
            real = getattr(mrs, name)
            m.setattr(mrs, name, lambda *a, _real=real, **k: (calls.append(1), _real(*a, **k))[1])
        expect_rust = opt_filter._use_rust(batch)
        rust = _outcome(fn)
    assert bool(calls) == expect_rust, (expect_rust, len(calls))
    with monkeypatch.context() as m:
        m.setattr(opt_filter, "_use_rust", lambda s: False)
        py = _outcome(fn)
    return rust, py


def _same(rust, py):
    """Same mask (values, dtype, shape) or the same exception class. NumPy 1
    raises a private TypeError subclass where Rust raises TypeError."""
    if py[0] == "exc" and rust[0] == "exc" and rust[1] is TypeError and issubclass(py[1], TypeError):
        return True
    return rust == py


def _invalid(batch):
    return lambda: opt_filter.invalid_filter(list(range(len(batch))), batch, return_mask=True)


def _relax(batch):
    return lambda: _optfilter().relax_and_filter(batch, energies=[0.0] * len(batch))[0]


L = Lattice.cubic(4.0)
NACL = Structure(L, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
CLASH = Structure(L, ["Na", "Cl"], [[0, 0, 0], [0.01, 0, 0]])
NAN_LAT = Structure(Lattice([[np.nan, 0, 0], [0, 4, 0], [0, 0, 4]]), ["Na"], [[0, 0, 0]])
RF = Structure(L, ["Rf", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
DISORDERED = Structure(L, [{"Na": 0.5, "K": 0.5}, "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
SLAB = Structure(Lattice(L.matrix, pbc=(True, True, False)), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.95]])

SINGULAR = Structure(  # third vector a real combination of the first two: LinAlgError
    Lattice([[5.141089819249094, 2.5135770570813247, 0.8592997107156773],
             [-3.279493290287533, 0.011120887228895822, -0.5879948071217114],
             [4.180316283140232, 2.2448402956690883, 0.6937516066404352]]),
    ["Na", "Cl"], [[0.1, 0.2, 0.3], [0.6, 0.7, 0.8]])
HUGE_RATIO = Structure(  # LLL coefficient beyond int64: OverflowError (NumPy 2) / TypeError (NumPy 1)
    Lattice([[1e-19, 0, 0], [5, 5, 0], [0, 0, 1e18]]), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])

CASES = {
    "plain": [NACL, CLASH],
    "istructure": [IStructure.from_sites(NACL), IStructure.from_sites(CLASH)],
    "oxidation_states": [Structure(L, [Species("Na", 1), Species("Cl", -1)], NACL.frac_coords)],
    "big_cell": [Structure(Lattice.cubic(26.0), ["Na", "Cl"], NACL.frac_coords)],
    "transactinide": [RF],
    "dummy_species": [Structure(L, [DummySpecies("X"), "Cl"], NACL.frac_coords)],
    "no_sites": [Structure(L, [], [])],
    "nan_lattice": [NAN_LAT],
    "lattice_error_beats_smact_error": [RF, NAN_LAT],
    "singular_lattice": [NACL, SINGULAR],
    "huge_length_ratio": [HUGE_RATIO, NACL],
    "smact_error_beats_disorder": [RF, DISORDERED],
    "disordered_falls_back": [NACL, DISORDERED],
    "disordered_and_nan_lattice": [DISORDERED, NAN_LAT],
    "slab_falls_back": [SLAB],
    "molecule_falls_back": [Molecule(["Na", "Cl"], [[0, 0, 0], [0.1, 0, 0]])],
}


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.parametrize("path", ["invalid_filter", "relax_and_filter"])
def test_dispatch_matches_python(name, path, monkeypatch):
    monkeypatch.delenv("MATINVENT_RS", raising=False)
    batch = CASES[name]
    fn = (_invalid if path == "invalid_filter" else _relax)(batch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rust, py = _both(fn, batch, monkeypatch)
    assert _same(rust, py), (rust, py)


def test_unsupported_batches_take_the_python_path():
    assert opt_filter._use_rust([NACL, CLASH])
    assert not opt_filter._use_rust([])
    assert not opt_filter._use_rust([NACL, DISORDERED])
    assert not opt_filter._use_rust([SLAB])
    assert not opt_filter._use_rust(CASES["molecule_falls_back"])


@pytest.mark.parametrize("family", ["realistic", "edge", "symmetric", "hard_smact"])
def test_random_batches(family, monkeypatch):
    monkeypatch.delenv("MATINVENT_RS", raising=False)
    rng = np.random.default_rng(11)
    structs = structgen.FAMILIES[family](rng, 64)
    for k in range(0, 64, 16):
        batch = structs[k:k + 16]
        for fn in (_invalid(batch), _relax(batch)):
            rust, py = _both(fn, batch, monkeypatch)
            assert rust == py


def test_env_var_is_read_on_every_call(monkeypatch):
    monkeypatch.setenv("MATINVENT_RS", "0")
    assert not opt_filter._use_rust([NACL])
    monkeypatch.setenv("MATINVENT_RS", "1")
    assert opt_filter._use_rust([NACL])


def test_smact_version_mismatch_falls_back_with_one_warning(monkeypatch):
    monkeypatch.delenv("MATINVENT_RS", raising=False)
    monkeypatch.setattr(mrs, "SMACT_DATA_VERSION", "0.0.0-test")
    monkeypatch.setattr(opt_filter, "_rust_state", None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert not opt_filter._use_rust([NACL])
        assert not opt_filter._use_rust([NACL])
    assert [w.category for w in caught] == [RuntimeWarning]
    mask = opt_filter.invalid_filter([0, 1], [NACL, CLASH], return_mask=True)
    assert mask.tolist() == [True, False]
