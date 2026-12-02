//! `matinvent-rs`: Rust kernels for the CPU-side structure screening that
//! MatInvent runs on every batch of generated crystals
//! (`pipeline/filters/opt_filter.py::invalid_filter`).
//!
//! * [`smact`]: SMACT charge-neutrality + Pauling electronegativity screen
//!   (MatterGen's `is_smact_valid`), an output-equivalent early-exit search.
//! * [`lattice`]: pymatgen-compatible LLL reduction and minimum-image
//!   distances (MatterGen's `structure_validity`), ported operation by operation.
//!
//! The Python extension module (feature `python`) exposes batched,
//! Rayon-parallel entry points over flat NumPy arrays. Geometry runs in two
//! stages so that the inverse of each LLL mapping can come from NumPy's own
//! `np.linalg.inv`, as in pymatgen: `lll_batch` returns the LLL matrices and
//! mappings, the Python wrapper inverts the mappings, and the validity
//! kernels take both.

#[rustfmt::skip] // generated, one element per line
pub mod element_data;
pub mod lattice;
pub mod smact;

use lattice::{Arith, LatticeError, Mat3, Pbc, Vec3};

/// Either of the two errors the reference can raise for one structure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FilterError {
    Lattice(LatticeError),
    Smact(smact::SmactError),
}

/// Per-structure outcome of `invalid_filter`, keeping both error sources so
/// the batch can report them in the reference's order.
pub struct FilterOutcome {
    pub lattice_err: Option<LatticeError>,
    pub smact: Result<bool, smact::SmactError>,
    pub keep: bool,
}

/// The fallible part of `structure_validity` once the LLL reduction and the
/// inverse of its mapping are known: an earlier error (`status`) wins, then
/// an empty structure (a `ValueError`, as pymatgen's shape mismatch in `np.dot`).
pub fn prepare(
    status: Option<LatticeError>,
    lll: &Mat3,
    lll_inv: &Mat3,
    frac: &[Vec3],
    ar: &Arith,
) -> Result<Pbc, LatticeError> {
    if let Some(e) = status {
        return Err(e);
    }
    if frac.is_empty() {
        return Err(LatticeError::Empty);
    }
    Ok(Pbc::from_lll(lll, lll_inv, frac, ar))
}

/// One structure of MatInvent's `invalid_filter`:
/// `structure_validity & is_smact_valid & (max(abc) < 25)`.
///
/// The Python runs `structure_validity` over the whole batch, then
/// `is_smact_valid` over the whole batch, so any structure-validity error
/// (NaN/singular lattice, empty structure) surfaces before any SMACT error.
/// We therefore always run the fallible parts of both checks, and only skip
/// the O(N^2) distance scan when the answer is already `false`. `volume_ok`
/// and `abc_ok` are the two cell checks, already decided (see
/// [`lattice::volume_ok`]).
pub fn invalid_filter_one(
    prepared: Result<Pbc, LatticeError>,
    volume_ok: bool,
    abc_ok: bool,
    atomic_numbers: &[i64],
    cutoff: f64,
) -> FilterOutcome {
    let smact = smact::is_smact_valid(atomic_numbers);
    let (lattice_err, keep) = match (&prepared, &smact) {
        (Err(e), _) => (Some(*e), false),
        (Ok(_), Err(_)) => (None, false),
        (Ok(p), Ok(sm)) => (None, *sm && abc_ok && volume_ok && p.distances_ok(cutoff)),
    };
    FilterOutcome {
        lattice_err,
        smact,
        keep,
    }
}

/// Resolve a batch of outcomes into a mask, raising the first
/// structure-validity error, else the first SMACT error (by index).
pub fn resolve_batch(outcomes: Vec<FilterOutcome>) -> Result<Vec<bool>, FilterError> {
    if let Some(e) = outcomes.iter().find_map(|o| o.lattice_err) {
        return Err(FilterError::Lattice(e));
    }
    if let Some(e) = outcomes
        .iter()
        .find_map(|o| o.smact.as_ref().err().cloned())
    {
        return Err(FilterError::Smact(e));
    }
    Ok(outcomes.into_iter().map(|o| o.keep).collect())
}

#[cfg(feature = "python")]
mod python {
    use super::*;
    use lattice::{Sum2, Sum3, SUM2_MODELS, SUM3_MODELS};
    use numpy::ndarray::{ArrayView2, ArrayView3, Axis};
    use numpy::{
        PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    };
    use pyo3::exceptions::{PyNameError, PyOverflowError, PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    pyo3::import_exception!(numpy.linalg, LinAlgError);

    /// Map errors to the exception classes the Python reference raises.
    fn lattice_err(e: LatticeError) -> PyErr {
        match e {
            LatticeError::InfInLll | LatticeError::IntOverflow => {
                PyOverflowError::new_err(e.to_string())
            }
            LatticeError::LstsqFailed | LatticeError::SingularMapping => {
                LinAlgError::new_err(e.to_string())
            }
            LatticeError::ObjectCast => PyTypeError::new_err(e.to_string()),
            _ => PyValueError::new_err(e.to_string()),
        }
    }

    fn smact_err(e: smact::SmactError) -> PyErr {
        match e {
            // smact.Element(sym) raises NameError (MatterGen only catches TypeError).
            smact::SmactError::UnknownElement(_) => PyNameError::new_err(e.to_string()),
            // pymatgen Element.from_Z / zip(*[]) raise ValueError.
            _ => PyValueError::new_err(e.to_string()),
        }
    }

    fn filter_err(e: FilterError) -> PyErr {
        match e {
            FilterError::Lattice(l) => lattice_err(l),
            FilterError::Smact(s) => smact_err(s),
        }
    }

    /// `(volume, norm, coef1, coef2, back2, rhs, frac, frac1, nep50)`: indices into
    /// `SUM3_MODELS` / `SUM2_MODELS` (as measured by the Python wrapper).
    type ArithTuple = (usize, usize, usize, usize, usize, usize, usize, usize, bool);

    fn arith_from(t: Option<ArithTuple>) -> PyResult<Arith> {
        let Some((volume, norm, coef1, coef2, back2, rhs, frac, frac1, nep50)) = t else {
            return Ok(Arith::default());
        };
        let s3 = |i: usize| -> PyResult<Sum3> {
            SUM3_MODELS
                .get(i)
                .copied()
                .ok_or_else(|| PyValueError::new_err(format!("unknown 3-term model {i}")))
        };
        let s2 = |i: usize| -> PyResult<Sum2> {
            SUM2_MODELS
                .get(i)
                .copied()
                .ok_or_else(|| PyValueError::new_err(format!("unknown 2-term model {i}")))
        };
        Ok(Arith {
            volume: s3(volume)?,
            norm: s3(norm)?,
            coef1: s3(coef1)?,
            coef2: s3(coef2)?,
            back2: s2(back2)?,
            rhs: s3(rhs)?,
            frac: s3(frac)?,
            frac1: s3(frac1)?,
            nep50,
        })
    }

    fn mat3(view: ArrayView2<'_, f64>, what: &str) -> PyResult<Mat3> {
        if view.shape() != [3, 3] {
            return Err(PyValueError::new_err(format!(
                "{what} must have shape (3, 3)"
            )));
        }
        let mut m = [[0.0; 3]; 3];
        for (i, row) in m.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                *v = view[[i, j]];
            }
        }
        Ok(m)
    }

    fn mats(view: ArrayView3<'_, f64>, what: &str) -> PyResult<Vec<Mat3>> {
        if view.shape()[1] != 3 || view.shape()[2] != 3 {
            return Err(PyValueError::new_err(format!(
                "{what} must have shape (B, 3, 3)"
            )));
        }
        (0..view.shape()[0])
            .map(|s| mat3(view.index_axis(Axis(0), s), what))
            .collect()
    }

    fn rows3(view: ArrayView2<'_, f64>, what: &str) -> PyResult<Vec<Vec3>> {
        if view.shape()[1] != 3 {
            return Err(PyValueError::new_err(format!(
                "{what} must have shape (N, 3)"
            )));
        }
        // Index through the view so any memory layout (C, Fortran, strided) is read correctly.
        Ok((0..view.shape()[0])
            .map(|i| [view[[i, 0]], view[[i, 1]], view[[i, 2]]])
            .collect())
    }

    fn offsets_from(num_atoms: &[i64]) -> PyResult<Vec<usize>> {
        let mut offsets = Vec::with_capacity(num_atoms.len() + 1);
        offsets.push(0usize);
        for &n in num_atoms {
            if n < 0 {
                return Err(PyValueError::new_err("num_atoms must be non-negative"));
            }
            let next = offsets
                .last()
                .unwrap()
                .checked_add(n as usize)
                .ok_or_else(|| PyValueError::new_err("sum(num_atoms) overflows"))?;
            offsets.push(next);
        }
        Ok(offsets)
    }

    /// The per-structure inputs of the geometry kernels: the LLL matrices,
    /// NumPy's inverses of the LLL mappings, the status left by `lll_batch`
    /// (plus the wrapper's "Singular matrix" marks), and the sites.
    struct Batch {
        lll: Vec<Mat3>,
        inv: Vec<Mat3>,
        status: Vec<Option<LatticeError>>,
        frac: Vec<Vec3>,
        offsets: Vec<usize>,
    }

    impl Batch {
        fn new(
            lll: &PyReadonlyArray3<'_, f64>,
            inverse: &PyReadonlyArray3<'_, f64>,
            status: &PyReadonlyArray1<'_, i8>,
            frac: &PyReadonlyArray2<'_, f64>,
            num_atoms: &PyReadonlyArray1<'_, i64>,
        ) -> PyResult<Self> {
            let lll = mats(lll.as_array(), "lll")?;
            let b = lll.len();
            let inv = mats(inverse.as_array(), "inverse")?;
            let status = status
                .as_array()
                .iter()
                .map(|&c| match c {
                    0 => Ok(None),
                    c => LatticeError::from_code(c)
                        .map(Some)
                        .ok_or_else(|| PyValueError::new_err(format!("unknown status code {c}"))),
                })
                .collect::<PyResult<Vec<_>>>()?;
            if inv.len() != b || status.len() != b {
                return Err(PyValueError::new_err(
                    "lll, inverse and status must have the same length B",
                ));
            }
            let na = num_atoms.as_array();
            if na.len() != b {
                return Err(PyValueError::new_err("num_atoms must have length B"));
            }
            let offsets = offsets_from(&na.to_vec())?;
            let f = rows3(frac.as_array(), "frac_coords")?;
            if f.len() != *offsets.last().unwrap() {
                return Err(PyValueError::new_err(
                    "frac_coords must have sum(num_atoms) rows",
                ));
            }
            Ok(Batch {
                lll,
                inv,
                status,
                frac: f,
                offsets,
            })
        }

        fn len(&self) -> usize {
            self.lll.len()
        }

        fn frac(&self, s: usize) -> &[Vec3] {
            &self.frac[self.offsets[s]..self.offsets[s + 1]]
        }

        fn prepare(&self, s: usize, ar: &Arith) -> Result<Pbc, LatticeError> {
            prepare(self.status[s], &self.lll[s], &self.inv[s], self.frac(s), ar)
        }
    }

    fn checks_for(flags: &PyReadonlyArray1<'_, i8>, b: usize, what: &str) -> PyResult<Vec<bool>> {
        let v = flags.as_array();
        if v.len() != b {
            return Err(PyValueError::new_err(format!("{what} must have length B")));
        }
        v.iter()
            .map(|&f| match f {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(PyValueError::new_err(format!(
                    "{what} must hold 0 or 1 (resolve -1 with NumPy first)"
                ))),
            })
            .collect()
    }

    fn atomic_numbers_for(z: &PyReadonlyArray1<'_, i64>, offsets: &[usize]) -> PyResult<Vec<i64>> {
        let zs = z.as_array().to_vec();
        if zs.len() != *offsets.last().unwrap() {
            return Err(PyValueError::new_err(
                "atomic_numbers must have length sum(num_atoms)",
            ));
        }
        Ok(zs)
    }

    /// PID of the process that owns Rayon's global thread pool.
    static RAYON_PID: AtomicU32 = AtomicU32::new(0);

    /// Rayon's global pool does not survive `fork()`: a child inherits the
    /// pool's bookkeeping but none of its worker threads, so parallel work
    /// queued there would never run. The first process to go parallel owns
    /// the pool; any forked descendant silently runs serially (same results).
    fn parallel_allowed() -> bool {
        let pid = std::process::id();
        match RAYON_PID.compare_exchange(0, pid, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => true,
            Err(owner) => owner == pid,
        }
    }

    fn run<T: Send>(
        py: Python<'_>,
        n: usize,
        parallel: bool,
        f: impl Fn(usize) -> T + Sync + Send,
    ) -> Vec<T> {
        let parallel = parallel && n > 1 && parallel_allowed();
        py.allow_threads(|| {
            if parallel {
                (0..n).into_par_iter().map(&f).collect()
            } else {
                (0..n).map(&f).collect()
            }
        })
    }

    fn to_array3<'py>(py: Python<'py>, v: Vec<Mat3>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let b = v.len();
        let flat: Vec<f64> = v.iter().flatten().flatten().copied().collect();
        PyArray1::from_vec(py, flat).reshape([b, 3, 3])
    }

    /// Stage 1: pymatgen `Lattice._calculate_lll()` for every lattice.
    /// Returns `(lll_matrix, lll_mapping, status)`; `status` is 0, or the code
    /// of the error the reference raises for that lattice (rows then NaN).
    #[pyfunction]
    #[pyo3(signature = (lattices, arith=None, parallel=true))]
    #[allow(clippy::type_complexity)]
    fn lll_batch<'py>(
        py: Python<'py>,
        lattices: PyReadonlyArray3<'py, f64>,
        arith: Option<ArithTuple>,
        parallel: bool,
    ) -> PyResult<(
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray3<f64>>,
        Bound<'py, PyArray1<i8>>,
    )> {
        let ar = arith_from(arith)?;
        let ls = mats(lattices.as_array(), "lattices")?;
        let out = run(py, ls.len(), parallel, |s| {
            lattice::calculate_lll(&ls[s], 0.75, &ar)
        });
        let nan = [[f64::NAN; 3]; 3];
        let mut lll = Vec::with_capacity(out.len());
        let mut map = Vec::with_capacity(out.len());
        let mut status = Vec::with_capacity(out.len());
        for r in out {
            match r {
                Ok((a, m)) => {
                    lll.push(a);
                    map.push(m);
                    status.push(0i8);
                }
                Err(e) => {
                    lll.push(nan);
                    map.push(nan);
                    status.push(e.code());
                }
            }
        }
        Ok((
            to_array3(py, lll)?,
            to_array3(py, map)?,
            PyArray1::from_vec(py, status),
        ))
    }

    /// The two cell checks, `volume >= 0.1` and `max(abc) < max_abc`, for every
    /// lattice: 1 or 0 when the answer does not depend on BLAS summation order,
    /// -1 when the caller must ask NumPy (see `lattice::volume_ok`).
    #[pyfunction]
    #[pyo3(signature = (lattices, arith=None, max_abc=25.0))]
    fn cell_checks<'py>(
        py: Python<'py>,
        lattices: PyReadonlyArray3<'py, f64>,
        arith: Option<ArithTuple>,
        max_abc: f64,
    ) -> PyResult<(Bound<'py, PyArray1<i8>>, Bound<'py, PyArray1<i8>>)> {
        let ar = arith_from(arith)?;
        let ls = mats(lattices.as_array(), "lattices")?;
        let code = |o: Option<bool>| o.map_or(-1i8, i8::from);
        let vol = ls
            .iter()
            .map(|m| code(lattice::volume_ok(m, &ar)))
            .collect();
        let abc = ls
            .iter()
            .map(|m| code(lattice::abc_ok(m, max_abc)))
            .collect();
        Ok((PyArray1::from_vec(py, vol), PyArray1::from_vec(py, abc)))
    }

    /// Stage 2: boolean mask identical to MatInvent's
    /// `invalid_filter(..., return_mask=True)`.
    #[pyfunction]
    #[pyo3(signature = (lll, inverse, status, volume_ok, abc_ok, frac_coords, atomic_numbers, num_atoms,
                        arith=None, cutoff=0.5, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn invalid_filter_mask<'py>(
        py: Python<'py>,
        lll: PyReadonlyArray3<'py, f64>,
        inverse: PyReadonlyArray3<'py, f64>,
        status: PyReadonlyArray1<'py, i8>,
        volume_ok: PyReadonlyArray1<'py, i8>,
        abc_ok: PyReadonlyArray1<'py, i8>,
        frac_coords: PyReadonlyArray2<'py, f64>,
        atomic_numbers: PyReadonlyArray1<'py, i64>,
        num_atoms: PyReadonlyArray1<'py, i64>,
        arith: Option<ArithTuple>,
        cutoff: f64,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let ar = arith_from(arith)?;
        let b = Batch::new(&lll, &inverse, &status, &frac_coords, &num_atoms)?;
        let vol = checks_for(&volume_ok, b.len(), "volume_ok")?;
        let abc = checks_for(&abc_ok, b.len(), "abc_ok")?;
        let z = atomic_numbers_for(&atomic_numbers, &b.offsets)?;
        let out = run(py, b.len(), parallel, |s| {
            let zs = &z[b.offsets[s]..b.offsets[s + 1]];
            invalid_filter_one(b.prepare(s, &ar), vol[s], abc[s], zs, cutoff)
        });
        let mask = resolve_batch(out).map_err(filter_err)?;
        Ok(PyArray1::from_vec(py, mask))
    }

    /// Stage 2: MatterGen `structure_validity` for a batch.
    #[pyfunction]
    #[pyo3(signature = (lll, inverse, status, volume_ok, frac_coords, num_atoms, arith=None, cutoff=0.5, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn structure_validity_batch<'py>(
        py: Python<'py>,
        lll: PyReadonlyArray3<'py, f64>,
        inverse: PyReadonlyArray3<'py, f64>,
        status: PyReadonlyArray1<'py, i8>,
        volume_ok: PyReadonlyArray1<'py, i8>,
        frac_coords: PyReadonlyArray2<'py, f64>,
        num_atoms: PyReadonlyArray1<'py, i64>,
        arith: Option<ArithTuple>,
        cutoff: f64,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let ar = arith_from(arith)?;
        let b = Batch::new(&lll, &inverse, &status, &frac_coords, &num_atoms)?;
        let vol = checks_for(&volume_ok, b.len(), "volume_ok")?;
        let out = run(py, b.len(), parallel, |s| {
            b.prepare(s, &ar).map(|p| vol[s] && p.distances_ok(cutoff))
        });
        let mask = out
            .into_iter()
            .collect::<Result<Vec<bool>, _>>()
            .map_err(lattice_err)?;
        Ok(PyArray1::from_vec(py, mask))
    }

    /// Stage 2: `min(distance_matrix + diag(cutoff + 10))` per structure (for testing).
    #[pyfunction]
    #[pyo3(signature = (lll, inverse, status, frac_coords, num_atoms, arith=None, cutoff=0.5, parallel=true))]
    #[allow(clippy::too_many_arguments)]
    fn padded_min_distance_batch<'py>(
        py: Python<'py>,
        lll: PyReadonlyArray3<'py, f64>,
        inverse: PyReadonlyArray3<'py, f64>,
        status: PyReadonlyArray1<'py, i8>,
        frac_coords: PyReadonlyArray2<'py, f64>,
        num_atoms: PyReadonlyArray1<'py, i64>,
        arith: Option<ArithTuple>,
        cutoff: f64,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let ar = arith_from(arith)?;
        let b = Batch::new(&lll, &inverse, &status, &frac_coords, &num_atoms)?;
        let out = run(py, b.len(), parallel, |s| {
            b.prepare(s, &ar)
                .and_then(|p| p.padded_min_distance(cutoff))
        });
        let v = out
            .into_iter()
            .collect::<Result<Vec<f64>, _>>()
            .map_err(lattice_err)?;
        Ok(PyArray1::from_vec(py, v))
    }

    /// Stage 2: full pymatgen-style distance matrix of one structure, flattened (for testing).
    #[pyfunction]
    #[pyo3(signature = (lll, inverse, frac_coords, arith=None))]
    fn distance_matrix<'py>(
        py: Python<'py>,
        lll: PyReadonlyArray2<'py, f64>,
        inverse: PyReadonlyArray2<'py, f64>,
        frac_coords: PyReadonlyArray2<'py, f64>,
        arith: Option<ArithTuple>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let ar = arith_from(arith)?;
        let l = mat3(lll.as_array(), "lll")?;
        let inv = mat3(inverse.as_array(), "inverse")?;
        let frac = rows3(frac_coords.as_array(), "frac_coords")?;
        Ok(PyArray1::from_vec(
            py,
            Pbc::from_lll(&l, &inv, &frac, &ar).distance_matrix(),
        ))
    }

    /// Raise the reference's exception for the first non-zero status code.
    #[pyfunction]
    fn check_status(status: PyReadonlyArray1<'_, i8>) -> PyResult<()> {
        for &c in status.as_array().iter() {
            if c != 0 {
                let e = LatticeError::from_code(c)
                    .ok_or_else(|| PyValueError::new_err(format!("unknown status code {c}")))?;
                return Err(lattice_err(e));
            }
        }
        Ok(())
    }

    /// Every modelled 3-term summation order of `x . y`, in `SUM3_MODELS` order.
    #[pyfunction]
    fn sum3_candidates(x: [f64; 3], y: [f64; 3]) -> Vec<f64> {
        SUM3_MODELS.iter().map(|m| m.dot(&x, &y)).collect()
    }

    /// Every modelled order of `b0 u0 + b1 u1`, in `SUM2_MODELS` order.
    #[pyfunction]
    fn sum2_candidates(b0: f64, u0: f64, b1: f64, u1: f64) -> Vec<f64> {
        SUM2_MODELS.iter().map(|m| m.dot(b0, u0, b1, u1)).collect()
    }

    /// MatterGen `is_smact_valid` for a batch (flat atomic numbers + counts).
    #[pyfunction]
    #[pyo3(signature = (atomic_numbers, num_atoms, parallel=true))]
    fn smact_validity_batch<'py>(
        py: Python<'py>,
        atomic_numbers: PyReadonlyArray1<'py, i64>,
        num_atoms: PyReadonlyArray1<'py, i64>,
        parallel: bool,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let offsets = offsets_from(&num_atoms.as_array().to_vec())?;
        let z = atomic_numbers_for(&atomic_numbers, &offsets)?;
        let out = run(py, offsets.len() - 1, parallel, |s| {
            smact::is_smact_valid(&z[offsets[s]..offsets[s + 1]])
        });
        let mask = out
            .into_iter()
            .collect::<Result<Vec<bool>, _>>()
            .map_err(smact_err)?;
        Ok(PyArray1::from_vec(py, mask))
    }

    #[pymodule]
    fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(lll_batch, m)?)?;
        m.add_function(wrap_pyfunction!(cell_checks, m)?)?;
        m.add_function(wrap_pyfunction!(invalid_filter_mask, m)?)?;
        m.add_function(wrap_pyfunction!(structure_validity_batch, m)?)?;
        m.add_function(wrap_pyfunction!(padded_min_distance_batch, m)?)?;
        m.add_function(wrap_pyfunction!(distance_matrix, m)?)?;
        m.add_function(wrap_pyfunction!(check_status, m)?)?;
        m.add_function(wrap_pyfunction!(sum3_candidates, m)?)?;
        m.add_function(wrap_pyfunction!(sum2_candidates, m)?)?;
        m.add_function(wrap_pyfunction!(smact_validity_batch, m)?)?;
        m.add(
            "SUM3_MODELS",
            SUM3_MODELS.iter().map(|s| s.name()).collect::<Vec<_>>(),
        )?;
        m.add(
            "SUM2_MODELS",
            SUM2_MODELS.iter().map(|s| s.name()).collect::<Vec<_>>(),
        )?;
        m.add("STATUS_SINGULAR", LatticeError::SingularMapping.code())?;
        m.add("SMACT_DATA_VERSION", crate::element_data::SMACT_VERSION)?;
        m.add("__version__", env!("CARGO_PKG_VERSION"))?;
        Ok(())
    }
}
