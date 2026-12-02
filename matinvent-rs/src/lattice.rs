//! Port of the pymatgen (2024.10.29) code path behind
//! `Structure.distance_matrix` and `Lattice.volume`, used by MatterGen's
//! `structure_validity` (min interatomic distance >= 0.5 Å, volume >= 0.1 Å^3).
//!
//! Call chain mirrored here:
//! `Structure.distance_matrix`
//!   -> `Lattice.get_all_distances(fc, fc)`
//!   -> `coord_cython.pbc_shortest_vectors(lattice, fc, fc, return_d2=True)`
//!        which (for a fully periodic lattice) maps the fractional coordinates
//!        into the LLL-reduced basis (`Lattice._calculate_lll`, delta = 0.75,
//!        then `np.linalg.inv` of the LLL mapping), wraps them with
//!        Python-semantics `% 1`, and takes the minimum over the 27 images
//!        {-1, 0, 1}^3.
//!
//! ## How close to pymatgen is this?
//!
//! The Cython loops (`dot_2d`, `dot_2d_mod`, the 27-image minimum) are
//! reproduced operation for operation as compiled in the x86-64 manylinux
//! wheel, which uses no FMA (Apple-clang arm64 builds contract some of them
//! into `fmadd`). The NumPy calls are where builds differ:
//!
//! * `np.dot` on 3-vectors and small matrices goes through BLAS, and the
//!   order in which the kernel adds the three products (and whether it fuses
//!   them with FMA) depends on the OpenBLAS version and the CPU. NumPy 2.1's
//!   OpenBLAS on an AVX2/AVX-512 x86-64 uses the FMA chain
//!   `fma(x2, y2, fma(x1, y1, x0 * y0))`; NumPy 1.26's uses plain sums, and
//!   for contiguous vectors two SIMD lanes, `(x0 y0 + x2 y2) + x1 y1`. Every
//!   call site therefore takes its summation order from an [`Arith`] profile,
//!   which the Python wrapper measures against the running NumPy at first
//!   use (`matinvent_rs.blas_profile()`).
//! * `np.linalg.lstsq` (one branch of the LLL loop) is reproduced step by
//!   step from LAPACK `dgelsd`/`dlalsd` for the 2x2 diagonal system it
//!   solves: the pre-scaling, the reciprocal scalings, the `rcond`
//!   truncation and the way NaN/inf propagate ([`lstsq_diag2`]).
//! * `np.linalg.inv` of the LLL mapping is not emulated at all: the Python
//!   wrappers call NumPy's own `np.linalg.inv` on the mappings this module
//!   returns, so the inverse (and the "Singular matrix" error) is exactly
//!   pymatgen's on every platform. The Rust-only API ([`Pbc::new`]) uses the
//!   exact integer inverse instead ([`exact_inverse`]).
//!
//! With a matching profile the LLL basis and the distance matrix are
//! bitwise identical to pymatgen's in the vast majority of cases (see
//! `tests/test_consistency.py`). Where a kernel's rounding is not one of the
//! modelled orders, a last-bit difference can still flip `round()` at an
//! exact half-integer Gram–Schmidt coefficient (common for bcc/fcc/
//! rhombohedral primitive cells) and pick a different, equally valid LLL
//! basis; distances then agree to ~1e-15 relative.
//!
//! ## Errors
//!
//! Where the Python reference raises, we return `Err` and the binding raises
//! the same exception class:
//! * a non-finite Gram–Schmidt coefficient (NaN/inf lattice): `round()`
//!   raises `ValueError` (NaN) or `OverflowError` (inf);
//! * a non-finite Gram–Schmidt norm in the `lstsq` branch: LAPACK fails,
//!   `LinAlgError` ("SVD did not converge ..."). A non-finite right-hand side
//!   only turns the solution into NaN/inf, so the next `round()` raises;
//! * a size-reduction coefficient that NumPy cannot combine with the arrays:
//!   under NumPy 2 (NEP 50), a coefficient outside int64 against basis
//!   vector 0 (`q * np.array([1])`) raises `OverflowError`; under NumPy 1's
//!   value-based casting, any coefficient outside [-2^63, 2^64) becomes an
//!   object array and the in-place subtraction raises a `TypeError`;
//! * an empty structure: `ValueError`. pymatgen fails in
//!   `np.dot(frac_coords, lll_inverse)` on the shape mismatch; only the class is
//!   reproduced, the message is that of `np.min` on a zero-size array.
//!
//! Known upstream limitations kept on purpose: the 27-image search on the
//! LLL basis is not guaranteed to find the true minimum image for
//! pathological cells; a site's distance to its *own* periodic image is never
//! checked (the diagonal is padded); NaN/inf *coordinates* give distances of
//! 1e50 (the Cython minimum starts at 1e100) and therefore pass. (When the
//! non-finite site is site 0, pymatgen 2024.10.29 instead dereferences an
//! unset index and segfaults; we return the same answer as for any other
//! site.)

pub type Mat3 = [[f64; 3]; 3];
pub type Vec3 = [f64; 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatticeError {
    /// `round(nan)` in pymatgen's LLL -> `ValueError`.
    NanInLll,
    /// `round(±inf)` in pymatgen's LLL -> `OverflowError`.
    InfInLll,
    /// The LLL loop did not terminate (pymatgen would loop or overflow).
    LllDidNotConverge,
    /// `np.linalg.lstsq` on a non-finite Gram–Schmidt norm
    /// -> `LinAlgError` ("SVD did not converge in Linear Least Squares").
    LstsqFailed,
    /// `np.linalg.inv(lll_mapping)` hits an exact zero pivot -> `LinAlgError`.
    SingularMapping,
    /// NumPy 2: `q * np.array([1])` with `q` outside int64 -> `OverflowError`.
    IntOverflow,
    /// NumPy 1: `a -= q * a` with `q` outside [-2^63, 2^64) -> `TypeError`.
    ObjectCast,
    /// A structure without sites -> `ValueError` (pymatgen: shape mismatch in
    /// `np.dot(frac_coords, lll_inverse)`; same class, different message).
    Empty,
}

impl LatticeError {
    /// Small integer code used to pass per-structure status through NumPy
    /// arrays (0 means "no error").
    pub fn code(self) -> i8 {
        match self {
            LatticeError::NanInLll => 1,
            LatticeError::InfInLll => 2,
            LatticeError::LllDidNotConverge => 3,
            LatticeError::LstsqFailed => 4,
            LatticeError::SingularMapping => 5,
            LatticeError::IntOverflow => 6,
            LatticeError::ObjectCast => 7,
            LatticeError::Empty => 8,
        }
    }

    pub fn from_code(code: i8) -> Option<Self> {
        Some(match code {
            1 => LatticeError::NanInLll,
            2 => LatticeError::InfInLll,
            3 => LatticeError::LllDidNotConverge,
            4 => LatticeError::LstsqFailed,
            5 => LatticeError::SingularMapping,
            6 => LatticeError::IntOverflow,
            7 => LatticeError::ObjectCast,
            8 => LatticeError::Empty,
            _ => return None,
        })
    }
}

impl std::fmt::Display for LatticeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LatticeError::NanInLll => write!(f, "cannot convert float NaN to integer (LLL reduction of a NaN/singular lattice)"),
            LatticeError::InfInLll => write!(f, "cannot convert float infinity to integer (LLL reduction of an inf/singular lattice)"),
            LatticeError::LllDidNotConverge => write!(f, "LLL reduction did not converge (degenerate lattice)"),
            LatticeError::LstsqFailed => write!(f, "SVD did not converge in Linear Least Squares"),
            LatticeError::SingularMapping => write!(f, "Singular matrix"),
            LatticeError::IntOverflow => write!(f, "Python int too large to convert to C long"),
            LatticeError::ObjectCast => write!(
                f,
                "Cannot cast ufunc 'subtract' output from dtype('O') to dtype('float64') with casting rule 'same_kind'"
            ),
            LatticeError::Empty => write!(f, "zero-size array to reduction operation minimum which has no identity"),
        }
    }
}

impl std::error::Error for LatticeError {}

// ------------------------------------------------------------- BLAS models

/// The order in which a BLAS kernel sums a 3-term dot product `x . y`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sum3 {
    /// `fma(x2, y2, fma(x1, y1, x0 y0))` (NumPy 2.1 OpenBLAS, x86-64 AVX2+).
    FmaChain,
    /// `(x0 y0 + x1 y1) + x2 y2` (no FMA, sequential).
    Plain,
    /// `(x0 y0 + x2 y2) + x1 y1` (two SIMD lanes, no FMA; NumPy 1.26
    /// OpenBLAS on contiguous vectors).
    Lanes,
    /// `fma(x2, y2, x0 y0) + x1 y1` (two lanes with FMA).
    FmaLanes,
    /// `fma(x0, y0, fma(x1, y1, x2 y2))` (reverse chain).
    FmaReverse,
}

pub const SUM3_MODELS: [Sum3; 5] = [
    Sum3::FmaChain,
    Sum3::Plain,
    Sum3::Lanes,
    Sum3::FmaLanes,
    Sum3::FmaReverse,
];

impl Sum3 {
    #[inline]
    pub fn dot(self, x: &Vec3, y: &Vec3) -> f64 {
        match self {
            Sum3::FmaChain => x[2].mul_add(y[2], x[1].mul_add(y[1], x[0] * y[0])),
            Sum3::Plain => (x[0] * y[0] + x[1] * y[1]) + x[2] * y[2],
            Sum3::Lanes => (x[0] * y[0] + x[2] * y[2]) + x[1] * y[1],
            Sum3::FmaLanes => x[2].mul_add(y[2], x[0] * y[0]) + x[1] * y[1],
            Sum3::FmaReverse => x[0].mul_add(y[0], x[1].mul_add(y[1], x[2] * y[2])),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Sum3::FmaChain => "fma_chain",
            Sum3::Plain => "plain",
            Sum3::Lanes => "lanes",
            Sum3::FmaLanes => "fma_lanes",
            Sum3::FmaReverse => "fma_reverse",
        }
    }
}

/// The order in which a 3x2 gemv computes one row, `b0 u0 + b1 u1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sum2 {
    /// `fma(b0, u0, b1 u1)` (NumPy 2.1 OpenBLAS `dgemv_t`, x86-64).
    FmaFirst,
    /// `fma(b1, u1, b0 u0)`.
    FmaSecond,
    /// `b0 u0 + b1 u1` (no FMA).
    Plain,
}

pub const SUM2_MODELS: [Sum2; 3] = [Sum2::FmaFirst, Sum2::FmaSecond, Sum2::Plain];

impl Sum2 {
    #[inline]
    pub fn dot(self, b0: f64, u0: f64, b1: f64, u1: f64) -> f64 {
        match self {
            Sum2::FmaFirst => b0.mul_add(u0, b1 * u1),
            Sum2::FmaSecond => b1.mul_add(u1, b0 * u0),
            Sum2::Plain => b0 * u0 + b1 * u1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Sum2::FmaFirst => "fma_first",
            Sum2::FmaSecond => "fma_second",
            Sum2::Plain => "plain",
        }
    }
}

/// The arithmetic of every NumPy call the reference makes, one entry per
/// call site (the BLAS kernel, and so its rounding, depends on the shapes
/// and strides involved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Arith {
    /// `Lattice.volume`: `np.dot(np.cross(m[0], m[1]), m[2])` (contiguous ddot).
    pub volume: Sum3,
    /// `np.dot(b[:, i], b[:, i])` (strided ddot): Gram–Schmidt norms, Lovász test.
    pub norm: Sum3,
    /// `np.dot(a[:, 1].T, b[:, :1])` (mixed-stride ddot): coefficient u[1, 0].
    pub coef1: Sum3,
    /// `np.dot(a[:, 2].T, b[:, :2])` (gemv): coefficients u[2, :2].
    pub coef2: Sum3,
    /// `np.dot(b[:, :2], u[2, :2].T)` (3x2 gemv) in the Gram–Schmidt update.
    pub back2: Sum2,
    /// `np.dot(a[:, 2:3].T, b[:, 0:2])`: right-hand side of the `lstsq` branch.
    pub rhs: Sum3,
    /// `np.dot(frac_coords, lll_inverse)` in `get_lll_frac_coords` for two or
    /// more sites (gemm).
    pub frac: Sum3,
    /// The same product for a single site: NumPy calls gemv instead of gemm,
    /// and some OpenBLAS kernels (Haswell, Zen) sum it in a different order.
    pub frac1: Sum3,
    /// NumPy >= 2 promotion rules (NEP 50) rather than value-based casting.
    pub nep50: bool,
}

impl Arith {
    /// NumPy 2.x OpenBLAS wheels on an x86-64 CPU with FMA.
    pub const NUMPY2_X86_64: Arith = Arith {
        volume: Sum3::FmaChain,
        norm: Sum3::FmaChain,
        coef1: Sum3::FmaChain,
        coef2: Sum3::FmaChain,
        back2: Sum2::FmaFirst,
        rhs: Sum3::FmaChain,
        frac: Sum3::FmaChain,
        frac1: Sum3::FmaChain,
        nep50: true,
    };

    /// NumPy 1.26 OpenBLAS wheels on an x86-64 CPU with AVX-512.
    pub const NUMPY1_X86_64: Arith = Arith {
        volume: Sum3::Lanes,
        norm: Sum3::Plain,
        coef1: Sum3::Plain,
        coef2: Sum3::Plain,
        back2: Sum2::Plain,
        rhs: Sum3::Plain,
        frac: Sum3::Plain,
        frac1: Sum3::Plain,
        nep50: false,
    };
}

impl Default for Arith {
    fn default() -> Self {
        Arith::NUMPY2_X86_64
    }
}

// ------------------------------------------------------------ small helpers

/// Python float `%` (sign follows the divisor), as generated by Cython with
/// `cdivision=False`: `r = fmod(a, b); if r != 0 and (r < 0) != (b < 0): r += b`.
#[inline]
pub fn py_mod1(a: f64) -> f64 {
    let mut r = a % 1.0; // Rust `%` on f64 is C fmod
    if r != 0.0 && r < 0.0 {
        r += 1.0;
    }
    r
}

/// `Lattice.volume`: `abs(np.dot(np.cross(m[0], m[1]), m[2]))`.
/// `np.cross` is element-wise (multiply, then subtract; no FMA).
pub fn volume(m: &Mat3, ar: &Arith) -> f64 {
    let a = &m[0];
    let b = &m[1];
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    ar.volume.dot(&c, &m[2]).abs()
}

/// `Lattice.volume >= 0.1`, when that answer does not depend on how BLAS sums
/// the final dot product; `None` otherwise.
///
/// NumPy's `np.dot` of the cross product with `m[2]` picks its kernel by the
/// memory layout of the lattice array: NumPy 1.26's OpenBLAS sums
/// `(x0 y0 + x2 y2) + x1 y1` when `m[2]` is contiguous and 16-byte aligned and
/// `(x0 y0 + x1 y1) + x2 y2` when it is strided (a Fortran-ordered matrix),
/// and the values carry no layout. Every summation order of three products,
/// with or without FMA, lands within 3u * sum|c_i m_i| of the exact sum
/// (Higham's gamma_3), so if our value is further than twice that from 0.1
/// every order gives the same verdict. Otherwise (degenerate cells whose
/// volume is pure cancellation, or a volume within a few ulps of 0.1) the
/// caller asks NumPy itself.
pub fn volume_ok(m: &Mat3, ar: &Arith) -> Option<bool> {
    let a = &m[0];
    let b = &m[1];
    let c = [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
    let v = ar.volume.dot(&c, &m[2]).abs();
    let s = (c[0] * m[2][0]).abs() + (c[1] * m[2][1]).abs() + (c[2] * m[2][2]).abs();
    let band = 8.0 * f64::EPSILON * s; // 16u * s >= 2 * gamma_3 * s with room for the rounding of s
    if !v.is_finite() || !band.is_finite() || (v - 0.1).abs() <= band {
        None
    } else {
        Some(v >= 0.1)
    }
}

/// `max(list(lattice.abc)) < limit`, when no summation order of the squared
/// lengths can change the answer; `None` otherwise (a basis vector within a
/// few ulps of `limit`), so the caller asks NumPy.
pub fn abc_ok(m: &Mat3, limit: f64) -> Option<bool> {
    let mx = max_abc(m);
    if mx.is_nan() || (mx - limit).abs() <= 8.0 * f64::EPSILON * limit {
        None
    } else {
        Some(mx < limit)
    }
}

/// `max(list(lattice.abc))` with Python's builtin `max` semantics (keep the
/// first element, replace only on `>`). `abc` is `sqrt(sum(m**2, axis=1))`,
/// element-wise squares and a plain sum.
pub fn max_abc(m: &Mat3) -> f64 {
    let abc = m.map(|r| (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt());
    let mut best = abc[0];
    for &x in &abc[1..] {
        if x > best {
            best = x;
        }
    }
    best
}

/// Python's `round()` on a NumPy float: banker's rounding, raising on NaN/inf.
#[inline]
fn py_round(x: f64) -> Result<f64, LatticeError> {
    if x.is_nan() {
        Err(LatticeError::NanInLll)
    } else if x.is_infinite() {
        Err(LatticeError::InfInLll)
    } else {
        Ok(x.round_ties_even())
    }
}

const TWO_63: f64 = 9_223_372_036_854_775_808.0;
const TWO_64: f64 = 18_446_744_073_709_551_616.0;

// ---------------------------------------------------------- LAPACK lstsq

/// `DLAMCH('S')`: safe minimum.
const SFMIN: f64 = f64::MIN_POSITIVE;
/// `DLAMCH('P')`: eps * base = 2^-52.
const PREC: f64 = f64::EPSILON;

/// LAPACK `DLASCL` with `TYPE = 'G'`: multiply `x` by `cto / cfrom` without
/// over/underflow, in the same steps (and so with the same roundings) as the
/// reference implementation. `cfrom` must be non-zero and not NaN.
fn dlascl(cfrom: f64, cto: f64, x: &mut [f64]) {
    let smlnum = SFMIN;
    let bignum = 1.0 / smlnum;
    let mut cfromc = cfrom;
    let mut ctoc = cto;
    loop {
        let cfrom1 = cfromc * smlnum;
        let mul;
        let done;
        if cfrom1 == cfromc {
            // cfromc is an inf: a signed zero for finite ctoc, NaN otherwise.
            mul = ctoc / cfromc;
            done = true;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                // ctoc is 0 or an inf: it is itself the factor.
                mul = ctoc;
                done = true;
                cfromc = 1.0;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != 0.0 {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if cto1.abs() > cfromc.abs() {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                done = true;
                if mul == 1.0 {
                    return;
                }
            }
        }
        for v in x.iter_mut() {
            *v *= mul;
        }
        if done {
            return;
        }
    }
}

/// `DLANGE('M')` of a 2-vector: max |x|, NaN if any entry is NaN.
fn max_abs_nan(x: &[f64; 2]) -> f64 {
    let (a, b) = (x[0].abs(), x[1].abs());
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// `np.linalg.lstsq(np.diag(m), p, rcond=None)[0]` for the 2x2 diagonal
/// system of pymatgen's LLL loop (`m` >= 0: squared Gram–Schmidt norms),
/// following LAPACK `dgelsd` -> `dlalsd` (N = 2 <= SMLSIZ: the `dlasdq`
/// path) step by step:
///
/// 1. `dgelsd` scales A (and B) into [SMLNUM, BIGNUM] with `dlascl` when
///    max|A| (max|B|) falls outside it; A = 0 gives x = 0.
/// 2. Bidiagonalising a diagonal matrix is the identity (all Householder
///    taus are 0), and the SVD of a non-negative diagonal only permutes it.
/// 3. `dlalsd` scales d by 1/max(d); components with d_i <= rcond * max(d)
///    (rcond = 2 eps, NumPy's default for a 2x2 system) are set to 0, the
///    others become `b_i * (1/d_i)`.
/// 4. The permutation is undone with a `dgemm` (1 * w_i + 0 * w_j), which
///    turns a component into NaN when the *other* one is not finite.
/// 5. The scalings of steps 3 and 1 are undone, again with `dlascl`.
///
/// A non-finite diagonal makes the SVD fail (`LinAlgError`).
pub fn lstsq_diag2(m: [f64; 2], p: [f64; 2]) -> Result<[f64; 2], LatticeError> {
    let smlnum = SFMIN / PREC; // 2^-970
    let bignum = 1.0 / smlnum; // 2^970
    let rcnd = 2.0 * PREC; // np.finfo(float).eps * max(M, N)

    let mut d = m;
    let mut b = p;

    let anrm = max_abs_nan(&d);
    if anrm.is_nan() {
        return Err(LatticeError::LstsqFailed);
    }
    let iascl = if anrm > 0.0 && anrm < smlnum {
        dlascl(anrm, smlnum, &mut d);
        1
    } else if anrm > bignum {
        dlascl(anrm, bignum, &mut d);
        2
    } else if anrm == 0.0 {
        return Ok([0.0, 0.0]);
    } else {
        0
    };
    if !(d[0].is_finite() && d[1].is_finite()) {
        return Err(LatticeError::LstsqFailed);
    }

    let bnrm = max_abs_nan(&b);
    let ibscl = if bnrm > 0.0 && bnrm < smlnum {
        dlascl(bnrm, smlnum, &mut b);
        1
    } else if bnrm > bignum {
        dlascl(bnrm, bignum, &mut b);
        2
    } else {
        0
    };

    // dlalsd
    let orgnrm = d[0].max(d[1]);
    dlascl(orgnrm, 1.0, &mut d);
    let tol = rcnd * d[0].max(d[1]);
    let mut w = [0.0; 2];
    for i in 0..2 {
        if d[i] > tol {
            let mut t = [b[i]];
            dlascl(d[i], 1.0, &mut t);
            w[i] = t[0];
        }
    }
    let mix = |own: f64, other: f64| if other.is_finite() { own } else { f64::NAN };
    let mut x = [mix(w[0], w[1]), mix(w[1], w[0])];
    dlascl(orgnrm, 1.0, &mut x);

    match iascl {
        1 => dlascl(anrm, smlnum, &mut x),
        2 => dlascl(anrm, bignum, &mut x),
        _ => {}
    }
    match ibscl {
        1 => dlascl(smlnum, bnrm, &mut x),
        2 => dlascl(bignum, bnrm, &mut x),
        _ => {}
    }
    Ok(x)
}

// ------------------------------------------------------------------- LLL

/// `Lattice._calculate_lll(delta)`; returns `(lll_matrix, lll_mapping)` with
/// the same orientation as pymatgen (rows are basis vectors).
///
/// Variables follow the Python source: `a[i]` is column `i` of `a` (= basis
/// vector `i`), `b[i]` the Gram–Schmidt vectors, `u` the GS coefficients,
/// `m` their squared norms, `map[i]` column `i` of `mapping`.
pub fn calculate_lll(matrix: &Mat3, delta: f64, ar: &Arith) -> Result<(Mat3, Mat3), LatticeError> {
    let mut a: [Vec3; 3] = *matrix;
    let mut b: [Vec3; 3] = [[0.0; 3]; 3];
    let mut u: Mat3 = [[0.0; 3]; 3];
    let mut m: Vec3 = [0.0; 3];

    b[0] = a[0];
    m[0] = ar.norm.dot(&b[0], &b[0]);
    for i in 1..3 {
        gs_update(&a, &mut b, &mut u, &mut m, i, ar);
    }

    let mut map: [Vec3; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut k: usize = 2; // 1-based, as in the Python
    let mut guard = 0usize;
    while k <= 3 {
        guard += 1;
        if guard > 100_000 {
            return Err(LatticeError::LllDidNotConverge);
        }
        // Size reduction
        for i in (1..k).rev() {
            let q = py_round(u[k - 1][i - 1])?;
            if ar.nep50 {
                // uu = [1] is an int64 array when i == 1; under NEP 50 a
                // Python int q outside int64 cannot be combined with it.
                if i == 1 && !(-TWO_63..TWO_63).contains(&q) {
                    return Err(LatticeError::IntOverflow);
                }
            } else if !(-TWO_63..TWO_64).contains(&q) {
                // Value-based casting: no int64/uint64 holds q, so
                // `q * a[:, i-1]` is an object array and `a[:, k-1] -= ...`
                // cannot cast back to float64.
                return Err(LatticeError::ObjectCast);
            }
            if q != 0.0 {
                // NumPy element-wise ops: multiply, then subtract (no FMA).
                for r in 0..3 {
                    a[k - 1][r] -= q * a[i - 1][r];
                    map[k - 1][r] -= q * map[i - 1][r];
                }
                // uu = list(u[i-1, 0:i-1]) + [1]; u[k-1, 0:i] -= q * uu
                #[allow(clippy::needless_range_loop)] // mirrors the NumPy slice
                for j in 0..(i - 1) {
                    u[k - 1][j] -= q * u[i - 1][j];
                }
                u[k - 1][i - 1] -= q * 1.0;
            }
        }

        // Lovász condition
        let lhs = ar.norm.dot(&b[k - 1], &b[k - 1]);
        let rhs = (delta - u[k - 1][k - 2].abs().powi(2)) * ar.norm.dot(&b[k - 2], &b[k - 2]);
        if lhs >= rhs {
            k += 1;
        } else {
            a.swap(k - 1, k - 2);
            map.swap(k - 1, k - 2);
            for s in (k - 1)..(k + 1) {
                gs_update(&a, &mut b, &mut u, &mut m, s - 1, ar);
            }
            if k > 2 {
                k -= 1;
            } else {
                // k == 2: p = a[:, 2:3].T @ b[:, 0:2]; q = diag(m[0:2]);
                // u[2:3, 0:2] = lstsq(q.T, p.T, rcond=None)[0].T
                let p = [ar.rhs.dot(&a[2], &b[0]), ar.rhs.dot(&a[2], &b[1])];
                let x = lstsq_diag2([m[0], m[1]], p)?;
                u[2][0] = x[0];
                u[2][1] = x[1];
            }
        }
    }
    Ok((a, map))
}

/// Gram–Schmidt update of row `idx`, as in
/// `u[idx, :idx] = np.dot(a[:, idx].T, b[:, :idx]) / m[:idx]`,
/// `b[:, idx] = a[:, idx] - np.dot(b[:, :idx], u[idx, :idx].T)`,
/// `m[idx] = np.dot(b[:, idx], b[:, idx])`.
fn gs_update(a: &[Vec3; 3], b: &mut [Vec3; 3], u: &mut Mat3, m: &mut Vec3, idx: usize, ar: &Arith) {
    let coef = if idx == 1 { ar.coef1 } else { ar.coef2 };
    for j in 0..idx {
        u[idx][j] = coef.dot(&a[idx], &b[j]) / m[j];
    }
    let mut v = a[idx];
    for (r, vr) in v.iter_mut().enumerate() {
        // idx == 0: an empty product (0.0); idx == 1: one product, rounded once.
        let s = match idx {
            0 => 0.0,
            1 => b[0][r] * u[1][0],
            _ => ar.back2.dot(b[0][r], u[idx][0], b[1][r], u[idx][1]),
        };
        *vr -= s;
    }
    b[idx] = v;
    m[idx] = ar.norm.dot(&b[idx], &b[idx]);
}

/// Inverse of an LLL mapping for the Rust-only API ([`Pbc::new`]).
///
/// The mapping holds integers. While every entry is below 2^53 in magnitude
/// the cofactors and the determinant are computed exactly in `i128`
/// (checked), so a unimodular mapping gets its exact integer inverse (each
/// entry rounded once to f64). Otherwise this falls back to the f64
/// adjugate. Returns `None` when the determinant is exactly zero.
///
/// This is not what pymatgen computes (`np.linalg.inv`, an LU solve that
/// rounds): the Python wrappers pass NumPy's own inverse instead.
pub fn exact_inverse(m: &Mat3) -> Option<Mat3> {
    const LIM: f64 = 9_007_199_254_740_992.0; // 2^53
    if m.iter()
        .flatten()
        .all(|&x| x.fract() == 0.0 && x.abs() < LIM)
    {
        let a: [[i128; 3]; 3] = m.map(|r| r.map(|x| x as i128));
        let minor = |r0: usize, r1: usize, c0: usize, c1: usize| {
            a[r0][c0] * a[r1][c1] - a[r0][c1] * a[r1][c0]
        };
        // cof[i][j] = (-1)^(i+j) * minor(i, j); entries < 2^107, no overflow.
        let cof = [
            [minor(1, 2, 1, 2), -minor(1, 2, 0, 2), minor(1, 2, 0, 1)],
            [-minor(0, 2, 1, 2), minor(0, 2, 0, 2), -minor(0, 2, 0, 1)],
            [minor(0, 1, 1, 2), -minor(0, 1, 0, 2), minor(0, 1, 0, 1)],
        ];
        let det = a[0][0]
            .checked_mul(cof[0][0])
            .and_then(|s| {
                a[0][1]
                    .checked_mul(cof[0][1])
                    .and_then(|t| s.checked_add(t))
            })
            .and_then(|s| {
                a[0][2]
                    .checked_mul(cof[0][2])
                    .and_then(|t| s.checked_add(t))
            });
        if let Some(det) = det {
            if det == 0 {
                return None;
            }
            let mut inv = [[0.0; 3]; 3];
            for (i, row) in inv.iter_mut().enumerate() {
                for (j, v) in row.iter_mut().enumerate() {
                    let c = cof[j][i];
                    *v = match det {
                        1 => c as f64,
                        -1 => -(c as f64),
                        _ => c as f64 / det as f64,
                    };
                }
            }
            return Some(inv);
        }
    }
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let co00 = e * i - f * h;
    let co01 = -(d * i - f * g);
    let co02 = d * h - e * g;
    let det = a * co00 + b * co01 + c * co02;
    if det == 0.0 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [
            co00 * inv_det,
            -(b * i - c * h) * inv_det,
            (b * f - c * e) * inv_det,
        ],
        [
            co01 * inv_det,
            (a * i - c * g) * inv_det,
            -(a * f - c * d) * inv_det,
        ],
        [
            co02 * inv_det,
            -(a * h - b * g) * inv_det,
            (a * e - b * d) * inv_det,
        ],
    ])
}

// ------------------------------------------------------------- distances

/// Images {-1,0,1}^3 in the order of `coord_cython.images`.
const IMAGES: [[f64; 3]; 27] = {
    let mut out = [[0.0; 3]; 27];
    let mut idx = 0;
    let mut i = 0;
    while i < 3 {
        let mut j = 0;
        while j < 3 {
            let mut k = 0;
            while k < 3 {
                out[idx] = [i as f64 - 1.0, j as f64 - 1.0, k as f64 - 1.0];
                idx += 1;
                k += 1;
            }
            j += 1;
        }
        i += 1;
    }
    out
};

/// Prepared per-structure data: LLL-basis Cartesian positions and image shifts.
pub struct Pbc {
    pub cart: Vec<Vec3>,
    pub cart_im: [Vec3; 27],
}

impl Pbc {
    /// From pymatgen's `lll_matrix` and `lll_inverse` (`np.linalg.inv` of the
    /// LLL mapping, as NumPy computed it).
    pub fn from_lll(lll: &Mat3, lll_inv: &Mat3, frac: &[Vec3], ar: &Arith) -> Self {
        // get_lll_frac_coords: np.dot(frac, lll_inverse), gemm for n > 1 sites,
        // gemv for a single site.
        let order = if frac.len() == 1 { ar.frac1 } else { ar.frac };
        let cart = frac
            .iter()
            .map(|f| {
                let mut lf = [0.0; 3];
                for (j, lfj) in lf.iter_mut().enumerate() {
                    *lfj = order.dot(f, &[lll_inv[0][j], lll_inv[1][j], lll_inv[2][j]]);
                }
                // dot_2d_mod(fc, lat, out): o[i,j] = sum_k (fc[i,k] % 1) * lat[k,j] (Cython, no FMA)
                let mut o = [0.0; 3];
                for (j, oj) in o.iter_mut().enumerate() {
                    let mut s = 0.0;
                    for k in 0..3 {
                        s += py_mod1(lf[k]) * lll[k][j];
                    }
                    *oj = s;
                }
                o
            })
            .collect();
        let mut cart_im = [[0.0; 3]; 27];
        for (n, im) in IMAGES.iter().enumerate() {
            for j in 0..3 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += im[k] * lll[k][j];
                }
                cart_im[n][j] = s;
            }
        }
        Pbc { cart, cart_im }
    }

    /// Rust-only convenience: LLL reduction plus the exact inverse of the
    /// mapping ([`exact_inverse`]) instead of NumPy's.
    pub fn new(matrix: &Mat3, frac: &[Vec3], ar: &Arith) -> Result<Self, LatticeError> {
        let (lll, mapping) = calculate_lll(matrix, 0.75, ar)?;
        let inv = exact_inverse(&mapping).ok_or(LatticeError::SingularMapping)?;
        Ok(Pbc::from_lll(&lll, &inv, frac, ar))
    }

    /// Squared shortest PBC distance between sites `i` and `j`, exactly as the
    /// Cython loop computes `ds[i, j]` (strict `<`, starting from 1e100, so a
    /// NaN coordinate yields 1e100 rather than NaN).
    #[inline]
    pub fn d2(&self, i: usize, j: usize) -> f64 {
        let ci = &self.cart[i];
        let cj = &self.cart[j];
        let pre = [cj[0] - ci[0], cj[1] - ci[1], cj[2] - ci[2]];
        let mut best = 1e100;
        for im in &self.cart_im {
            let da = pre[0] + im[0];
            let db = pre[1] + im[1];
            let dc = pre[2] + im[2];
            let d = da * da + db * db + dc * dc;
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Full `Structure.distance_matrix` (row-major, n*n).
    pub fn distance_matrix(&self) -> Vec<f64> {
        let n = self.cart.len();
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[i * n + j] = self.d2(i, j).sqrt();
            }
        }
        out
    }

    /// `min(distance_matrix + diag(cutoff + 10))`; `Err(Empty)` without sites.
    pub fn padded_min_distance(&self, cutoff: f64) -> Result<f64, LatticeError> {
        let n = self.cart.len();
        if n == 0 {
            return Err(LatticeError::Empty);
        }
        let mut best = f64::INFINITY;
        for i in 0..n {
            for j in 0..n {
                let mut d = self.d2(i, j).sqrt();
                if i == j {
                    d += cutoff + 10.0;
                }
                if d < best {
                    best = d;
                }
            }
        }
        Ok(best)
    }

    /// The distance half of `structure_validity`: `not (dist_mat.min() < cutoff)`.
    ///
    /// Both triangles are scanned like the reference (no reliance on bitwise
    /// symmetry), stopping at the first offending pair (same boolean). The
    /// caller has already rejected empty structures.
    pub fn distances_ok(&self, cutoff: f64) -> bool {
        let n = self.cart.len();
        for i in 0..n {
            // Diagonal: d_ii + cutoff + 10. d_ii is 0 (or 1e50 for NaN input), and
            // the padded value is compared like any other entry.
            if self.d2(i, i).sqrt() + (cutoff + 10.0) < cutoff {
                return false;
            }
            for j in 0..n {
                if i != j && self.d2(i, j).sqrt() < cutoff {
                    return false;
                }
            }
        }
        true
    }
}

/// MatterGen `structure_validity(structure, cutoff)` for the Rust-only API
/// (exact inverse of the LLL mapping, see [`Pbc::new`]; the volume with the
/// profile's summation order, see [`volume_ok`]).
pub fn structure_validity(
    matrix: &Mat3,
    frac: &[Vec3],
    cutoff: f64,
    ar: &Arith,
) -> Result<bool, LatticeError> {
    let p = Pbc::new(matrix, frac, ar)?;
    if frac.is_empty() {
        return Err(LatticeError::Empty);
    }
    Ok(volume(matrix, ar) >= 0.1 && p.distances_ok(cutoff))
}

#[cfg(test)]
mod tests {
    use super::*;

    const AR: Arith = Arith::NUMPY2_X86_64;

    #[test]
    fn py_mod_matches_python() {
        assert_eq!(py_mod1(0.25), 0.25);
        assert_eq!(py_mod1(-0.25), 0.75);
        assert_eq!(py_mod1(1.0), 0.0);
        assert_eq!(py_mod1(-1.0), 0.0);
        // Python: (-1e-17) % 1 == 1.0
        assert_eq!(py_mod1(-1e-17), 1.0);
    }

    #[test]
    fn cubic_lll_is_identity() {
        let m = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]];
        let (lll, map) = calculate_lll(&m, 0.75, &AR).unwrap();
        assert_eq!(lll, m);
        assert_eq!(map, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    }

    #[test]
    fn rocksalt_nearest_neighbour() {
        // NaCl conventional cell, a = 5.64: Na-Cl = 2.82
        let a = 5.64;
        let m = [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]];
        let frac = vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]];
        let d = Pbc::new(&m, &frac, &AR)
            .unwrap()
            .padded_min_distance(0.5)
            .unwrap();
        assert!((d - 2.82).abs() < 1e-12);
        assert!(structure_validity(&m, &frac, 0.5, &AR).unwrap());
        let clash = vec![[0.0, 0.0, 0.0], [0.99, 0.0, 0.0]]; // 0.0564 Å through the boundary
        assert!(!structure_validity(&m, &clash, 0.5, &AR).unwrap());
    }

    #[test]
    fn tiny_volume_invalid() {
        let m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.05]];
        assert!(!structure_validity(&m, &[[0.0, 0.0, 0.0]], 0.5, &AR).unwrap());
    }

    #[test]
    fn errors_like_the_reference() {
        let nan = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, f64::NAN]];
        assert_eq!(
            structure_validity(&nan, &[[0.0; 3]], 0.5, &AR),
            Err(LatticeError::NanInLll)
        );
        let zero = [[0.0; 3], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]];
        assert!(structure_validity(&zero, &[[0.0; 3]], 0.5, &AR).is_err());
        let ok = [[5.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 5.0]];
        assert_eq!(
            structure_validity(&ok, &[], 0.5, &AR),
            Err(LatticeError::Empty)
        );
    }

    #[test]
    fn status_codes_round_trip() {
        for code in 1..=8 {
            assert_eq!(LatticeError::from_code(code).unwrap().code(), code);
        }
        assert_eq!(LatticeError::from_code(0), None);
    }

    #[test]
    fn lstsq_model_special_cases() {
        // A = 0: dgelsd zeroes B, whatever B holds.
        assert_eq!(
            lstsq_diag2([0.0, 0.0], [f64::NAN, 1.0]).unwrap(),
            [0.0, 0.0]
        );
        // Non-finite diagonal: the SVD fails.
        assert_eq!(
            lstsq_diag2([f64::INFINITY, 1.0], [1.0, 1.0]),
            Err(LatticeError::LstsqFailed)
        );
        assert_eq!(
            lstsq_diag2([f64::NAN, 1.0], [1.0, 1.0]),
            Err(LatticeError::LstsqFailed)
        );
        // rcond truncation: the tiny component is zero.
        assert_eq!(lstsq_diag2([1.0, 1e-17], [3.0, 5.0]).unwrap(), [3.0, 0.0]);
        // An inf right-hand side poisons both components, even a truncated one.
        let x = lstsq_diag2([1.0, 1e-17], [3.0, f64::INFINITY]).unwrap();
        assert!(x[0].is_nan() && x[1].is_nan());
        // A NaN right-hand side: the truncated slot is zeroed, the kept one NaN.
        let x = lstsq_diag2([1.0, 2.0], [f64::NAN, 4.0]).unwrap();
        assert!(x[0].is_nan() && x[1].is_nan());
    }

    #[test]
    fn cell_checks_defer_ties() {
        let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(volume_ok(&unit, &AR), Some(true));
        assert_eq!(abc_ok(&unit, 25.0), Some(true));
        // Volume exactly 0.1 and a vector exactly 25 Å: ask NumPy.
        let thin = [[0.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(volume_ok(&thin, &AR), None);
        let long = [[25.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(abc_ok(&long, 25.0), None);
        // A coplanar cell: its volume is rounding noise of size ~u * |a||b||c|,
        // far below 0.1 for a few-Å cell, but not for a 1e7 Å one.
        let flat = [[1.1, 2.3, 0.7], [0.3, -1.9, 2.2], [1.4, 0.4, 2.9]];
        assert_eq!(volume_ok(&flat, &AR), Some(false));
        let big_flat = flat.map(|r| r.map(|x| x * 1e7));
        assert_eq!(volume_ok(&big_flat, &AR), None);
        let tiny = [[0.05, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(volume_ok(&tiny, &AR), Some(false));
    }

    #[test]
    fn exact_inverse_is_exact() {
        // Unimodular with entries ~1e8: the f64 adjugate would not be exact.
        let big = 123_456_789.0;
        let m = [[1.0, big, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let inv = exact_inverse(&m).unwrap();
        assert_eq!(inv, [[1.0, -big, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let singular = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]];
        assert!(exact_inverse(&singular).is_none());
    }
}
