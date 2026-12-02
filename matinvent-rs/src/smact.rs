//! Port of MatterGen's `is_smact_valid` / `smact_validity`
//! (microsoft/mattergen @ 5bb2b39, `mattergen/evaluation/metrics/structure.py`),
//! which MatInvent calls in `pipeline/filters/opt_filter.py::invalid_filter`.
//!
//! The Python reference enumerates the *full* Cartesian product of oxidation
//! states (`itertools.product`), runs `smact.neutral_ratios` and
//! `smact.screening.pauling_test` on every combination, collects all passing
//! combinations, de-duplicates them and finally only asks "is the list
//! non-empty?". The answer is therefore a pure existence question, so this
//! port returns as soon as one passing combination is found and prunes
//! branches that can no longer reach charge neutrality. Both changes are
//! exact: they never change the boolean.
//!
//! Semantics mirrored from SMACT 3.1.0:
//! * `smact.Element(sym)` raises `NameError` for unknown symbols (Z >= 104),
//!   pymatgen raises `ValueError` for Z outside 1..=118: we return `Err` and
//!   the binding raises the same exception class.
//! * a single distinct element -> `True` (checked *after* the element lookup).
//! * `include_alloys=True`: every element in `smact.metals` -> `True`.
//! * `neutral_ratios(ox, stoichs=[(c,) for c in counts])` keeps the ratio iff
//!   `sum(ox_i * c_i) == 0` and `gcd(c) == 1`.
//! * `eneg_states_test`: a pair fails if either electronegativity is `None`,
//!   or a cation is not strictly less electronegative than an anion
//!   (written with the same comparisons so NaN behaves identically).

use crate::element_data::{ElementData, ELEMENTS};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SmactError {
    /// Atomic number outside 1..=118.
    BadAtomicNumber(i64),
    /// SMACT has no data for this element (`smact.Element` raises `NameError`).
    UnknownElement(&'static str),
    /// Empty structure (`zip(*[])` fails in the reference).
    Empty,
}

impl std::fmt::Display for SmactError {
    // Messages follow the exceptions the Python reference raises.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // pymatgen Element.from_Z -> ValueError
            SmactError::BadAtomicNumber(z) => write!(f, "Unexpected atomic number Z={z}"),
            // smact.Element(sym) -> NameError
            SmactError::UnknownElement(s) => write!(f, "Elemental data for {s} not found."),
            // `elems, counts = list(zip(*[]))` -> ValueError
            SmactError::Empty => write!(f, "not enough values to unpack (expected 2, got 0)"),
        }
    }
}

impl std::error::Error for SmactError {}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn lookup(z: i64) -> Result<&'static ElementData, SmactError> {
    if !(1..=118).contains(&z) {
        return Err(SmactError::BadAtomicNumber(z));
    }
    Ok(&ELEMENTS[(z - 1) as usize])
}

/// `is_smact_valid(structure)` given the per-site atomic numbers.
pub fn is_smact_valid(atomic_numbers: &[i64]) -> Result<bool, SmactError> {
    if atomic_numbers.is_empty() {
        return Err(SmactError::Empty);
    }
    // Counter(...) then sort by Z.
    let mut zs: Vec<i64> = atomic_numbers.to_vec();
    zs.sort_unstable();
    let mut elems: Vec<i64> = Vec::new();
    let mut counts: Vec<i64> = Vec::new();
    for z in zs {
        if elems.last() == Some(&z) {
            *counts.last_mut().unwrap() += 1;
        } else {
            elems.push(z);
            counts.push(1);
        }
    }
    // counts / np.gcd.reduce(counts), cast to int.
    let g = counts.iter().fold(0, |acc, &c| gcd(acc, c));
    for c in counts.iter_mut() {
        *c /= g;
    }
    smact_validity(&elems, &counts)
}

/// `smact_validity(comp, count, use_pauling_test=True, include_alloys=True)`.
pub fn smact_validity(elems: &[i64], counts: &[i64]) -> Result<bool, SmactError> {
    assert_eq!(elems.len(), counts.len());
    // smact.element_dictionary(...) — raises for unknown elements, before any
    // early return.
    // MatterGen first converts every Z with `Element.from_Z` (ValueError for
    // Z outside 1..=118), then SMACT looks the symbols up (NameError), so an
    // out-of-range Z anywhere wins over an unknown element.
    let data: Vec<&ElementData> = elems.iter().map(|&z| lookup(z)).collect::<Result<_, _>>()?;
    if let Some(d) = data.iter().find(|d| !d.known) {
        return Err(SmactError::UnknownElement(d.symbol));
    }

    // `len(set(elem_symbols)) == 1`
    let mut uniq: Vec<i64> = elems.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    if uniq.len() == 1 {
        return Ok(true);
    }
    // include_alloys
    if data.iter().all(|d| d.metal) {
        return Ok(true);
    }
    // itertools.product over an empty list yields nothing.
    if data.iter().any(|d| d.ox.is_empty()) {
        return Ok(false);
    }
    // neutral_ratios' `_gcd_recursive(*x) == 1` filter (x == counts).
    let g = counts.iter().fold(0, |acc, &c| gcd(acc, c));
    if g != 1 {
        return Ok(false);
    }
    // eneg_states_test returns False on the first pair containing None; every
    // combination has such a pair once n >= 2, so nothing can pass.
    if data.iter().any(|d| d.eneg.is_none()) {
        return Ok(false);
    }
    let enegs: Vec<f64> = data.iter().map(|d| d.eneg.unwrap()).collect();

    // Remaining-charge bounds for pruning.
    let n = data.len();
    let mut min_rest = vec![0i64; n + 1];
    let mut max_rest = vec![0i64; n + 1];
    for i in (0..n).rev() {
        let lo = *data[i].ox.iter().min().unwrap() as i64;
        let hi = *data[i].ox.iter().max().unwrap() as i64;
        min_rest[i] = min_rest[i + 1] + counts[i] * lo;
        max_rest[i] = max_rest[i + 1] + counts[i] * hi;
    }

    let mut chosen = vec![0i32; n];
    Ok(dfs(
        0,
        0,
        &data,
        counts,
        &enegs,
        &min_rest,
        &max_rest,
        &mut chosen,
    ))
}

#[inline]
fn pair_violates(ox1: i32, en1: f64, ox2: i32, en2: f64) -> bool {
    (ox1 > 0 && ox2 < 0 && en1 >= en2) || (ox1 < 0 && ox2 > 0 && en1 <= en2)
}

#[allow(clippy::too_many_arguments)]
fn dfs(
    i: usize,
    charge: i64,
    data: &[&ElementData],
    counts: &[i64],
    enegs: &[f64],
    min_rest: &[i64],
    max_rest: &[i64],
    chosen: &mut [i32],
) -> bool {
    let n = data.len();
    if i == n {
        return charge == 0;
    }
    for &ox in data[i].ox {
        let c = charge + counts[i] * ox as i64;
        // Can the remaining elements still bring the total back to zero?
        if c + min_rest[i + 1] > 0 || c + max_rest[i + 1] < 0 {
            continue;
        }
        // Pauling test restricted to the pairs closed by this choice. The full
        // test passes iff no pair violates, independent of pair order.
        let mut ok = true;
        for j in 0..i {
            if pair_violates(chosen[j], enegs[j], ox, enegs[i]) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        chosen[i] = ox;
        if dfs(i + 1, c, data, counts, enegs, min_rest, max_rest, chosen) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(zs: &[i64]) -> bool {
        is_smact_valid(zs).unwrap()
    }

    #[test]
    fn simple_salts() {
        assert!(v(&[11, 17])); // NaCl
        assert!(v(&[12, 8])); // MgO
        assert!(v(&[13, 13, 8, 8, 8])); // Al2O3
        assert!(!v(&[11, 11, 17])); // Na2Cl: no neutral combination
    }

    #[test]
    fn unary_and_alloys_short_circuit() {
        assert!(v(&[26, 26, 26])); // Fe
        assert!(v(&[26, 28])); // FeNi, all metals
        assert!(v(&[2, 2])); // He alone: unary short-circuit even without ox states
    }

    #[test]
    fn noble_gas_kills_compound() {
        // He has no oxidation states -> product is empty.
        assert!(!v(&[2, 9]));
    }

    #[test]
    fn unknown_element_errors() {
        assert_eq!(
            is_smact_valid(&[104, 8]),
            Err(SmactError::UnknownElement("Rf"))
        );
        // Errors even for a unary structure, like the reference.
        assert!(is_smact_valid(&[104]).is_err());
        assert_eq!(is_smact_valid(&[0]), Err(SmactError::BadAtomicNumber(0)));
        // An out-of-range Z wins over an unknown element, whatever the order.
        assert_eq!(
            is_smact_valid(&[104, 119]),
            Err(SmactError::BadAtomicNumber(119))
        );
    }
}
