//! Tiny helpers reproducing Python's `format()` output used by SciPy's
//! iteration log (`{:W.Pe}` and `{:Wg}` for integers).

/// Python `format(x, f"{width}.{prec}e")`.
pub(crate) fn py_e(x: f64, width: usize, prec: usize) -> String {
    let body = if x.is_nan() {
        "nan".to_string()
    } else if x.is_infinite() {
        if x > 0.0 { "inf" } else { "-inf" }.to_string()
    } else {
        let s = format!("{x:.prec$e}");
        let (mant, exp) = s.split_once('e').expect("exponent present");
        let exp: i32 = exp.parse().expect("integer exponent");
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{mant}e{sign}{:02}", exp.unsigned_abs())
    };
    format!("{body:>width$}")
}

/// Python `format(n, f"{width}g")` for a non-negative integer.
pub(crate) fn py_g(n: usize, width: usize) -> String {
    let body = if n < 1_000_000 {
        n.to_string()
    } else {
        // 6 significant digits, trailing zeros stripped.
        let s = py_e(n as f64, 0, 5);
        let (mant, exp) = s.split_once('e').expect("exponent present");
        let mant = mant.trim_end_matches('0').trim_end_matches('.');
        format!("{mant}e{exp}")
    };
    format!("{body:>width$}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_python_e_format() {
        assert_eq!(py_e(1.0, 12, 5), " 1.00000e+00");
        assert_eq!(py_e(-1.5e-7, 10, 3), "-1.500e-07");
        assert_eq!(py_e(1e8, 8, 2), "1.00e+08");
        assert_eq!(py_e(0.0, 20, 14), "0.00000000000000e+00");
        assert_eq!(py_e(1e-100, 8, 1), "1.0e-100");
        assert_eq!(py_e(f64::INFINITY, 8, 1), "     inf");
        assert_eq!(py_e(f64::NAN, 8, 1), "     nan");
    }

    #[test]
    fn matches_python_g_format() {
        assert_eq!(py_g(7, 6), "     7");
        assert_eq!(py_g(123456, 8), "  123456");
        assert_eq!(py_g(1_000_000, 8), "   1e+06");
        assert_eq!(py_g(1_234_567, 8), "1.23457e+06");
    }
}
