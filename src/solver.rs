//! The LSMR iteration — a line-by-line port of `scipy.sparse.linalg.lsmr`.
//!
//! Copyright (C) 2010 David Fong and Michael Saunders (Stanford University).
//! Python version: Copyright (c) 2001-2002 Enthought, Inc. 2003-2026, SciPy
//! Developers. Rust port: Copyright (c) 2026 Preston Cook. BSD-3-Clause.

use crate::error::LsmrError;
use crate::fmt::{py_e, py_g};
use crate::operator::LinearOperator;

/// Solver options. `Default` matches the defaults of
/// `scipy.sparse.linalg.lsmr`.
///
/// ```
/// use lsmr_rs::LsmrOptions;
/// let x0 = vec![0.0; 3];
/// let opts = LsmrOptions::default()
///     .damp(1e-3)
///     .atol(1e-10)
///     .btol(1e-10)
///     .maxiter(50)
///     .x0(&x0);
/// assert_eq!(opts.conlim, 1e8);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LsmrOptions<'a> {
    /// Damping factor: solve `min || [b; 0] - [A; damp*I] x ||_2`. Default 0.
    pub damp: f64,
    /// Stopping tolerance on `A` (relative error of `A`'s entries). Default 1e-6.
    pub atol: f64,
    /// Stopping tolerance on `b`. Default 1e-6.
    pub btol: f64,
    /// Stop if the estimate of `cond(Abar)` exceeds `conlim`. Default 1e8.
    /// `0` disables the test (equivalent to `1/eps`).
    pub conlim: f64,
    /// Iteration limit. `None` means `min(m, n)` (SciPy default).
    pub maxiter: Option<usize>,
    /// Print an iteration log to stdout, formatted like SciPy's.
    pub show: bool,
    /// Initial guess (length `n`). `None` means zeros.
    pub x0: Option<&'a [f64]>,
}

impl Default for LsmrOptions<'_> {
    fn default() -> Self {
        Self {
            damp: 0.0,
            atol: 1e-6,
            btol: 1e-6,
            conlim: 1e8,
            maxiter: None,
            show: false,
            x0: None,
        }
    }
}

impl<'a> LsmrOptions<'a> {
    /// Same as [`LsmrOptions::default`].
    pub fn new() -> Self {
        Self::default()
    }
    /// Set `damp`.
    pub fn damp(mut self, damp: f64) -> Self {
        self.damp = damp;
        self
    }
    /// Set `atol`.
    pub fn atol(mut self, atol: f64) -> Self {
        self.atol = atol;
        self
    }
    /// Set `btol`.
    pub fn btol(mut self, btol: f64) -> Self {
        self.btol = btol;
        self
    }
    /// Set both `atol` and `btol`.
    pub fn tol(mut self, tol: f64) -> Self {
        self.atol = tol;
        self.btol = tol;
        self
    }
    /// Set `conlim`.
    pub fn conlim(mut self, conlim: f64) -> Self {
        self.conlim = conlim;
        self
    }
    /// Set `maxiter`.
    pub fn maxiter(mut self, maxiter: usize) -> Self {
        self.maxiter = Some(maxiter);
        self
    }
    /// Set `show`.
    pub fn show(mut self, show: bool) -> Self {
        self.show = show;
        self
    }
    /// Set the initial guess `x0`.
    pub fn x0(mut self, x0: &'a [f64]) -> Self {
        self.x0 = Some(x0);
        self
    }
}

/// Output of [`lsmr`]; fields mirror SciPy's 8-tuple
/// `(x, istop, itn, normr, normar, norma, conda, normx)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LsmrResult {
    /// Least-squares solution.
    pub x: Vec<f64>,
    /// Reason for stopping (0..=7), see [`LsmrResult::message`].
    pub istop: usize,
    /// Number of iterations used.
    pub itn: usize,
    /// Estimate of `||b - A x||` (including the damping term).
    pub normr: f64,
    /// Estimate of `||A^T (b - A x)||` (including damping).
    pub normar: f64,
    /// Estimate of the Frobenius norm of `Abar = [A; damp*I]`.
    pub norma: f64,
    /// Estimate of `cond(Abar)`.
    pub conda: f64,
    /// `||x||`.
    pub normx: f64,
}

/// SciPy's stopping messages, indexed by `istop`.
pub const MESSAGES: [&str; 8] = [
    "The exact solution is x = 0, or x = x0, if x0 was given  ",
    "Ax - b is small enough, given atol, btol                  ",
    "The least-squares solution is good enough, given atol     ",
    "The estimate of cond(Abar) has exceeded conlim            ",
    "Ax - b is small enough for this machine                   ",
    "The least-squares solution is good enough for this machine",
    "Cond(Abar) seems to be too large for this machine         ",
    "The iteration limit has been reached                      ",
];

impl LsmrResult {
    /// Human-readable description of `istop` (SciPy wording).
    pub fn message(&self) -> &'static str {
        MESSAGES.get(self.istop).map_or("", |m| m.trim_end())
    }
}

/// Stable Givens rotation (SciPy `_sym_ortho`, after S.-C. Choi).
///
/// Returns `(c, s, r)` with `c*a + s*b = r`, `-s*a + c*b = 0`, `r >= 0`.
#[inline]
pub fn sym_ortho(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        (np_sign(a), 0.0, a.abs())
    } else if a == 0.0 {
        (0.0, np_sign(b), b.abs())
    } else if b.abs() > a.abs() {
        let tau = a / b;
        let s = np_sign(b) / (1.0 + tau * tau).sqrt();
        let c = s * tau;
        let r = b / s;
        (c, s, r)
    } else {
        let tau = b / a;
        let c = np_sign(a) / (1.0 + tau * tau).sqrt();
        let s = c * tau;
        let r = a / c;
        (c, s, r)
    }
}

/// `numpy.sign` semantics: `sign(±0) = 0`, `sign(NaN) = NaN`.
#[inline]
fn np_sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        f64::NAN
    }
}

/// Python's built-in `max(a, b)` (returns `a` unless `b > a`).
#[inline]
fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's built-in `min(a, b)` (returns `a` unless `b < a`).
#[inline]
fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Euclidean norm (deterministic 4-accumulator sum of squares).
#[inline]
pub(crate) fn norm2(v: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let chunks = v.chunks_exact(4);
    let rem = chunks.remainder();
    for c in chunks {
        acc[0] += c[0] * c[0];
        acc[1] += c[1] * c[1];
        acc[2] += c[2] * c[2];
        acc[3] += c[3] * c[3];
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for &e in rem {
        s += e * e;
    }
    s.sqrt()
}

/// Element-wise vector kernels of the LSMR loop. Every output element is
/// computed by exactly the same floating-point operations whether the loop
/// runs serially or in parallel chunks, so results are bitwise identical.
/// (Reductions — the norms — always run serially to fix summation order.)
mod vec_ops {
    /// Vectors shorter than this are always processed serially.
    #[cfg(feature = "parallel")]
    const PAR_LEN: usize = 1 << 15;

    #[cfg(feature = "parallel")]
    #[inline]
    fn par(len: usize) -> Option<usize> {
        if len >= PAR_LEN && rayon::current_num_threads() > 1 {
            Some(crate::operator::chunk_len(len).max(4096))
        } else {
            None
        }
    }

    /// `y <- y * s` (NumPy `y *= s`).
    pub(super) fn scale(y: &mut [f64], s: f64) {
        #[cfg(feature = "parallel")]
        if let Some(c) = par(y.len()) {
            use rayon::prelude::*;
            y.par_chunks_mut(c)
                .for_each(|ch| ch.iter_mut().for_each(|e| *e *= s));
            return;
        }
        y.iter_mut().for_each(|e| *e *= s);
    }

    /// `y <- y * s; y <- y + z` (two roundings, as in NumPy).
    pub(super) fn scale_add(y: &mut [f64], s: f64, z: &[f64]) {
        fn kernel(y: &mut [f64], s: f64, z: &[f64]) {
            for (yi, &zi) in y.iter_mut().zip(z) {
                *yi *= s;
                *yi += zi;
            }
        }
        #[cfg(feature = "parallel")]
        if let Some(c) = par(y.len()) {
            use rayon::prelude::*;
            y.par_chunks_mut(c)
                .zip(z.par_chunks(c))
                .for_each(|(yc, zc)| kernel(yc, s, zc));
            return;
        }
        kernel(y, s, z);
    }

    /// `hbar *= hs; hbar += h; x += xs * hbar; h *= hh; h += v`.
    pub(super) fn update_hx(
        hbar: &mut [f64],
        h: &mut [f64],
        x: &mut [f64],
        v: &[f64],
        hs: f64,
        xs: f64,
        hh: f64,
    ) {
        fn kernel(
            hbar: &mut [f64],
            h: &mut [f64],
            x: &mut [f64],
            v: &[f64],
            hs: f64,
            xs: f64,
            hh: f64,
        ) {
            for (((hb, hi), xi), &vi) in hbar.iter_mut().zip(h.iter_mut()).zip(x.iter_mut()).zip(v)
            {
                let mut t = *hb * hs;
                t += *hi;
                *hb = t;
                *xi += xs * t;
                let mut g = *hi * hh;
                g += vi;
                *hi = g;
            }
        }
        #[cfg(feature = "parallel")]
        if let Some(c) = par(hbar.len()) {
            use rayon::prelude::*;
            hbar.par_chunks_mut(c)
                .zip(h.par_chunks_mut(c))
                .zip(x.par_chunks_mut(c))
                .zip(v.par_chunks(c))
                .for_each(|(((a, b), c2), d)| kernel(a, b, c2, d, hs, xs, hh));
            return;
        }
        kernel(hbar, h, x, v, hs, xs, hh);
    }
}

/// Iterative solver for least-squares problems (LSMR, Fong & Saunders 2011).
///
/// Solves `A x = b` if consistent, otherwise `min ||b - A x||_2`, or the
/// damped problem `min || [b; 0] - [A; damp*I] x ||_2`. `A` is any
/// `m x n` [`LinearOperator`] (`m >= n`, `m == n` and `m < n` all allowed).
///
/// This is an operation-for-operation port of
/// `scipy.sparse.linalg.lsmr`, including its `x0` warm start, all
/// stopping rules (`istop` 0..=7) and norm/condition estimates.
///
/// # Errors
/// [`LsmrError::DimensionMismatch`] if `b.len() != m` or
/// `x0.len() != n`.
///
/// # Example
/// ```
/// use lsmr_rs::{lsmr, CsrMatrix, LsmrOptions};
/// // A = [[1, 0], [1, 1], [0, 1]]
/// let a = CsrMatrix::new(3, 2, vec![0, 1, 3, 4], vec![0, 0, 1, 1], vec![1.0; 4]).unwrap();
/// let res = lsmr(&a, &[1.0, 0.0, -1.0], LsmrOptions::default()).unwrap();
/// assert_eq!(res.istop, 1);
/// assert_eq!(res.itn, 1);
/// assert!((res.x[0] - 1.0).abs() < 1e-12 && (res.x[1] + 1.0).abs() < 1e-12);
/// ```
pub fn lsmr<A: LinearOperator + ?Sized>(
    a: &A,
    b: &[f64],
    opts: LsmrOptions<'_>,
) -> Result<LsmrResult, LsmrError> {
    let m = a.nrows();
    let n = a.ncols();
    if b.len() != m {
        return Err(LsmrError::DimensionMismatch {
            what: "b",
            expected: m,
            found: b.len(),
        });
    }
    if let Some(x0) = opts.x0 {
        if x0.len() != n {
            return Err(LsmrError::DimensionMismatch {
                what: "x0",
                expected: n,
                found: x0.len(),
            });
        }
    }

    let LsmrOptions {
        damp,
        atol,
        btol,
        conlim,
        maxiter,
        show,
        x0,
    } = opts;

    let hdg1 = "   itn      x(1)       norm r    norm Ar";
    let hdg2 = " compatible   LS      norm A   cond A";
    let pfreq = 20usize;
    let mut pcount = 0usize;

    let min_dim = m.min(n);
    let maxiter = maxiter.unwrap_or(min_dim);

    if show {
        println!(" ");
        println!("LSMR            Least-squares solution of  Ax = b\n");
        println!("The matrix A has {m} rows and {n} columns");
        println!("damp = {}\n", py_e(damp, 20, 14));
        println!(
            "atol = {}                 conlim = {}\n",
            py_e(atol, 8, 2),
            py_e(conlim, 8, 2)
        );
        println!(
            "btol = {}             maxiter = {}\n",
            py_e(btol, 8, 2),
            py_g(maxiter, 8)
        );
    }

    let mut u = b.to_vec();
    let normb = norm2(b);
    let mut x;
    let mut beta;
    match x0 {
        None => {
            x = vec![0.0; n];
            beta = normb;
        }
        Some(x0) => {
            x = x0.to_vec();
            let mut ax = vec![0.0; m];
            a.matvec(&x, &mut ax);
            for (ui, axi) in u.iter_mut().zip(&ax) {
                *ui -= axi;
            }
            beta = norm2(&u);
        }
    }

    let mut v = vec![0.0; n];
    let mut alpha;
    if beta > 0.0 {
        let inv = 1.0 / beta;
        u.iter_mut().for_each(|e| *e *= inv);
        a.rmatvec(&u, &mut v);
        alpha = norm2(&v);
    } else {
        alpha = 0.0;
    }
    if alpha > 0.0 {
        let inv = 1.0 / alpha;
        v.iter_mut().for_each(|e| *e *= inv);
    }

    // Initialize variables for 1st iteration.
    let mut itn: usize = 0;
    let mut zetabar = alpha * beta;
    let mut alphabar = alpha;
    let mut rho = 1.0f64;
    let mut rhobar = 1.0f64;
    let mut cbar = 1.0f64;
    let mut sbar = 0.0f64;

    let mut h = v.clone();
    let mut hbar = vec![0.0; n];

    // Initialize variables for estimation of ||r||.
    let mut betadd = beta;
    let mut betad = 0.0f64;
    let mut rhodold = 1.0f64;
    let mut tautildeold = 0.0f64;
    let mut thetatilde = 0.0f64;
    let mut zeta = 0.0f64;
    let mut d = 0.0f64;

    // Initialize variables for estimation of ||A|| and cond(A).
    let mut norm_a2 = alpha * alpha;
    let mut maxrbar = 0.0f64;
    let mut minrbar = 1e100f64;
    let mut norm_a = norm_a2.sqrt();
    let mut cond_a = 1.0f64;
    let mut normx = 0.0f64;

    let mut str1 = String::new();
    let mut str2 = String::new();
    let mut str3 = String::new();
    let mut str4 = String::new();

    // Items for use in stopping rules, normb set earlier.
    let mut istop: usize = 0;
    let ctol = if conlim > 0.0 { 1.0 / conlim } else { 0.0 };
    let mut normr = beta;

    // Reverse the order here from the original matlab code because there
    // was an error on return when arnorm == 0.
    let mut normar = alpha * beta;
    if normar == 0.0 {
        if show {
            println!("{}", MESSAGES[0]);
        }
        return Ok(LsmrResult {
            x,
            istop,
            itn,
            normr,
            normar,
            norma: norm_a,
            conda: cond_a,
            normx,
        });
    }

    if normb == 0.0 {
        x.fill(0.0);
        return Ok(LsmrResult {
            x,
            istop,
            itn,
            normr,
            normar,
            norma: norm_a,
            conda: cond_a,
            normx,
        });
    }

    if show {
        println!(" ");
        println!("{hdg1} {hdg2}");
        let test1 = 1.0;
        let test2 = alpha / beta;
        str1 = format!("{} {}", py_g(itn, 6), py_e(x[0], 12, 5));
        str2 = format!(" {} {}", py_e(normr, 10, 3), py_e(normar, 10, 3));
        str3 = format!("  {} {}", py_e(test1, 8, 1), py_e(test2, 8, 1));
        println!("{str1}{str2}{str3}");
    }

    let mut av = vec![0.0; m];
    let mut atu = vec![0.0; n];

    // Main iteration loop.
    while itn < maxiter {
        itn += 1;

        // Next step of the bidiagonalization:
        //   beta*u  = A v   - alpha*u,
        //   alpha*v = A^T u - beta*v.
        a.matvec(&v, &mut av);
        vec_ops::scale_add(&mut u, -alpha, &av);
        beta = norm2(&u);

        if beta > 0.0 {
            vec_ops::scale(&mut u, 1.0 / beta);
            a.rmatvec(&u, &mut atu);
            vec_ops::scale_add(&mut v, -beta, &atu);
            alpha = norm2(&v);
            if alpha > 0.0 {
                vec_ops::scale(&mut v, 1.0 / alpha);
            }
        }

        // Construct rotation Qhat_{k,2k+1}.
        let (chat, shat, alphahat) = sym_ortho(alphabar, damp);

        // Use a plane rotation (Q_i) to turn B_i to R_i.
        let rhoold = rho;
        let (c, s, rho_new) = sym_ortho(alphahat, beta);
        rho = rho_new;
        let thetanew = s * alpha;
        alphabar = c * alpha;

        // Use a plane rotation (Qbar_i) to turn R_i^T to R_i^bar.
        let rhobarold = rhobar;
        let zetaold = zeta;
        let thetabar = sbar * rho;
        let rhotemp = cbar * rho;
        let (cb, sb, rb) = sym_ortho(cbar * rho, thetanew);
        cbar = cb;
        sbar = sb;
        rhobar = rb;
        zeta = cbar * zetabar;
        zetabar *= -sbar;

        // Update h, h_hat, x.
        let hbar_scale = -(thetabar * rho / (rhoold * rhobarold));
        let x_scale = zeta / (rho * rhobar);
        let h_scale = -(thetanew / rho);
        vec_ops::update_hx(&mut hbar, &mut h, &mut x, &v, hbar_scale, x_scale, h_scale);

        // Estimate of ||r||.
        // Apply rotation Qhat_{k,2k+1}.
        let betaacute = chat * betadd;
        let betacheck = -shat * betadd;

        // Apply rotation Q_{k,k+1}.
        let betahat = c * betaacute;
        betadd = -s * betaacute;

        // Apply rotation Qtilde_{k-1}.
        let thetatildeold = thetatilde;
        let (ctildeold, stildeold, rhotildeold) = sym_ortho(rhodold, thetabar);
        thetatilde = stildeold * rhobar;
        rhodold = ctildeold * rhobar;
        betad = -stildeold * betad + ctildeold * betahat;

        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold;
        let taud = (zeta - thetatilde * tautildeold) / rhodold;
        d += betacheck * betacheck;
        let diff = betad - taud;
        normr = (d + diff * diff + betadd * betadd).sqrt();

        // Estimate ||A||.
        norm_a2 += beta * beta;
        norm_a = norm_a2.sqrt();
        norm_a2 += alpha * alpha;

        // Estimate cond(A).
        maxrbar = py_max(maxrbar, rhobarold);
        if itn > 1 {
            minrbar = py_min(minrbar, rhobarold);
        }
        cond_a = py_max(maxrbar, rhotemp) / py_min(minrbar, rhotemp);

        // Test for convergence.
        normar = zetabar.abs();
        normx = norm2(&x);

        let test1 = normr / normb;
        let test2 = if norm_a * normr != 0.0 {
            normar / (norm_a * normr)
        } else {
            f64::INFINITY
        };
        let test3 = 1.0 / cond_a;
        let t1 = test1 / (1.0 + norm_a * normx / normb);
        let rtol = btol + atol * norm_a * normx / normb;

        // Guards against extremely small atol, btol or ctol; equivalent to
        // atol = eps, btol = eps, conlim = 1/eps.
        if itn >= maxiter {
            istop = 7;
        }
        if 1.0 + test3 <= 1.0 {
            istop = 6;
        }
        if 1.0 + test2 <= 1.0 {
            istop = 5;
        }
        if 1.0 + t1 <= 1.0 {
            istop = 4;
        }

        // Allow for tolerances set by the user.
        if test3 <= ctol {
            istop = 3;
        }
        if test2 <= atol {
            istop = 2;
        }
        if test1 <= rtol {
            istop = 1;
        }

        if show
            && (n <= 40
                || itn <= 10
                || itn as f64 >= maxiter as f64 - 10.0
                || itn % 10 == 0
                || test3 <= 1.1 * ctol
                || test2 <= 1.1 * atol
                || test1 <= 1.1 * rtol
                || istop != 0)
        {
            if pcount >= pfreq {
                pcount = 0;
                println!(" ");
                println!("{hdg1} {hdg2}");
            }
            pcount += 1;
            str1 = format!("{} {}", py_g(itn, 6), py_e(x[0], 12, 5));
            str2 = format!(" {} {}", py_e(normr, 10, 3), py_e(normar, 10, 3));
            str3 = format!("  {} {}", py_e(test1, 8, 1), py_e(test2, 8, 1));
            str4 = format!(" {} {}", py_e(norm_a, 8, 1), py_e(cond_a, 8, 1));
            println!("{str1}{str2}{str3}{str4}");
        }

        if istop > 0 || a.should_abort() {
            break;
        }
    }

    if show {
        println!(" ");
        println!("LSMR finished");
        println!("{}", MESSAGES[istop]);
        println!("istop ={}    normr ={}", py_g(istop, 8), py_e(normr, 8, 1));
        println!(
            "    normA ={}    normAr ={}",
            py_e(norm_a, 8, 1),
            py_e(normar, 8, 1)
        );
        println!("itn   ={}    condA ={}", py_g(itn, 8), py_e(cond_a, 8, 1));
        println!("    normx ={}", py_e(normx, 8, 1));
        println!("{str1} {str2}");
        println!("{str3} {str4}");
    }

    Ok(LsmrResult {
        x,
        istop,
        itn,
        normr,
        normar,
        norma: norm_a,
        conda: cond_a,
        normx,
    })
}
