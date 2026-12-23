use lsmr_rs::{
    lsmr, sym_ortho, CooMatrix, CscMatrix, CsrMatrix, DenseMatrix, FnOperator, LinearOperator,
    LsmrError, LsmrOptions, Parallelism,
};

// ---------------------------------------------------------------- helpers

/// Small deterministic PRNG (SplitMix64) so tests need no extra crates.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [-1, 1).
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

fn random_dense(m: usize, n: usize, seed: u64) -> Vec<f64> {
    let mut rng = Rng(seed);
    (0..m * n).map(|_| rng.uniform()).collect()
}

fn random_coo(m: usize, n: usize, per_row: usize, seed: u64) -> CooMatrix {
    let mut rng = Rng(seed);
    let mut coo = CooMatrix::empty(m, n);
    for i in 0..m {
        // Guarantee full column rank-ish structure with a diagonal entry.
        if i < n {
            coo.push(i, i, 2.0 + rng.uniform());
        }
        for _ in 0..per_row {
            coo.push(i, rng.below(n), rng.uniform());
        }
    }
    coo
}

fn matvec(a: &dyn LinearOperator, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; a.nrows()];
    a.matvec(x, &mut y);
    y
}

fn rmatvec(a: &dyn LinearOperator, x: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; a.ncols()];
    a.rmatvec(x, &mut y);
    y
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|e| e * e).sum::<f64>().sqrt()
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(p, q)| (p - q).abs())
        .fold(0.0, f64::max)
}

/// Solve the SPD system `M z = r` by Gaussian elimination with partial
/// pivoting (reference solution for small tests).
fn solve_dense(mut mat: Vec<f64>, mut r: Vec<f64>, n: usize) -> Vec<f64> {
    for k in 0..n {
        let p = (k..n)
            .max_by(|&i, &j| mat[i * n + k].abs().total_cmp(&mat[j * n + k].abs()))
            .unwrap();
        for j in 0..n {
            mat.swap(k * n + j, p * n + j);
        }
        r.swap(k, p);
        for i in k + 1..n {
            let f = mat[i * n + k] / mat[k * n + k];
            for j in k..n {
                mat[i * n + j] -= f * mat[k * n + j];
            }
            r[i] -= f * r[k];
        }
    }
    let mut z = vec![0.0; n];
    for k in (0..n).rev() {
        let s: f64 = (k + 1..n).map(|j| mat[k * n + j] * z[j]).sum();
        z[k] = (r[k] - s) / mat[k * n + k];
    }
    z
}

/// Reference damped least-squares solution `(A^T A + damp^2 I)^{-1} A^T b`.
fn normal_equations(a: &[f64], m: usize, n: usize, b: &[f64], damp: f64) -> Vec<f64> {
    let mut ata = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            ata[i * n + j] = (0..m).map(|k| a[k * n + i] * a[k * n + j]).sum();
        }
        ata[i * n + i] += damp * damp;
    }
    let atb: Vec<f64> = (0..n)
        .map(|j| (0..m).map(|k| a[k * n + j] * b[k]).sum())
        .collect();
    solve_dense(ata, atb, n)
}

fn tight() -> LsmrOptions<'static> {
    LsmrOptions::default().atol(1e-12).btol(1e-12).maxiter(1000)
}

/// The 3x2 matrix from the SciPy docstring.
fn docstring_matrix() -> CsrMatrix {
    CsrMatrix::new(3, 2, vec![0, 1, 3, 4], vec![0, 0, 1, 1], vec![1.0; 4]).unwrap()
}

// ------------------------------------------------- SciPy docstring parity

#[test]
fn scipy_docstring_zero_rhs() {
    let res = lsmr(
        &docstring_matrix(),
        &[0.0, 0.0, 0.0],
        LsmrOptions::default(),
    )
    .unwrap();
    assert_eq!(res.istop, 0);
    assert_eq!(res.itn, 0);
    assert_eq!(res.x, vec![0.0, 0.0]);
    assert_eq!(
        (res.normr, res.normar, res.norma, res.conda, res.normx),
        (0.0, 0.0, 0.0, 1.0, 0.0)
    );
}

#[test]
fn scipy_docstring_consistent() {
    // Values produced by scipy 1.18.1.
    let res = lsmr(
        &docstring_matrix(),
        &[1.0, 0.0, -1.0],
        LsmrOptions::default(),
    )
    .unwrap();
    assert_eq!(res.istop, 1);
    assert_eq!(res.itn, 1);
    assert!(max_abs_diff(&res.x, &[1.0, -1.0]) < 1e-15);
    assert_eq!(res.normr, 4.440892098500627e-16);
    assert_eq!(res.norma, 0.9999999999999999);
    assert_eq!(res.conda, 1.0000000000000002);
    assert_eq!(res.normx, 1.4142135623730954);
}

#[test]
fn scipy_docstring_inconsistent() {
    let res = lsmr(
        &docstring_matrix(),
        &[1.0, 0.01, -1.0],
        LsmrOptions::default(),
    )
    .unwrap();
    assert_eq!(res.istop, 2);
    assert_eq!(res.itn, 2);
    assert!(max_abs_diff(&res.x, &[1.003_333_333_333_333_3, -0.996_666_666_666_666_7]) < 1e-12);
    assert_eq!(res.normr, 0.005773502691896255);
    assert_eq!(res.norma, 1.9999999999999998);
    assert_eq!(res.conda, 1.7310125115507524);
    assert_eq!(res.normx, 1.4142214190932842);
    assert!(res.message().starts_with("The least-squares solution"));
}

// ------------------------------------------------------ problem shapes

#[test]
fn square_dense_system() {
    let n = 30;
    let mut a = random_dense(n, n, 1);
    for i in 0..n {
        a[i * n + i] += 8.0;
    }
    let x_true: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
    let mat = DenseMatrix::new(n, n, a).unwrap();
    let b = matvec(&mat, &x_true);
    let res = lsmr(&mat, &b, tight()).unwrap();
    assert!(matches!(res.istop, 1 | 4), "istop = {}", res.istop);
    assert!(max_abs_diff(&res.x, &x_true) < 1e-9);
    let r: Vec<f64> = matvec(&mat, &res.x)
        .iter()
        .zip(&b)
        .map(|(p, q)| q - p)
        .collect();
    assert!((norm(&r) - res.normr).abs() < 1e-9);
    assert!((norm(&res.x) - res.normx).abs() < 1e-12);
}

#[test]
fn overdetermined_least_squares() {
    let (m, n) = (60, 15);
    let a = random_dense(m, n, 2);
    let b: Vec<f64> = Rng(3).uniform_vec(m);
    let mat = DenseMatrix::from_slice(m, n, &a).unwrap();
    let res = lsmr(&mat, &b, tight()).unwrap();
    assert!(matches!(res.istop, 2 | 5), "istop = {}", res.istop);
    let x_ref = normal_equations(&a, m, n, &b, 0.0);
    assert!(max_abs_diff(&res.x, &x_ref) < 1e-9);
    // normar estimate vs. the true ||A^T r||.
    let r: Vec<f64> = matvec(&mat, &res.x)
        .iter()
        .zip(&b)
        .map(|(p, q)| q - p)
        .collect();
    let ar = rmatvec(&mat, &r);
    assert!(norm(&ar) < 1e-9);
    assert!((norm(&r) - res.normr).abs() < 1e-9);
}

#[test]
fn underdetermined_minimum_norm() {
    let (m, n) = (10, 40);
    let a = random_dense(m, n, 4);
    let b = Rng(5).uniform_vec(m);
    let mat = DenseMatrix::new(m, n, a.clone()).unwrap();
    let res = lsmr(&mat, &b, tight()).unwrap();
    // Minimum-norm solution x = A^T (A A^T)^{-1} b.
    let mut aat = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            aat[i * m + j] = (0..n).map(|k| a[i * n + k] * a[j * n + k]).sum();
        }
    }
    let z = solve_dense(aat, b.clone(), m);
    let x_ref = rmatvec(&mat, &z);
    assert!(max_abs_diff(&res.x, &x_ref) < 1e-9);
    assert!(res.normr < 1e-9);
}

#[test]
fn damped_problem_matches_regularized_normal_equations() {
    let (m, n) = (40, 12);
    let a = random_dense(m, n, 6);
    let b = Rng(7).uniform_vec(m);
    let mat = DenseMatrix::new(m, n, a.clone()).unwrap();
    for damp in [1e-3, 0.5, 1.0, 10.0] {
        let res = lsmr(&mat, &b, tight().damp(damp)).unwrap();
        let x_ref = normal_equations(&a, m, n, &b, damp);
        assert!(max_abs_diff(&res.x, &x_ref) < 1e-9, "damp = {damp}");
        // normr includes the damping term: ||[b - Ax; -damp x]||.
        let r: Vec<f64> = matvec(&mat, &res.x)
            .iter()
            .zip(&b)
            .map(|(p, q)| q - p)
            .collect();
        let rr = (norm(&r).powi(2) + damp * damp * norm(&res.x).powi(2)).sqrt();
        assert!((rr - res.normr).abs() < 1e-8, "damp = {damp}");
    }
}

// --------------------------------------------------------- x0 handling

#[test]
fn x0_exact_solution_returns_x0() {
    // Integer data: b - A x0 is exactly zero.
    let a = docstring_matrix();
    let x0 = [1.0, -1.0];
    let res = lsmr(&a, &[1.0, 0.0, -1.0], LsmrOptions::default().x0(&x0)).unwrap();
    assert_eq!(res.istop, 0);
    assert_eq!(res.itn, 0);
    assert_eq!(res.x, x0.to_vec());
    assert_eq!(res.normr, 0.0);
}

#[test]
fn x0_with_zero_rhs_returns_zero_like_scipy() {
    let a = docstring_matrix();
    let x0 = [0.5, 0.25];
    let res = lsmr(&a, &[0.0; 3], LsmrOptions::default().x0(&x0)).unwrap();
    assert_eq!(res.istop, 0);
    assert_eq!(res.x, vec![0.0, 0.0]);
    // SciPy reports beta = ||b - A x0|| here.
    assert!((res.normr - norm(&matvec(&a, &x0))).abs() < 1e-15);
}

#[test]
fn x0_warm_start_converges_to_same_solution() {
    let (m, n) = (50, 20);
    let a = random_dense(m, n, 8);
    let b = Rng(9).uniform_vec(m);
    let mat = DenseMatrix::new(m, n, a).unwrap();
    let cold = lsmr(&mat, &b, tight()).unwrap();
    let x0: Vec<f64> = cold.x.iter().map(|v| v + 1e-3).collect();
    let warm = lsmr(&mat, &b, tight().x0(&x0)).unwrap();
    assert!(max_abs_diff(&cold.x, &warm.x) < 1e-9);
    let x0r = Rng(10).uniform_vec(n);
    let warm = lsmr(&mat, &b, tight().x0(&x0r)).unwrap();
    assert!(max_abs_diff(&cold.x, &warm.x) < 1e-9);
}

// ------------------------------------------------------ stopping rules

#[test]
fn maxiter_gives_istop_7() {
    let coo = random_coo(200, 100, 5, 11);
    let a = coo.to_csr();
    let b = Rng(12).uniform_vec(200);
    let res = lsmr(&a, &b, LsmrOptions::default().tol(1e-14).maxiter(3)).unwrap();
    assert_eq!(res.istop, 7);
    assert_eq!(res.itn, 3);
}

#[test]
fn maxiter_zero_does_not_iterate() {
    let a = docstring_matrix();
    let res = lsmr(&a, &[1.0, 2.0, 3.0], LsmrOptions::default().maxiter(0)).unwrap();
    assert_eq!((res.istop, res.itn), (0, 0));
    assert_eq!(res.x, vec![0.0, 0.0]);
}

#[test]
fn default_maxiter_is_min_dim() {
    let coo = random_coo(80, 30, 4, 13);
    let a = coo.to_csr();
    let b = Rng(14).uniform_vec(80);
    let res = lsmr(&a, &b, LsmrOptions::default().tol(0.0).conlim(0.0)).unwrap();
    assert!(res.itn <= 30);
}

#[test]
fn conlim_triggers_istop_3() {
    // Diagonal with condition number 1e10.
    let n = 20;
    let d: Vec<f64> = (0..n)
        .map(|i| 10f64.powf(-10.0 * i as f64 / (n - 1) as f64))
        .collect();
    let a = CsrMatrix::new(n, n, (0..=n).collect(), (0..n).collect(), d).unwrap();
    let b = vec![1.0; n];
    let res = lsmr(
        &a,
        &b,
        LsmrOptions::default().tol(1e-14).conlim(1e3).maxiter(500),
    )
    .unwrap();
    assert_eq!(res.istop, 3);
    assert!(res.conda > 1e3);
}

#[test]
fn zero_tolerances_use_machine_precision_tests() {
    let a = docstring_matrix();
    let res = lsmr(
        &a,
        &[1.0, 0.01, -1.0],
        LsmrOptions::default().tol(0.0).conlim(0.0).maxiter(100),
    )
    .unwrap();
    assert!(matches!(res.istop, 4..=7), "istop = {}", res.istop);
}

// --------------------------------------------- operator implementations

#[test]
fn all_formats_agree() {
    let (m, n) = (120, 70);
    let coo = random_coo(m, n, 4, 15);
    let csr = coo.to_csr();
    let csc = CscMatrix::from_csr(&csr);
    // Densify.
    let mut dense = vec![0.0; m * n];
    for ((&r, &c), &v) in coo
        .row_indices()
        .iter()
        .zip(coo.col_indices())
        .zip(coo.values())
    {
        dense[r * n + c] += v;
    }
    let dense = DenseMatrix::new(m, n, dense).unwrap();
    let csr2 = csr.clone();
    let fnop = FnOperator::new(
        m,
        n,
        |x: &[f64], y: &mut [f64]| csr2.matvec(x, y),
        |x: &[f64], y: &mut [f64]| csr2.rmatvec(x, y),
    );
    let b = Rng(16).uniform_vec(m);
    let opts = LsmrOptions::default().tol(1e-10).damp(1e-3);
    let ops: Vec<(&str, &dyn LinearOperator)> = vec![
        ("csc", &csc),
        ("coo", &coo),
        ("dense", &dense),
        ("fn", &fnop),
    ];
    let reference = lsmr(&csr, &b, opts).unwrap();
    for (name, op) in ops {
        let res = lsmr(op, &b, opts).unwrap();
        assert_eq!(res.istop, reference.istop, "{name}");
        assert!((res.itn as i64 - reference.itn as i64).abs() <= 1, "{name}");
        assert!(max_abs_diff(&res.x, &reference.x) < 1e-9, "{name}");
    }
    // FnOperator wrapping CSR is the identical computation.
    assert_eq!(lsmr(&fnop, &b, opts).unwrap(), reference);
    // CSC -> CSR round trip.
    let back = csc.to_csr();
    let x = Rng(17).uniform_vec(n);
    assert!(max_abs_diff(&matvec(&back, &x), &matvec(&csr, &x)) < 1e-14);
}

#[test]
fn products_match_dense_reference() {
    let (m, n) = (37, 23);
    let coo = random_coo(m, n, 3, 18);
    let mut dense = vec![0.0; m * n];
    for ((&r, &c), &v) in coo
        .row_indices()
        .iter()
        .zip(coo.col_indices())
        .zip(coo.values())
    {
        dense[r * n + c] += v;
    }
    let x = Rng(19).uniform_vec(n);
    let u = Rng(20).uniform_vec(m);
    let ax_ref: Vec<f64> = (0..m)
        .map(|i| (0..n).map(|j| dense[i * n + j] * x[j]).sum())
        .collect();
    let atu_ref: Vec<f64> = (0..n)
        .map(|j| (0..m).map(|i| dense[i * n + j] * u[i]).sum())
        .collect();
    let csr = coo.to_csr();
    let csc = CscMatrix::from_csr(&csr);
    let den = DenseMatrix::new(m, n, dense.clone()).unwrap();
    let from_dense = CsrMatrix::from_dense(m, n, &dense).unwrap();
    for (name, op) in [
        ("coo", &coo as &dyn LinearOperator),
        ("csr", &csr),
        ("csc", &csc),
        ("dense", &den),
        ("csr_from_dense", &from_dense),
    ] {
        assert!(
            max_abs_diff(&matvec(op, &x), &ax_ref) < 1e-13,
            "{name} matvec"
        );
        assert!(
            max_abs_diff(&rmatvec(op, &u), &atu_ref) < 1e-13,
            "{name} rmatvec"
        );
    }
}

#[test]
fn parallel_is_bitwise_identical_to_serial() {
    let (m, n) = (5000, 2000);
    let coo = random_coo(m, n, 6, 21);
    let serial = coo.to_csr().with_parallelism(Parallelism::Serial);
    let parallel = coo.to_csr().with_parallelism(Parallelism::Parallel);
    let auto_low = coo.to_csr().with_parallel_threshold(1);
    let b = Rng(22).uniform_vec(m);
    let opts = LsmrOptions::default().tol(1e-10);
    let rs = lsmr(&serial, &b, opts).unwrap();
    assert_eq!(rs, lsmr(&parallel, &b, opts).unwrap());
    assert_eq!(rs, lsmr(&auto_low, &b, opts).unwrap());

    let csc_s = CscMatrix::from_csr(&serial).with_parallelism(Parallelism::Serial);
    let csc_p = CscMatrix::from_csr(&serial).with_parallelism(Parallelism::Parallel);
    assert_eq!(
        lsmr(&csc_s, &b, opts).unwrap(),
        lsmr(&csc_p, &b, opts).unwrap()
    );

    let a = random_dense(300, 200, 23);
    let ds = DenseMatrix::new(300, 200, a.clone())
        .unwrap()
        .with_parallelism(Parallelism::Serial);
    let dp = DenseMatrix::new(300, 200, a)
        .unwrap()
        .with_parallelism(Parallelism::Parallel);
    let b = Rng(24).uniform_vec(300);
    assert_eq!(lsmr(&ds, &b, opts).unwrap(), lsmr(&dp, &b, opts).unwrap());
}

/// Large vectors take the parallel element-wise update path inside the
/// solver; results must not depend on the number of rayon threads.
#[cfg(feature = "parallel")]
#[test]
fn parallel_vector_updates_are_bitwise_identical() {
    let (m, n) = (60_000, 40_000);
    let coo = random_coo(m, n, 3, 99);
    let a = coo.to_csr();
    let b = Rng(100).uniform_vec(m);
    let opts = LsmrOptions::default().tol(1e-10).maxiter(30);
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let four = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let r1 = one.install(|| lsmr(&a, &b, opts).unwrap());
    let r4 = four.install(|| lsmr(&a, &b, opts).unwrap());
    assert_eq!(r1, r4);
}

#[test]
fn parallel_transpose_matches_serial() {
    for (m, n, k) in [(3000, 1000, 5), (500, 4000, 3), (10, 7, 2)] {
        let coo = random_coo(m, n, k, 25 + m as u64);
        let s = coo
            .to_csr()
            .with_parallelism(Parallelism::Serial)
            .transpose();
        let p = coo
            .to_csr()
            .with_parallelism(Parallelism::Parallel)
            .transpose();
        assert_eq!(s.indptr(), p.indptr());
        assert_eq!(s.indices(), p.indices());
        assert_eq!(s.data(), p.data());
        // Rows of the transpose are in increasing original-row order.
        for j in 0..n {
            let r = &s.indices()[s.indptr()[j]..s.indptr()[j + 1]];
            assert!(r.windows(2).all(|w| w[0] <= w[1]));
        }
    }
}

#[test]
fn unsorted_and_duplicate_entries() {
    // Row 0: [0, 3] stored as (1, 2.0), (0, 1.0), (1, 1.0) -> A = [[1, 3], [0, 2]]
    let a = CsrMatrix::new(
        2,
        2,
        vec![0, 3, 4],
        vec![1, 0, 1, 1],
        vec![2.0, 1.0, 1.0, 2.0],
    )
    .unwrap();
    let res = lsmr(&a, &[4.0, 2.0], tight()).unwrap();
    assert!(max_abs_diff(&res.x, &[1.0, 1.0]) < 1e-12);
}

#[test]
fn empty_matrix_dimensions() {
    let a = CsrMatrix::new(3, 0, vec![0, 0, 0, 0], vec![], vec![]).unwrap();
    let res = lsmr(&a, &[1.0, 2.0, 3.0], LsmrOptions::default()).unwrap();
    assert_eq!(res.istop, 0);
    assert!(res.x.is_empty());
}

#[test]
fn boxed_dyn_operator() {
    let a: Box<dyn LinearOperator> = Box::new(docstring_matrix());
    let res = lsmr(&a, &[1.0, 0.0, -1.0], LsmrOptions::default()).unwrap();
    assert_eq!(res.istop, 1);
    let res2 = lsmr(a.as_ref(), &[1.0, 0.0, -1.0], LsmrOptions::default()).unwrap();
    assert_eq!(res, res2);
}

// ----------------------------------------------------------- validation

#[test]
fn dimension_errors() {
    let a = docstring_matrix();
    assert_eq!(
        lsmr(&a, &[1.0, 2.0], LsmrOptions::default()),
        Err(LsmrError::DimensionMismatch {
            what: "b",
            expected: 3,
            found: 2
        })
    );
    let x0 = [1.0];
    assert_eq!(
        lsmr(&a, &[1.0, 2.0, 3.0], LsmrOptions::default().x0(&x0)),
        Err(LsmrError::DimensionMismatch {
            what: "x0",
            expected: 2,
            found: 1
        })
    );
    let msg = lsmr(&a, &[1.0], LsmrOptions::default())
        .unwrap_err()
        .to_string();
    assert!(msg.contains("`b`"));
}

#[test]
fn matrix_validation_errors() {
    let bad =
        |r: Result<CsrMatrix, LsmrError>| assert!(matches!(r, Err(LsmrError::InvalidMatrix(_))));
    bad(CsrMatrix::new(2, 2, vec![0, 1], vec![0], vec![1.0])); // indptr length
    bad(CsrMatrix::new(2, 2, vec![1, 1, 1], vec![0], vec![1.0])); // indptr[0] != 0
    bad(CsrMatrix::new(
        2,
        2,
        vec![0, 2, 1],
        vec![0, 1],
        vec![1.0, 1.0],
    )); // decreasing
    bad(CsrMatrix::new(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 2],
        vec![1.0, 1.0],
    )); // col OOB
    bad(CsrMatrix::new(2, 2, vec![0, 1, 2], vec![0, 1], vec![1.0])); // len mismatch
    bad(CsrMatrix::new(
        2,
        2,
        vec![0, 1, 1],
        vec![0, 1],
        vec![1.0, 1.0],
    )); // last != nnz
    bad(CsrMatrix::from_dense(2, 2, &[1.0]));
    assert!(CscMatrix::new(2, 3, vec![0, 1, 2], vec![0, 1], vec![1.0, 1.0]).is_err());
    assert!(CscMatrix::new(2, 2, vec![0, 1, 2], vec![0, 2], vec![1.0, 1.0]).is_err());
    assert!(CooMatrix::new(2, 2, vec![0, 2], vec![0, 1], vec![1.0, 1.0]).is_err());
    assert!(CooMatrix::new(2, 2, vec![0, 1], vec![0, 5], vec![1.0, 1.0]).is_err());
    assert!(CooMatrix::new(2, 2, vec![0], vec![0, 1], vec![1.0, 1.0]).is_err());
    assert!(DenseMatrix::new(2, 2, vec![1.0; 3]).is_err());
    assert!(DenseMatrix::from_rows(&[vec![1.0, 2.0], vec![3.0]]).is_err());
    let d = DenseMatrix::from_rows(&[[1.0, 2.0], [3.0, 4.0]]).unwrap();
    assert_eq!(d.row(1), &[3.0, 4.0]);
}

// ----------------------------------------------------------- sym_ortho

#[test]
fn sym_ortho_matches_scipy_cases() {
    assert_eq!(sym_ortho(3.0, 0.0), (1.0, 0.0, 3.0));
    assert_eq!(sym_ortho(-3.0, 0.0), (-1.0, 0.0, 3.0));
    assert_eq!(sym_ortho(0.0, 0.0), (0.0, 0.0, 0.0));
    assert_eq!(sym_ortho(0.0, -2.0), (0.0, -1.0, 2.0));
    for &(a, b) in &[
        (3.0, 4.0),
        (4.0, 3.0),
        (-1e-3, 7.0),
        (5.0, -1e-8),
        (-2.0, -2.0),
    ] {
        let (c, s, r) = sym_ortho(a, b);
        assert!((c * c + s * s - 1.0).abs() < 1e-15);
        assert!((c * a + s * b - r).abs() < 1e-12 * r);
        assert!((-s * a + c * b).abs() < 1e-12 * r);
        assert!(r > 0.0);
    }
    let (c, s, r) = sym_ortho(f64::NAN, 1.0);
    assert!(c.is_nan() && s.is_nan() && r.is_nan());
}

#[test]
fn options_defaults_match_scipy() {
    let o = LsmrOptions::default();
    assert_eq!(o.damp, 0.0);
    assert_eq!(o.atol, 1e-6);
    assert_eq!(o.btol, 1e-6);
    assert_eq!(o.conlim, 1e8);
    assert_eq!(o.maxiter, None);
    assert!(!o.show);
    assert!(o.x0.is_none());
    assert_eq!(LsmrOptions::new(), o);
}

#[test]
fn show_does_not_change_result() {
    let a = docstring_matrix();
    let b = [1.0, 0.01, -1.0];
    let quiet = lsmr(&a, &b, LsmrOptions::default()).unwrap();
    let loud = lsmr(&a, &b, LsmrOptions::default().show(true)).unwrap();
    assert_eq!(quiet, loud);
}

trait UniformVec {
    fn uniform_vec(self, n: usize) -> Vec<f64>;
}
impl UniformVec for Rng {
    fn uniform_vec(mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.uniform()).collect()
    }
}
