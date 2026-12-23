//! The Rust snippets from README.md, kept compiling and correct.

use lsmr_rs::{lsmr, CsrMatrix, FnOperator, LsmrError, LsmrOptions};

#[test]
fn readme_quick_start() -> Result<(), LsmrError> {
    let a = CsrMatrix::new(3, 2, vec![0, 1, 3, 4], vec![0, 0, 1, 1], vec![1.0; 4])?;
    let b = [1.0, 0.01, -1.0];
    let res = lsmr(&a, &b, LsmrOptions::default().atol(1e-10).btol(1e-10))?;
    assert_eq!(res.istop, 2);
    assert!((res.x[0] - 1.003_333_333_333_333).abs() < 1e-10);
    assert!((res.x[1] + 0.996_666_666_666_667).abs() < 1e-10);
    Ok(())
}

#[test]
fn readme_matrix_free() -> Result<(), LsmrError> {
    let d = [1.0, 2.0, 3.0];
    let op = FnOperator::new(
        3,
        3,
        |x: &[f64], y: &mut [f64]| {
            for i in 0..3 {
                y[i] = d[i] * x[i]
            }
        },
        |x: &[f64], y: &mut [f64]| {
            for i in 0..3 {
                y[i] = d[i] * x[i]
            }
        },
    );
    let x0 = [0.9, 0.9, 0.9];
    let res = lsmr(
        &op,
        &[1.0, 2.0, 3.0],
        LsmrOptions::new().damp(1e-3).x0(&x0).maxiter(100),
    )?;
    assert!(res.x.iter().all(|v| (v - 1.0).abs() < 1e-5));
    Ok(())
}
