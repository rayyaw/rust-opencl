use half::f16;

use crate::bo::matrix::DenseMatrix;

pub trait DenseMatrixManager {
    fn dense_mm(
        &self,
        first: &DenseMatrix<f16>,
        second: &DenseMatrix<f16>,
    ) -> impl std::future::Future<Output = DenseMatrix<f16>>;
}
