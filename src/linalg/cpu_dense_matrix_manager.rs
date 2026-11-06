use half::f16;

use crate::{
    bo::matrix::{DenseMatrix, Matrix},
    linalg::dense_matrix_manager::DenseMatrixManager,
};

pub struct CpuDenseMatrixManager {}

impl CpuDenseMatrixManager {
    pub fn new() -> CpuDenseMatrixManager {
        Self {}
    }
}

impl DenseMatrixManager for CpuDenseMatrixManager {
    async fn dense_mm(
        &self,
        first: &DenseMatrix<f16>,
        second: &DenseMatrix<f16>,
    ) -> DenseMatrix<f16> {
        assert_eq!(first.get_column_count(), second.get_row_count());

        let mut output: Vec<f16> =
            vec![f16::from_f32(0.0); first.get_row_count() * second.get_column_count()];

        for i in 0..first.get_row_count() {
            for j in 0..second.get_column_count() {
                for k in 0..first.get_column_count() {
                    output[i * second.get_column_count() + j] += first[(i, k)] * second[(k, j)];
                }
            }
        }

        return DenseMatrix::new(&output, first.get_row_count(), second.get_column_count());
    }
}
