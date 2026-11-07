use std::sync::Arc;

use futures::future::try_join_all;
use half::f16;
use opencl3::{
    memory::{Buffer, CL_MEM_WRITE_ONLY},
    types::{cl_half, cl_ulong},
};

use crate::{
    bo::matrix::{DenseMatrix, Matrix},
    linalg::dense_matrix_manager::DenseMatrixManager,
    manager::open_cl_manager::OpenClManager,
};

pub struct GpuDenseMatrixManager {
    open_cl_manager: Arc<OpenClManager>,
}

impl GpuDenseMatrixManager {
    const KERNEL_NAME: &str = "dense_mm";

    pub fn new(open_cl_manager: Arc<OpenClManager>) -> GpuDenseMatrixManager {
        open_cl_manager
            .import_kernel(GpuDenseMatrixManager::KERNEL_NAME, "kernel/dense_mm.cl")
            .expect("dense_mm kernel must be valid");

        Self {
            open_cl_manager: open_cl_manager,
        }
    }
}

impl DenseMatrixManager for GpuDenseMatrixManager {
    async fn dense_mm(
        &self,
        first: &DenseMatrix<f16>,
        second: &DenseMatrix<f16>,
    ) -> DenseMatrix<f16> {
        assert_eq!(first.get_column_count(), second.get_row_count());

        let flat_first = first.raw();
        let flat_second = second.raw();

        let first_dim = first.get_row_count();
        let second_dim = second.get_row_count();
        let third_dim = second.get_column_count();

        let device_inputs = try_join_all(vec![
            self.open_cl_manager.send_to_device(&flat_first),
            self.open_cl_manager.send_to_device(&flat_second),
        ])
        .await
        .expect("GPU memory write must succeed");

        let output: Buffer<cl_half> = unsafe {
            self.open_cl_manager
                .device_malloc(first_dim * third_dim, CL_MEM_WRITE_ONLY)
                .expect("Memory allocation must succeed")
        };

        let block_size = 8;
        let global_work_size = [
            ((first_dim + block_size - 1) / block_size) * block_size,
            ((third_dim + block_size - 1) / block_size) * block_size,
        ];

        println!("kernel execution started");

        unsafe {
            self.open_cl_manager
                .execute_kernel(GpuDenseMatrixManager::KERNEL_NAME, |execute_kernel| {
                    execute_kernel
                        .set_arg(&output)
                        .set_arg(&device_inputs[0])
                        .set_arg(&device_inputs[1])
                        .set_arg(&(first_dim as cl_ulong))
                        .set_arg(&(second_dim as cl_ulong))
                        .set_arg(&(third_dim as cl_ulong))
                        .set_local_work_sizes(&[block_size, block_size])
                        .set_global_work_sizes(&global_work_size);
                })
                .await
                .expect("Kernel must execute successfully")
        };

        let output_host: Vec<_> = self
            .open_cl_manager
            .send_to_host(&output)
            .await
            .expect("Memory must copy from device to host successfully")
            .iter()
            .map(|it| f16::from_bits(*it))
            .collect();

        return DenseMatrix::new(&output_host, first_dim, third_dim);
    }
}

#[cfg(test)]
mod tests {}
