use std::{collections::HashMap, sync::{Arc, OnceLock}, time::Instant};

use futures::future::try_join_all;
use half::f16;
use log::debug;
use opencl3::{
    memory::{Buffer, CL_MEM_WRITE_ONLY},
    types::{cl_half, cl_ulong},
};
use num::integer::div_ceil;

use crate::{
    bo::matrix::{DenseMatrix, Matrix},
    manager::{dense_matrix_manager::DenseMatrixManager, open_cl_manager::OpenClManager},
};

static GPU_DENSE_MATRIX_MANAGER: OnceLock<Arc<GpuDenseMatrixManager>> = OnceLock::new();

pub struct GpuDenseMatrixManager {
    open_cl_manager: Arc<OpenClManager>,
}

impl GpuDenseMatrixManager {
    const ONE_TRILLION: f64 = 1_000_000_000_000.0;
    const KERNEL_NAME: &str = "dense_mm";

    const OPEN_CL_BLOCK_SIZE_KEY: &str = "BLOCK_WIDTH";
    const KERNEL_BLOCK_WIDTH: usize = 16;

    const OPEN_CL_TILE_WIDTH_KEY: &str = "TILE_WIDTH";
    const KERNEL_TILE_WIDTH: usize = 4;

    const OPEN_CL_OUTPUT_X_KEY: &str = "OUTPUT_X";
    const KERNEL_OUTPUT_X: usize = 8;

    const OPEN_CL_OUTPUT_Y_KEY: &str = "OUTPUT_Y";
    const KERNEL_OUTPUT_Y: usize = 8;

    const OPEN_CL_DATATYPE_KEY: &str = "FLOAT_T";
    const OPEN_CL_DATATYPE_VAL: &str = "half";

    const OPEN_CL_DATATYPE2_KEY: &str = "FLOAT_T2";

    pub fn get() -> Arc<Self> {
        return Arc::clone(
            GPU_DENSE_MATRIX_MANAGER.get_or_init(|| Arc::new(Self::new(OpenClManager::get()))),
        );
    }

    pub fn new(open_cl_manager: Arc<OpenClManager>) -> GpuDenseMatrixManager {
        let stringified_block_width = GpuDenseMatrixManager::KERNEL_BLOCK_WIDTH.to_string();
        let stringified_tile_width = GpuDenseMatrixManager::KERNEL_TILE_WIDTH.to_string();
        let stringified_output_x = GpuDenseMatrixManager::KERNEL_OUTPUT_X.to_string();
        let stringified_output_y = GpuDenseMatrixManager::KERNEL_OUTPUT_Y.to_string();

        let datatype2_val = format!("{}2", GpuDenseMatrixManager::OPEN_CL_DATATYPE_VAL);

        let kernel_defines: HashMap<&str, &str> = HashMap::from([
            (GpuDenseMatrixManager::OPEN_CL_BLOCK_SIZE_KEY, stringified_block_width.as_ref()),

            (GpuDenseMatrixManager::OPEN_CL_TILE_WIDTH_KEY, stringified_tile_width.as_ref()),
            (GpuDenseMatrixManager::OPEN_CL_OUTPUT_X_KEY, stringified_output_x.as_ref()),
            (GpuDenseMatrixManager::OPEN_CL_OUTPUT_Y_KEY, stringified_output_y.as_ref()),

            (GpuDenseMatrixManager::OPEN_CL_DATATYPE_KEY, GpuDenseMatrixManager::OPEN_CL_DATATYPE_VAL),
            (GpuDenseMatrixManager::OPEN_CL_DATATYPE2_KEY, &datatype2_val),
        ]);

        open_cl_manager
            .import_kernel(
                GpuDenseMatrixManager::KERNEL_NAME, 
                "kernel/dense_mm.cl",
                "",
                &kernel_defines,
            )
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

        let global_work_size = [
            div_ceil(div_ceil(third_dim, GpuDenseMatrixManager::KERNEL_OUTPUT_X), GpuDenseMatrixManager::KERNEL_BLOCK_WIDTH) * GpuDenseMatrixManager::KERNEL_BLOCK_WIDTH,
            div_ceil(div_ceil(first_dim, GpuDenseMatrixManager::KERNEL_OUTPUT_Y), GpuDenseMatrixManager::KERNEL_BLOCK_WIDTH) * GpuDenseMatrixManager::KERNEL_BLOCK_WIDTH,
        ];

        debug!("kernel execution started with global work size of {:?}. m = {first_dim}, k = {second_dim}, n = {third_dim}", global_work_size);

        let entry_time = Instant::now();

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
                        .set_local_work_sizes(&[GpuDenseMatrixManager::KERNEL_BLOCK_WIDTH, GpuDenseMatrixManager::KERNEL_BLOCK_WIDTH])
                        .set_global_work_sizes(&global_work_size);
                })
                .await
                .expect("Kernel must execute successfully")
        };

        let execution_time = entry_time.elapsed();
        let flops = 2 * first_dim * second_dim * third_dim;

        let tflops_per_s = (flops as f64) / execution_time.as_secs_f64() / GpuDenseMatrixManager::ONE_TRILLION;
        debug!("Execution time: {:?}", execution_time);
        debug!("Raw TFLOP/s: {tflops_per_s}");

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
mod tests {
    use half::f16;
    use rand::random_range;

    use crate::{
        bo::matrix::{DenseMatrix, Matrix},
        manager::{
            cpu_dense_matrix_manager::CpuDenseMatrixManager,
            dense_matrix_manager::DenseMatrixManager,
            gpu_dense_matrix_manager::GpuDenseMatrixManager,
        },
    };

    fn random_f16_matrix(rows: usize, cols: usize) -> DenseMatrix<f16> {
        let random_vector: Vec<f16> = (0..rows * cols)
            .map(|_| f16::from_f32(random_range(0.0..15.0)))
            .collect();

        return DenseMatrix::new(&random_vector, rows, cols);
    }

    fn assert_matrix_eq(first: DenseMatrix<f16>, second: DenseMatrix<f16>) {
        const FP16_EPSILON: f32 = 0.0009765625;
        const TOLERANCE_ULPS: f32 = 4.0;

        assert_eq!(first.get_row_count(), second.get_row_count());
        assert_eq!(first.get_column_count(), second.get_column_count());

        for (i, (item1, item2)) in first.raw().iter().zip(second.raw().iter()).enumerate() {
            let item1 = item1.to_f32();
            let item2 = item2.to_f32();
            let tolerance = item1.abs().max(item2.abs()) * FP16_EPSILON * TOLERANCE_ULPS;

            assert!(
                (item1 - item2).abs() <= tolerance,
                "Mismatch at index {}: item1={}, item2={}, diff={}, tolerance={}",
                i,
                item1,
                item2,
                (item1 - item2).abs(),
                tolerance
            );
        }
    }

    async fn test_random_with_size(first_dim: usize, second_dim: usize, third_dim: usize) {
        let first = random_f16_matrix(first_dim, second_dim);
        let second = random_f16_matrix(second_dim, third_dim);

        let cpu_matrix_manager = CpuDenseMatrixManager::get();
        let gpu_matrix_manager = GpuDenseMatrixManager::get();

        let cpu_output = cpu_matrix_manager.dense_mm(&first, &second).await;
        let gpu_output = gpu_matrix_manager.dense_mm(&first, &second).await;

        assert_matrix_eq(cpu_output, gpu_output);
    }
    
    #[tokio::test]
    async fn test_small_square_two_matrix() {
        test_random_with_size(2, 2, 2).await;
    }

    #[tokio::test]
    async fn test_small_square_three_matrix() {
        test_random_with_size(3, 3, 3).await;
    }

    #[tokio::test]
    async fn test_small_square_four_matrix() {
        test_random_with_size(4, 4, 4).await;
    }
    
    #[tokio::test]
    async fn test_medium_square_aligned_matrix() {
        test_random_with_size(64, 64, 64).await;
    }

    #[tokio::test]
    async fn test_medium_non_square_partially_aligned_matrix() {
        test_random_with_size(15, 64, 64).await;
        test_random_with_size(64, 15, 64).await;
        test_random_with_size(64, 64, 15).await;
    }

    #[tokio::test]
    async fn test_medium_square_non_aligned_matrix() {
        test_random_with_size(15, 15, 15).await;
    }

    #[tokio::test]
    async fn test_non_block_aligned() {
        test_random_with_size(100, 100, 100).await;
    }

    #[tokio::test]
    async fn test_non_square_aligned_matrix() {
        test_random_with_size(8, 16, 32).await;
    }

    #[tokio::test]
    async fn test_non_square_non_aligned_matrix() {
        test_random_with_size(25, 80, 37).await;
    }

    #[tokio::test]
    async fn test_large() {
        test_random_with_size(256, 256, 256).await;
    }
}
