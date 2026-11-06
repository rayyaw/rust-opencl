use std::error::Error;

use half::f16;
use opencl3::command_queue::CommandQueue;
use rand::RngExt;

use crate::{
    bo::matrix::{DenseMatrix, Matrix},
    gpu::gpu::get_context,
    linalg::{
        cpu_dense_matrix_manager::CpuDenseMatrixManager, dense_matrix_manager::DenseMatrixManager,
        gpu_dense_matrix_manager::GpuDenseMatrixManager,
    },
};

mod bo;
mod gpu;
mod linalg;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let context = get_context();
    let queue = CommandQueue::create_default(&context, 0).unwrap();

    let matrix_size = 3;

    let mut rng = rand::rng();

    let first_data: Vec<f16> = (0..matrix_size * matrix_size)
        .map(|_| f16::from_f32(rng.random_range(0.0..15.0)))
        .collect();

    let second_data: Vec<f16> = (0..matrix_size * matrix_size)
        .map(|_| f16::from_f32(rng.random_range(0.0..15.0)))
        .collect();

    let first = DenseMatrix::new(&first_data, matrix_size, matrix_size);
    let second = DenseMatrix::new(&second_data, matrix_size, matrix_size);

    let cpu_matrix_manager = CpuDenseMatrixManager::new();
    let matrix_manager = GpuDenseMatrixManager::new(&context, &queue);

    let cpu_output = cpu_matrix_manager.dense_mm(&first, &second).await;
    let output = matrix_manager.dense_mm(&first, &second).await;

    const FP16_EPSILON: f32 = 0.0009765625;
    const TOLERANCE_ULPS: f32 = 1.0;

    assert_eq!(cpu_output.get_row_count(), output.get_row_count());
    assert_eq!(cpu_output.get_column_count(), output.get_column_count());

    for (i, (cpu, gpu)) in cpu_output.raw().iter().zip(output.raw().iter()).enumerate() {
        let cpu = cpu.to_f32();
        let gpu = gpu.to_f32();
        let tolerance = cpu.abs().max(gpu.abs()) * FP16_EPSILON * TOLERANCE_ULPS;

        assert!(
            (cpu - gpu).abs() <= tolerance,
            "Mismatch at index {}: CPU={}, GPU={}, diff={}, tolerance={}",
            i,
            cpu,
            gpu,
            (cpu - gpu).abs(),
            tolerance
        );
    }

    return Ok(());
}
