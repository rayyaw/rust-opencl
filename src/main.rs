use std::error::Error;

use env_logger::{Env, Target};
use half::f16;
use rand::RngExt;

use crate::{
    bo::matrix::DenseMatrix,
    manager::{
        dense_matrix_manager::DenseMatrixManager, gpu_dense_matrix_manager::GpuDenseMatrixManager,
    },
};

mod bo;
mod gpu;
mod manager;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    env_logger::Builder::from_env(
        Env::default().default_filter_or("debug")
    )
    .target(Target::Stdout)
    .init();

    let mut rng = rand::rng();

    // sacrificial pass to enable the profiler
    let matrix_size = 1;

    let first_data: Vec<f16> = (0..matrix_size * matrix_size)
        .map(|_| f16::from_f32(rng.random_range(0.0..15.0)))
        .collect();

    let second_data: Vec<f16> = (0..matrix_size * matrix_size)
        .map(|_| f16::from_f32(rng.random_range(0.0..15.0)))
        .collect();

    let first = DenseMatrix::new(&first_data, matrix_size, matrix_size);
    let second = DenseMatrix::new(&second_data, matrix_size, matrix_size);

    let matrix_manager = GpuDenseMatrixManager::get();

    let _ = matrix_manager.dense_mm(&first, &second).await;
    println!("passed");

    let matrix_size = 8192;

    let first_data: Vec<f16> = (0..matrix_size * matrix_size)
        .map(|_| f16::from_f32(rng.random_range(0.0..15.0)))
        .collect();

    let second_data: Vec<f16> = (0..matrix_size * matrix_size)
        .map(|_| f16::from_f32(rng.random_range(0.0..15.0)))
        .collect();

    let first = DenseMatrix::new(&first_data, matrix_size, matrix_size);
    let second = DenseMatrix::new(&second_data, matrix_size, matrix_size);

    let matrix_manager = GpuDenseMatrixManager::get();

    let _ = matrix_manager.dense_mm(&first, &second).await;
    println!("passed");

    return Ok(());
}
