use std::ptr;

use futures::future::try_join_all;
use half::f16;
use opencl3::{
    command_queue::CommandQueue,
    context::Context,
    kernel::{ExecuteKernel, Kernel},
    memory::{Buffer, CL_MEM_WRITE_ONLY},
    types::{cl_half, cl_ulong},
};

use crate::{
    bo::matrix::{DenseMatrix, Matrix},
    gpu::{
        async_base::wait_for_event_async,
        gpu::{get_kernel, read_buffer, write_buffer},
    },
    linalg::dense_matrix_manager::DenseMatrixManager,
};

pub struct GpuDenseMatrixManager<'a> {
    context: &'a Context,
    queue: &'a CommandQueue,

    kernel: Kernel,
}

impl<'a> GpuDenseMatrixManager<'a> {
    pub fn new(context: &'a Context, queue: &'a CommandQueue) -> GpuDenseMatrixManager<'a> {
        let kernel = get_kernel(&context, "dense_mm", "kernel/dense_mm.cl");

        Self {
            context: context,
            queue: queue,
            kernel: kernel,
        }
    }
}

impl<'a> DenseMatrixManager for GpuDenseMatrixManager<'a> {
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
            write_buffer(&self.context, &self.queue, &flat_first),
            write_buffer(&self.context, &self.queue, &flat_second),
        ])
        .await
        .expect("GPU memory write must succeed");

        let output = unsafe {
            Buffer::<cl_half>::create(
                &self.context,
                CL_MEM_WRITE_ONLY,
                first_dim * third_dim,
                ptr::null_mut(),
            )
            .expect("Memory allocation must succeed")
        };

        let block_size = 8;
        let global_work_size = [
            ((first_dim + block_size - 1) / block_size) * block_size,
            ((third_dim + block_size - 1) / block_size) * block_size,
        ];

        println!("kernel execution started");

        unsafe {
            let execution = ExecuteKernel::new(&self.kernel)
                .set_arg(&output)
                .set_arg(&device_inputs[0])
                .set_arg(&device_inputs[1])
                .set_arg(&(first_dim as cl_ulong))
                .set_arg(&(second_dim as cl_ulong))
                .set_arg(&(third_dim as cl_ulong))
                .set_local_work_sizes(&[block_size, block_size])
                .set_global_work_sizes(&global_work_size)
                .enqueue_nd_range(&self.queue)
                .expect("Kernel execution must start");

            wait_for_event_async(execution)
                .await
                .expect("Kernel execution must succeed");
        };

        let output_host: Vec<_> = read_buffer(&self.queue, &output)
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
    
}