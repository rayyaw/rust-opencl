use std::{error::Error, ptr};

use futures::future::try_join_all;
use half::f16;
use opencl3::{
    command_queue::CommandQueue,
    kernel::ExecuteKernel,
    memory::{Buffer, CL_MEM_WRITE_ONLY},
    types::{cl_half, cl_ulong},
};
use rand::random_range;

use crate::gpu::{
    async_base::wait_for_event_async,
    gpu::{get_context, get_kernel, read_buffer, write_buffer},
};

mod gpu;

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let context = get_context();
    let kernel = get_kernel(&context, "vec_add", "kernel/vec_add.cl");
    let queue = CommandQueue::create_default(&context, 0).unwrap();

    let vector_size = 32767;

    let first_host: Vec<cl_half> = (0..vector_size)
        .map(|_| {
            let random = random_range(0..32767) as f32;
            let f16 = f16::from_f32(random);
            return f16.to_bits();
        })
        .collect();

    let second_host: Vec<cl_half> = (0..vector_size)
        .map(|_| {
            let random = random_range(0..32767) as f32;
            let f16 = f16::from_f32(random);
            return f16.to_bits();
        })
        .collect();

    let device_inputs = try_join_all(vec![
        write_buffer(&context, &queue, &first_host),
        write_buffer(&context, &queue, &second_host),
    ])
    .await
    .expect("GPU memory write must succeed");

    unsafe {
        let output =
            Buffer::<cl_half>::create(&context, CL_MEM_WRITE_ONLY, vector_size, ptr::null_mut())
                .expect("Memory allocation must succeed");

        let block_size = 64;
        let global_work_size = ((vector_size + block_size - 1) / block_size) * block_size;

        println!("kernel execution started");

        let execution = ExecuteKernel::new(&kernel)
            .set_arg(&output)
            .set_arg(&device_inputs[0])
            .set_arg(&device_inputs[1])
            .set_arg(&(vector_size as cl_ulong))
            .set_local_work_size(block_size)
            .set_global_work_size(global_work_size)
            .enqueue_nd_range(&queue)?;

        println!("kernel execution finished");

        wait_for_event_async(execution).await?;

        println!("kernel execution awaited");

        let output_host: Vec<_> = read_buffer(&queue, &output)
            .await?
            .iter()
            .map(|it| f16::from_bits(*it))
            .collect();
        // todo: emit GFLOPs

        println!("OUTPUT 1 {:?} ============", output_host[1]);
    }

    return Ok(());
}
