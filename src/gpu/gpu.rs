use std::mem::MaybeUninit;
use std::{fs, ptr};

use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices};
use opencl3::error_codes::ClError;
use opencl3::kernel::Kernel;
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, ClMem};
use opencl3::program::Program;
use opencl3::types::CL_NON_BLOCKING;

use crate::gpu::async_base::wait_for_event_async;

pub fn get_context() -> Context {
    let device = get_all_devices(CL_DEVICE_TYPE_GPU)
        .expect("OpenCL must be installed")
        .iter()
        .map(|device_id| {
            return Device::new(*device_id);
        })
        .max_by_key(|device| device.max_compute_units().unwrap_or(0))
        .expect("There should be at least one available GPU");

    let context = Context::from_device(&device).expect("Failed to create context");

    assert!(
        device.extensions().unwrap().contains("cl_khr_fp16"),
        "Your device must support half-precision floating point!",
    );

    return context;
}

pub fn get_kernel(context: &Context, kernel_name: &str, source_file: &str) -> Kernel {
    let source_code =
        fs::read_to_string(source_file).expect(&format!("Source file {} must exist", source_file));

    let program = Program::create_and_build_from_source(context, &source_code, "")
        .expect("Program must exist and must be valid OpenCL code");

    return Kernel::create(&program, kernel_name).expect("Failed to create kernel");
}

pub async fn write_buffer<T>(
    context: &Context,
    queue: &CommandQueue,
    data: &Vec<T>,
) -> Result<Buffer<T>, ClError> {
    return write_buffer_with_flags(context, queue, data, CL_MEM_READ_ONLY).await;
}

pub async fn write_buffer_with_flags<T>(
    context: &Context,
    queue: &CommandQueue,
    data: &Vec<T>,
    flags: u64,
) -> Result<Buffer<T>, ClError> {
    unsafe {
        let mut buffer = Buffer::<T>::create(&context, flags, data.len(), ptr::null_mut())?;

        let event = queue.enqueue_write_buffer(&mut buffer, CL_NON_BLOCKING, 0, data, &[])?;

        wait_for_event_async(event).await?;

        return Ok(buffer);
    }
}

pub async fn read_buffer<T>(queue: &CommandQueue, buffer: &Buffer<T>) -> Result<Vec<T>, ClError> {
    let size_bytes = buffer.size()?;
    let len = size_bytes / size_of::<T>();

    let mut data: Vec<MaybeUninit<T>> = Vec::with_capacity(len);

    unsafe {
        data.set_len(len);

        let event = queue.enqueue_read_buffer(
            buffer,
            CL_NON_BLOCKING,
            0,
            std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut T, len),
            &[],
        )?;

        queue.flush()?;
        wait_for_event_async(event).await?;

        let ptr = data.as_mut_ptr() as *mut T;
        let capacity = data.capacity();

        std::mem::forget(data);

        Ok(Vec::from_raw_parts(ptr, len, capacity))
    }
}
