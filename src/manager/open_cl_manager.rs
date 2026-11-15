use std::collections::HashMap;
use std::error::Error;
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex, OnceLock};
use std::{fs, ptr};

use log::{debug, trace};
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices};
use opencl3::error_codes::ClError;
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, ClMem};
use opencl3::program::Program;
use opencl3::types::{CL_NON_BLOCKING, cl_mem_flags};

use crate::gpu::async_base::wait_for_event_async;

static OPENCL_MANAGER: OnceLock<Arc<OpenClManager>> = OnceLock::new();

pub struct OpenClManager {
    context: Context,
    queue: CommandQueue,

    kernels: Mutex<HashMap<String, Kernel>>,
}

impl OpenClManager {
    pub fn get() -> Arc<Self> {
        return Arc::clone(OPENCL_MANAGER.get_or_init(|| Arc::new(Self::new())));
    }

    fn new() -> Self {
        let device = get_all_devices(CL_DEVICE_TYPE_GPU)
            .expect("OpenCL must be installed")
            .iter()
            .map(|device_id| {
                return Device::new(*device_id);
            })
            .max_by_key(|device| device.max_compute_units().unwrap_or(0))
            .expect("There should be at least one available GPU");

        debug!("Vendor: {:?}", device.vendor());
        debug!("Device: {:?}", device.name());
        debug!("Driver: {:?}", device.driver_version());
        debug!("OpenCL version: {:?}", device.version());

        let context = Context::from_device(&device).expect("Failed to create context");

        assert!(
            device.extensions().unwrap().contains("cl_khr_fp16"),
            "Your device must support half-precision floating point!",
        );

        let queue = CommandQueue::create_default(&context, 0).unwrap();

        Self {
            context: context,
            queue: queue,

            kernels: Mutex::new(HashMap::new()),
        }
    }

    pub fn import_kernel(
        &self,
        kernel_name: &str,
        source_file: &str,
        compiler_args: &str,
        define_args: &HashMap<&str, &str>,
    ) -> Result<(), Box<dyn Error>> {
        if self.kernels.lock().unwrap().contains_key(kernel_name) {
            return Ok(());
        }

        let raw_source_code = fs::read_to_string(source_file)?;
        let source_code = self.add_defines_to_source_code(&raw_source_code, define_args);

        let program = Program::create_and_build_from_source(&self.context, &source_code, compiler_args)?;

        let kernel = Kernel::create(&program, kernel_name)?;
        self.kernels
            .lock()
            .unwrap()
            .insert(kernel_name.to_owned(), kernel);

        return Ok(());
    }

    fn add_defines_to_source_code(
        &self,
        source_code: &str,
        define_args: &HashMap<&str, &str>,
    ) -> String {
        let mut complete_program = "".to_owned();

        complete_program += "#define RUST_AUTO_COMPILE true\n";

        define_args.iter().for_each(|(key, val)| {
            complete_program += &format!("#define {key} {val}\n");
        });

        complete_program += source_code;
        trace!("Complete program: {}", complete_program);

        return complete_program;
    }

    pub async unsafe fn execute_kernel(
        &self,
        kernel_name: &str,
        configurator: impl FnOnce(&mut ExecuteKernel),
    ) -> Result<(), ClError> {
        let kernels = self.kernels.lock().unwrap();
        let kernel = &kernels[kernel_name];

        let mut execute_kernel = ExecuteKernel::new(kernel);
        configurator(&mut execute_kernel);

        let execution = unsafe { execute_kernel.enqueue_nd_range(&self.queue) }?;

        drop(kernels); // Manually unlock mutex

        return wait_for_event_async(execution).await;
    }

    pub async fn send_to_device<T>(&self, data: &Vec<T>) -> Result<Buffer<T>, ClError> {
        unsafe {
            let mut buffer =
                Buffer::<T>::create(&self.context, CL_MEM_READ_ONLY, data.len(), ptr::null_mut())?;

            let event =
                self.queue
                    .enqueue_write_buffer(&mut buffer, CL_NON_BLOCKING, 0, data, &[])?;

            wait_for_event_async(event).await?;

            return Ok(buffer);
        }
    }

    pub async fn send_to_host<T>(&self, buffer: &Buffer<T>) -> Result<Vec<T>, ClError> {
        let size_bytes = buffer.size()?;
        let len = size_bytes / size_of::<T>();

        let mut data: Vec<MaybeUninit<T>> = Vec::with_capacity(len);

        unsafe {
            data.set_len(len);

            let event = self.queue.enqueue_read_buffer(
                buffer,
                CL_NON_BLOCKING,
                0,
                std::slice::from_raw_parts_mut(data.as_mut_ptr() as *mut T, len),
                &[],
            )?;

            self.queue.flush()?;
            wait_for_event_async(event).await?;

            let ptr = data.as_mut_ptr() as *mut T;
            let capacity = data.capacity();

            std::mem::forget(data);

            Ok(Vec::from_raw_parts(ptr, len, capacity))
        }
    }

    pub unsafe fn device_malloc<T>(
        &self,
        size: usize,
        flags: cl_mem_flags,
    ) -> Result<Buffer<T>, ClError> {
        unsafe { Buffer::<T>::create(&self.context, flags, size, ptr::null_mut()) }
    }
}

#[cfg(test)]
mod tests {
    use half::f16;
    use opencl3::{memory::CL_MEM_WRITE_ONLY, types::cl_ulong};
    use rand::random_range;
    use std::{collections::HashMap, sync::{Arc, LazyLock}};

    use crate::manager::open_cl_manager::OpenClManager;

    static OPEN_CL_MANAGER: LazyLock<Arc<OpenClManager>> = LazyLock::new(|| OpenClManager::get());

    #[tokio::test]
    async fn gpu_memory_roundtrip() {
        let random_data: Vec<f16> = (0..100)
            .map(|_| f16::from_f32(random_range(0.0..15.0)))
            .collect();

        let device = OPEN_CL_MANAGER
            .send_to_device(&random_data)
            .await
            .expect("Host -> Device copy must succeed");
        let host = OPEN_CL_MANAGER
            .send_to_host(&device)
            .await
            .expect("Device -> Host copy must succeed");

        assert_eq!(random_data, host);
    }

    #[tokio::test]
    async fn basic_kernel_with_malloc() {
        OPEN_CL_MANAGER
            .import_kernel("basic", "testdata/kernel/basic.cl", "", &HashMap::new())
            .expect("Kernel import must succeed");

        let device = unsafe { OPEN_CL_MANAGER.device_malloc::<usize>(100, CL_MEM_WRITE_ONLY) }
            .expect("device_malloc must succeed");

        unsafe {
            OPEN_CL_MANAGER.execute_kernel("basic", |execute_kernel| {
                execute_kernel
                    .set_arg(&device)
                    .set_arg(&(100 as cl_ulong))
                    .set_global_work_size(100);
            })
        }
        .await
        .expect("Kernel execution must succeed");

        let host: Vec<usize> = OPEN_CL_MANAGER
            .send_to_host(&device)
            .await
            .expect("Device -> Host copy must succeed");

        assert!(host.iter().all(|it| *it == 1));
    }

    #[tokio::test]
    async fn test_custom_arguments() {
        OPEN_CL_MANAGER
            .import_kernel(
                "with_arguments", 
                "testdata/kernel/with_arguments.cl",
                "",
                &HashMap::from([
                    ("RESULT_VALUE", "10")
                ])
            )
            .expect("Kernel import must succeed");

        let device = unsafe { OPEN_CL_MANAGER.device_malloc::<usize>(100, CL_MEM_WRITE_ONLY) }
            .expect("device_malloc must succeed");

        unsafe {
            OPEN_CL_MANAGER.execute_kernel("with_arguments", |execute_kernel| {
                execute_kernel
                    .set_arg(&device)
                    .set_arg(&(100 as cl_ulong))
                    .set_global_work_size(100);
            })
        }
        .await
        .expect("Kernel execution must succeed");

        let host: Vec<usize> = OPEN_CL_MANAGER
            .send_to_host(&device)
            .await
            .expect("Device -> Host copy must succeed");

        assert!(host.iter().all(|it| *it == 10));
    }
}
