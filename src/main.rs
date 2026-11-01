use opencl3::device::{CL_DEVICE_TYPE_GPU, Device, get_all_devices};

fn main() {
    let device = get_all_devices(CL_DEVICE_TYPE_GPU)
        .expect("OpenCL must be installed")
        .iter()
        .map(|device_id| {
            return Device::new(*device_id);
        })
        .max_by_key(|device| {
            device.max_compute_units().unwrap_or(0)
        })
        .expect("There should be at least one available GPU");

    println!("DEVICE {:?} ============", device);
    println!("Name: {:?}", device.name());
    println!("Human-readable name: {:?}", device.board_name_amd());
    println!("SVM capability: {:X}", device.svm_mem_capability());
    println!("Built-in kernels: {:?}", device.built_in_kernels());
    println!("Error correction support: {:?}", device.error_correction_support());
    println!("Device global mem size: {:?}", device.global_mem_size());
    println!("Max compute units: {:?}", device.max_compute_units());
}
