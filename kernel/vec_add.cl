#pragma OPENCL EXTENSION cl_khr_fp16 : enable

kernel void vec_add(
    global half *result,
    global half const *first,
    global half const *second,
    const ulong vector_length
) {
    const size_t i = get_global_id(0);
    if (i >= vector_length) return;

    result[i] = first[i] + second[i];
}