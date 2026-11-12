#pragma OPENCL EXTENSION cl_khr_fp16 : enable

kernel void dense_mm(
    global half *result,
    global half *first,
    global half *second,

    const ulong first_dim,
    const ulong second_dim,
    const ulong third_dim
) {
    const size_t i = get_global_id(0);
    const size_t j = get_global_id(1);

    half cell_result = 0;

    if (i >= first_dim || j >= third_dim) return;

    for (ulong k = 0; k < second_dim; k++) {
        cell_result += first[i * second_dim + k] * second[k * third_dim + j];
    }

    result[i * third_dim + j] = cell_result;
}