#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef RUST_AUTO_COMPILE
    // Retained for syntax highlighting
    #define BLOCK_WIDTH 16
    #define FLOAT_T half
#endif

kernel void dense_mm(
    global FLOAT_T *result,
    constant FLOAT_T *first,
    constant FLOAT_T *second,

    const ulong first_dim,
    const ulong second_dim,
    const ulong third_dim
) {
    const size_t i = get_global_id(0);
    const size_t j = get_global_id(1);

    const size_t local_x = get_local_id(0);
    const size_t local_y = get_local_id(1);

    local FLOAT_T first_tile[BLOCK_WIDTH][BLOCK_WIDTH];
    local FLOAT_T second_tile[BLOCK_WIDTH][BLOCK_WIDTH];

    FLOAT_T cell_result = 0;

    for (size_t k = 0; k < second_dim; k += BLOCK_WIDTH) {
        // First matrix: reversed loading
        if (j < first_dim && k + local_x < second_dim) {
            first_tile[local_y][local_x] =
                first[j * second_dim + k + local_x];
        } else {
            first_tile[local_y][local_x] = 0;
        }

        // Second matrix: non-reversed loading
        if (i < third_dim && k + local_y < second_dim) {
            second_tile[local_y][local_x] =
                second[(k + local_y) * third_dim + i];
        } else {
            second_tile[local_y][local_x] = 0;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        size_t remaining_dim =
            min((size_t)BLOCK_WIDTH, second_dim - k);

        for (size_t local_k = 0; local_k < remaining_dim; local_k++) {
            cell_result +=
                first_tile[local_y][local_k] *
                second_tile[local_k][local_x];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (i < third_dim && j < first_dim) {
        result[j * third_dim + i] = cell_result;
    }
}