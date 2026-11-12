#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define BLOCK_WIDTH 16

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

    const size_t local_x = get_local_id(0);
    const size_t local_y = get_local_id(1);

    // FIXME: try larger tiles with N inserts per thread
    __local half first_tile[BLOCK_WIDTH][BLOCK_WIDTH];
    __local half second_tile[BLOCK_WIDTH][BLOCK_WIDTH];

    half cell_result = 0;

    for (size_t k = 0; k < second_dim; k += BLOCK_WIDTH) {
        first_tile[local_x][local_y] = 0;
        second_tile[local_x][local_y] = 0;

        if (i < first_dim && k + local_y < second_dim) {
            first_tile[local_x][local_y] = first[i * second_dim + k + local_y];
        }

        if (j < third_dim && k + local_x < second_dim) {
            second_tile[local_x][local_y] = second[(k + local_x) * third_dim + j];
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        size_t remaining_dim = min((size_t) BLOCK_WIDTH, second_dim - k);

        for (size_t local_k = 0; local_k < remaining_dim; local_k++) {
            cell_result += first_tile[local_x][local_k] * second_tile[local_k][local_y];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (i < first_dim && j < third_dim) {
        result[i * third_dim + j] = cell_result;
    }
}