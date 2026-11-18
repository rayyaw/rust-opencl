#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef RUST_AUTO_COMPILE
    // Retained for syntax highlighting
    #define BLOCK_WIDTH 16
    #define OUTPUT_WIDTH 2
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
    // Base coordinates
    size_t base_x = get_global_id(0) * OUTPUT_WIDTH;
    size_t base_y = get_global_id(1) * OUTPUT_WIDTH;

    size_t base_tile_x = get_local_id(0) * OUTPUT_WIDTH;
    size_t base_tile_y = get_local_id(1) * OUTPUT_WIDTH;

    // fixme: increase num elts along the m/n dimension to increase reuse
    local FLOAT_T first_tile[OUTPUT_WIDTH * BLOCK_WIDTH][OUTPUT_WIDTH * BLOCK_WIDTH];
    local FLOAT_T second_tile[OUTPUT_WIDTH * BLOCK_WIDTH][OUTPUT_WIDTH * BLOCK_WIDTH];

    // fixme: use more elements
    FLOAT_T c00 = 0;
    FLOAT_T c01 = 0;
    FLOAT_T c10 = 0;
    FLOAT_T c11 = 0;

    for (size_t k = 0; k < second_dim; k += BLOCK_WIDTH * OUTPUT_WIDTH) {
        // First matrix: reversed loading
        #pragma unroll
        for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_WIDTH; dx++) {
                size_t row = base_y + dy;
                size_t col = k + base_tile_x + dx;

                first_tile[base_tile_y + dy][base_tile_x + dx] =
                    (row < first_dim && col < second_dim)
                        ? first[row * second_dim + col]
                        : (FLOAT_T)0;
            }
        }

        // Second matrix: non-reversed loading
        #pragma unroll
        for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_WIDTH; dx++) {
                size_t row = k + base_tile_y + dy;
                size_t col = base_x + dx;

                second_tile[base_tile_y + dy][base_tile_x + dx] =
                    (row < second_dim && col < third_dim)
                        ? second[row * third_dim + col]
                        : (FLOAT_T)0;
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        size_t remaining_dim =
            min((size_t)BLOCK_WIDTH * OUTPUT_WIDTH, second_dim - k);

        #pragma unroll 4
        for (size_t local_k = 0; local_k < remaining_dim; local_k++) {
            FLOAT_T a0 =
                first_tile[base_tile_y][local_k];

            FLOAT_T a1 =
                first_tile[base_tile_y + 1][local_k];

            FLOAT_T b0 =
                second_tile[local_k][base_tile_x];

            FLOAT_T b1 =
                second_tile[local_k][base_tile_x + 1];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (base_x < third_dim && base_y < first_dim)
        result[base_y * third_dim + base_x] = c00;

    if (base_x + 1 < third_dim && base_y < first_dim)
        result[base_y * third_dim + base_x + 1] = c01;

    if (base_x < third_dim && base_y + 1 < first_dim)
        result[(base_y + 1) * third_dim + base_x] = c10;

    if (base_x + 1 < third_dim && base_y + 1 < first_dim)
        result[(base_y + 1) * third_dim + base_x + 1] = c11;
}