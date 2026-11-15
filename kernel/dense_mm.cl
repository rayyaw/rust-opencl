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
    const size_t i = get_global_id(0);
    const size_t j = get_global_id(1);

    const size_t local_x = get_local_id(0);
    const size_t local_y = get_local_id(1);

    local FLOAT_T first_tile[OUTPUT_WIDTH * BLOCK_WIDTH][OUTPUT_WIDTH * BLOCK_WIDTH];
    local FLOAT_T second_tile[OUTPUT_WIDTH * BLOCK_WIDTH][OUTPUT_WIDTH * BLOCK_WIDTH];

    FLOAT_T c00 = 0;
    FLOAT_T c01 = 0;
    FLOAT_T c10 = 0;
    FLOAT_T c11 = 0;

    for (size_t k = 0; k < second_dim; k += BLOCK_WIDTH * OUTPUT_WIDTH) {
        // Base coordinates
        size_t base_x = i * OUTPUT_WIDTH;
        size_t base_y = j * OUTPUT_WIDTH;

        size_t base_tile_x = local_x * OUTPUT_WIDTH;
        size_t base_tile_y = local_y * OUTPUT_WIDTH;

        // First matrix: reversed loading
        {
            size_t x = base_tile_x;
            size_t y = base_tile_y;

            size_t effective_y = base_y;

            if (effective_y < first_dim && k + x < second_dim)
                first_tile[y][x] = first[effective_y * second_dim + k + x];
            else
                first_tile[y][x] = 0;

            if (effective_y < first_dim && k + x + 1 < second_dim)
                first_tile[y][x + 1] = first[effective_y * second_dim + k + x + 1];
            else
                first_tile[y][x + 1] = 0;

            effective_y++;

            if (effective_y < first_dim && k + x < second_dim)
                first_tile[y + 1][x] = first[effective_y * second_dim + k + x];
            else
                first_tile[y + 1][x] = 0;

            if (effective_y < first_dim && k + x + 1 < second_dim)
                first_tile[y + 1][x + 1] = first[effective_y * second_dim + k + x + 1];
            else
                first_tile[y + 1][x + 1] = 0;
        }

        // Second matrix: non-reversed loading
        {
            size_t x = base_tile_x;
            size_t y = base_tile_y;

            size_t effective_x = base_x;

            if (effective_x < third_dim && k + y < second_dim)
                second_tile[y][x] = second[(k + y) * third_dim + effective_x];
            else
                second_tile[y][x] = 0;

            if (effective_x + 1 < third_dim && k + y < second_dim)
                second_tile[y][x + 1] = second[(k + y) * third_dim + effective_x + 1];
            else
                second_tile[y][x + 1] = 0;

            if (effective_x < third_dim && k + y + 1 < second_dim)
                second_tile[y + 1][x] = second[(k + y + 1) * third_dim + effective_x];
            else
                second_tile[y + 1][x] = 0;

            if (effective_x + 1 < third_dim && k + y + 1 < second_dim)
                second_tile[y + 1][x + 1] = second[(k + y + 1) * third_dim + effective_x + 1];
            else
                second_tile[y + 1][x + 1] = 0;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        size_t remaining_dim =
            min((size_t)BLOCK_WIDTH * OUTPUT_WIDTH, second_dim - k);

        #pragma unroll 4
        for (size_t local_k = 0; local_k < remaining_dim; local_k++) {
            FLOAT_T a0 =
                first_tile[local_y * OUTPUT_WIDTH][local_k];

            FLOAT_T a1 =
                first_tile[local_y * OUTPUT_WIDTH + 1][local_k];

            FLOAT_T b0 =
                second_tile[local_k][local_x * OUTPUT_WIDTH];

            FLOAT_T b1 =
                second_tile[local_k][local_x * OUTPUT_WIDTH + 1];

            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    size_t x = i * OUTPUT_WIDTH;
    size_t y = j * OUTPUT_WIDTH;

    if (x < third_dim && y < first_dim)
        result[y * third_dim + x] = c00;

    if (x + 1 < third_dim && y < first_dim)
        result[y * third_dim + x + 1] = c01;

    if (x < third_dim && y + 1 < first_dim)
        result[(y + 1) * third_dim + x] = c10;

    if (x + 1 < third_dim && y + 1 < first_dim)
        result[(y + 1) * third_dim + x + 1] = c11;
}