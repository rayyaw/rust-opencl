#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef RUST_AUTO_COMPILE
    // Retained for syntax highlighting
    #define BLOCK_WIDTH 16

    #define TILE_WIDTH 4
    #define OUTPUT_X 8
    #define OUTPUT_Y 8

    #define FLOAT_T half
    #define FLOAT_T2 half2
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
    size_t base_x = get_global_id(0) * OUTPUT_X;
    size_t base_y = get_global_id(1) * OUTPUT_Y;

    size_t base_tile_x = get_local_id(0) * OUTPUT_X;
    size_t base_tile_y = get_local_id(1) * OUTPUT_Y;

    local FLOAT_T first_tile[OUTPUT_Y * BLOCK_WIDTH][TILE_WIDTH * BLOCK_WIDTH];
    local FLOAT_T second_tile[TILE_WIDTH * BLOCK_WIDTH][OUTPUT_X * BLOCK_WIDTH];
    
    private FLOAT_T2 c[OUTPUT_Y][OUTPUT_X / 2];
    #pragma unroll
    for (size_t dy = 0; dy < OUTPUT_Y; dy++) {
        #pragma unroll
        for (size_t dx = 0; dx < OUTPUT_X / 2; dx++) {
            c[dy][dx] = 0;
        }
    }

    for (size_t k = 0; k < second_dim; k += BLOCK_WIDTH * TILE_WIDTH) {
        // First matrix: reversed loading
        #pragma unroll
        for (size_t dy = 0; dy < OUTPUT_Y; dy++) {
            #pragma unroll
            for (size_t dx = 0; dx < TILE_WIDTH; dx += 2) {
                size_t row = base_y + dy;
                size_t tile_col = (dx * BLOCK_WIDTH) + (get_local_id(0) * 2);
                size_t col = k + tile_col;

                FLOAT_T2 values = (FLOAT_T2)(0.0f);

                if (row < first_dim && col + 1 < second_dim) {
                    values = vload2(0, &first[row * second_dim + col]);
                } else if (row < first_dim && col < second_dim) {
                    values.s0 = first[row * second_dim + col];
                }

                vstore2(values, 0, &first_tile[base_tile_y + dy][tile_col]);
            }
        }

        // Second matrix: non-reversed loading
        #pragma unroll
        for (size_t dy = 0; dy < TILE_WIDTH; dy++) {
            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_X; dx += 2) {
                size_t tile_row = dy * BLOCK_WIDTH + get_local_id(1);
                size_t row = k + tile_row;
                size_t col = base_x + dx;

                FLOAT_T2 values = (FLOAT_T2)(0.0f);

                if (row < second_dim && col + 1 < third_dim) {
                    values = vload2(0, &second[row * third_dim + col]);
                } else if (row < second_dim && col < third_dim) {
                    values.s0 = second[row * third_dim + col];
                }

                vstore2(values, 0, &second_tile[tile_row][base_tile_x + dx]);
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        size_t remaining_dim = min((size_t)BLOCK_WIDTH * TILE_WIDTH, second_dim - k);

        #pragma unroll 4
        for (size_t local_k = 0; local_k < remaining_dim; local_k++) {
            private FLOAT_T a[OUTPUT_Y];
            private FLOAT_T2 b[OUTPUT_X / 2];

            #pragma unroll
            for (size_t dy = 0; dy < OUTPUT_Y; dy++) {
                a[dy] = first_tile[base_tile_y + dy][local_k];
            }

            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_X / 2; dx++) {
                b[dx] = vload2(0, &second_tile[local_k][base_tile_x + (dx * 2)]);
            }

            #pragma unroll
            for (size_t dy = 0; dy < OUTPUT_Y; dy++) {
                #pragma unroll
                for (size_t dx = 0; dx < OUTPUT_X / 2; dx++) {
                    c[dy][dx] += a[dy] * b[dx];
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (size_t dy = 0; dy < OUTPUT_Y; dy++) {
        #pragma unroll
        for (size_t dx = 0; dx < OUTPUT_X / 2; dx++) {
            size_t row = base_y + dy;
            size_t col = base_x + (dx * 2);
            if (col + 1 < third_dim && row < first_dim) {
                vstore2(c[dy][dx], 0, &result[row * third_dim + col]);
            }
            else if (col < third_dim && row < first_dim) {
                result[row * third_dim + col] = c[dy][dx].s0;
            }
        }
    }
}