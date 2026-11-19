#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef RUST_AUTO_COMPILE
    // Retained for syntax highlighting
    #define BLOCK_WIDTH 16
    #define OUTPUT_WIDTH 8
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
    size_t base_x = get_global_id(0) * OUTPUT_WIDTH;
    size_t base_y = get_global_id(1) * OUTPUT_WIDTH;

    size_t base_tile_x = get_local_id(0) * OUTPUT_WIDTH;
    size_t base_tile_y = get_local_id(1) * OUTPUT_WIDTH;

    // fixme: increase num elts along the m/n dimension to increase reuse
    // look into 1 element per k dimension and N per m/n
    local FLOAT_T first_tile[OUTPUT_WIDTH * BLOCK_WIDTH][OUTPUT_WIDTH * BLOCK_WIDTH];
    local FLOAT_T second_tile[OUTPUT_WIDTH * BLOCK_WIDTH][OUTPUT_WIDTH * BLOCK_WIDTH];
    
    private FLOAT_T c[OUTPUT_WIDTH][OUTPUT_WIDTH];
    #pragma unroll
    for (size_t dx = 0; dx < OUTPUT_WIDTH; dx++) {
        #pragma unroll
        for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
            c[dx][dy] = 0;
        }
    }

    for (size_t k = 0; k < second_dim; k += BLOCK_WIDTH * OUTPUT_WIDTH) {
        // First matrix: reversed loading
        #pragma unroll
        for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_WIDTH; dx += 2) {
                size_t row = base_y + dy;
                size_t col = k + base_tile_x + dx;

                FLOAT_T2 values = (FLOAT_T2)(0.0f);

                if (row < first_dim && col + 1 < second_dim) {
                    values = vload2(0, &first[row * second_dim + col]);
                } else if (row < first_dim && col < second_dim) {
                    values.s0 = first[row * second_dim + col];
                }

                vstore2(values, 0, &first_tile[base_tile_y + dy][base_tile_x + dx]);
            }
        }

        // Second matrix: non-reversed loading
        #pragma unroll
        for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_WIDTH; dx += 2) {
                size_t row = k + base_tile_y + dy;
                size_t col = base_x + dx;

                FLOAT_T2 values = (FLOAT_T2)(0.0f);

                if (row < second_dim && col + 1 < third_dim) {
                    values = vload2(0, &second[row * third_dim + col]);
                } else if (row < second_dim && col < third_dim) {
                    values.s0 = second[row * third_dim + col];
                }

                vstore2(values, 0, &second_tile[base_tile_y + dy][base_tile_x + dx]);
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        size_t remaining_dim = min((size_t)BLOCK_WIDTH * OUTPUT_WIDTH, second_dim - k);

        #pragma unroll 4
        for (size_t local_k = 0; local_k < remaining_dim; local_k++) {
            private FLOAT_T a[OUTPUT_WIDTH];
            private FLOAT_T b[OUTPUT_WIDTH];

            #pragma unroll
            for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
                a[dy] = first_tile[base_tile_y + dy][local_k];
            }

            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_WIDTH; dx ++) {
                b[dx] = second_tile[local_k][base_tile_x + dx];
            }

            #pragma unroll
            for (size_t dx = 0; dx < OUTPUT_WIDTH; dx++) {
                #pragma unroll
                for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
                    c[dy][dx] += a[dy] * b[dx];
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    #pragma unroll
    for (size_t dx = 0; dx < OUTPUT_WIDTH; dx++) {
        #pragma unroll
        for (size_t dy = 0; dy < OUTPUT_WIDTH; dy++) {
            if (base_x + dx < third_dim && base_y + dy < first_dim) {
                result[(base_y + dy) * third_dim + (base_x + dx)] = c[dy][dx];
            }
        }
    }
}