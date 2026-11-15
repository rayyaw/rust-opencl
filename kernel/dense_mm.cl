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

    private FLOAT_T cell_results[OUTPUT_WIDTH][OUTPUT_WIDTH];

    // TODO: test manual loop unrolling
    for (size_t output_i = 0; output_i < OUTPUT_WIDTH; output_i++) {
        for (size_t output_j = 0; output_j < OUTPUT_WIDTH; output_j++) {
            cell_results[output_i][output_j] = 0;
        }
    }

    for (size_t k = 0; k < second_dim; k += BLOCK_WIDTH * OUTPUT_WIDTH) {
        for (size_t output_i = 0; output_i < OUTPUT_WIDTH; output_i++) {
            for (size_t output_j = 0; output_j < OUTPUT_WIDTH; output_j++) {
                size_t effective_x = i * OUTPUT_WIDTH + output_i;
                size_t effective_y = j * OUTPUT_WIDTH + output_j;

                size_t tile_y = local_y * OUTPUT_WIDTH + output_j;
                size_t tile_x = local_x * OUTPUT_WIDTH + output_i;
                // First matrix: reversed loading
                if (effective_y < first_dim && k + tile_x < second_dim) {
                    first_tile[tile_y][tile_x] =
                        first[effective_y * second_dim + k + tile_x];
                } else {
                    first_tile[tile_y][tile_x] = 0;
                }

                // Second matrix: non-reversed loading
                if (effective_x < third_dim && k + tile_y < second_dim) {
                    second_tile[tile_y][tile_x] =
                        second[(k + tile_y) * third_dim + effective_x];
                } else {
                    second_tile[tile_y][tile_x] = 0;
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        size_t remaining_dim =
            min((size_t)BLOCK_WIDTH * OUTPUT_WIDTH, second_dim - k);

        for (size_t local_k = 0; local_k < remaining_dim; local_k++) {
            for (size_t output_i = 0; output_i < OUTPUT_WIDTH; output_i++) {
                for (size_t output_j = 0; output_j < OUTPUT_WIDTH; output_j++) {
                    cell_results[output_i][output_j] +=
                        first_tile[local_y * OUTPUT_WIDTH + output_j][local_k] *
                        second_tile[local_k][local_x * OUTPUT_WIDTH + output_i];
                }
            }
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }
    
    for (size_t output_i = 0; output_i < OUTPUT_WIDTH; output_i++) {
        for (size_t output_j = 0; output_j < OUTPUT_WIDTH; output_j++) {
            size_t effective_x = i * OUTPUT_WIDTH + output_i;
            size_t effective_y = j * OUTPUT_WIDTH + output_j;

            if (effective_x < third_dim && effective_y < first_dim) {
                result[effective_y * third_dim + effective_x] = cell_results[output_i][output_j];
            }
        }
    }
}