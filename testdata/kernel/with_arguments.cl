#ifndef RUST_AUTO_COMPILE
    #define RESULT_VALUE 8
#endif

kernel void with_arguments(
    global ulong *result,
    const ulong vector_length
) {
    const size_t i = get_global_id(0);
    if (i >= vector_length) return;

    result[i] = RESULT_VALUE;
}
