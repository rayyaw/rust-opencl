kernel void basic(
    global ulong *result,
    const ulong vector_length
) {
    const size_t i = get_global_id(0);
    if (i >= vector_length) return;

    result[i] = 1;
}
