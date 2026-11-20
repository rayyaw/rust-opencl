# Matrix multiplication optimization

All tests below were run on AMD Radeon RX 6850M XT.

## Compiler options tried and discarded

The following compiler options were tried, but did not provide a boost in overall performance:

- -O3: Enables aggressive compiler optimizations, including loop optimization, instruction scheduling, and inlining.
- -cl-std=CL1.2: Explicitly selects OpenCL C 1.2.
- -cl-no-signed-zeros: Allows ignoring signed-zero distinctions.
- -cl-finite-math-only: Assumes no NaNs or infinities.
- -cl-mad-enable: Allows multiply-add contraction.

The following compiler options were tried, but provided a downgrade in performance:

- -cl-fast-relaxed-math: Relaxes floating-point accuracy constraints. (570 -> 430 GFLOP/s)
- -cl-unsafe-math-optimizations: Enables less conservative math transformations. (570 -> 420 GFLOP/s)

## Memory patterns
Tested the following access patterns:

1. Every combination of transposed and non-transposed accesses to both matrices
2. Every combination of transposed and non-transposed accesses to the shared memory tiles

Transposing the shared memory tile specifically caused performance to increase from 610 to 730 GFLOP/s.

## Register tiling

Tested 2x2, 4x4, and 8x8 tiling. 8x8 tiling offered the best performance but was shared memory limited.

As a result, I switched to rectangular tiles with 8x8 output and loading 4 matrix elements at once (which decreases shared memory usage without reducing reuse).

4x8 and 8x4 tiles were tested and offered lower performance.

## Loop unrolling

Unrolled all shared memory loads. Tested #pragma unroll on the actual multiplication loop, the best value found was 4