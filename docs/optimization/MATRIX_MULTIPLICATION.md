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