- tag read/write buffer with only types that can cross the host/device boundary
- use miri to check for safety

## Kernel optimizations
- Implement contiguous memory accesses
- Implement register tiling
- Switch to dynamic grid/block/local memory sizes which are computed by the host to achieve optimal performance

## long term
- PyTorch compatibility?