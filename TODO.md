- tag read/write buffer with only types that can cross the host/device boundary
- use miri to check for safety

## Kernel optimizations
- Switch to dynamic grid/block/local memory sizes which are computed by the host to achieve optimal performance
- Look into packed f16 operations / packed memory reads+writes
- investigate why 6x6 tiles are significantly less performant despite less register pressure

## long term
- PyTorch compatibility?