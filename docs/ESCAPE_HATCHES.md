# List of escape hatches needed

The Rust OpenCL bindings have some gaps, causing escape hatches to be added into the code.

## 1. No async support for memory writes

To support functions that write to memory asynchronously and not block on memory allocation, the binding requires you to implement the following, and build a wrapper around memory allocation.

```
extern "C" fn event_callback(
    event: cl_event,
    execution_status: cl_int,
    user_data: *mut c_void,
) { ... }

async fn wait_for_event_async_internal(event: cl_event) -> Result<(), cl_int> {
    // see async_base.rs
}
```