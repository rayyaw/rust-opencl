use std::os::raw::c_void;

use futures::channel::oneshot;
use opencl3::{
    error_codes::ClError,
    event::{CL_COMPLETE, Event, release_event, retain_event, set_event_callback},
    types::{cl_event, cl_int},
};

// Called by the OpenCL implementation when the event completes.
extern "C" fn event_callback(event: cl_event, execution_status: cl_int, user_data: *mut c_void) {
    let sender = unsafe {
        // Recover ownership of the sender.
        Box::from_raw(user_data as *mut oneshot::Sender<cl_int>)
    };

    // Notify the awaiting Rust Future.
    let _ = sender.send(execution_status);

    // Release the event reference retained during registration.
    unsafe {
        let _ = release_event(event);
    }
}

async fn wait_for_event_async_internal(event: cl_event) -> Result<(), cl_int> {
    unsafe {
        // Ensure we own an additional reference.
        retain_event(event)?;

        let (sender, receiver) = oneshot::channel::<cl_int>();

        let user_data = Box::into_raw(Box::new(sender)) as *mut c_void;

        // Register callback.
        let status = set_event_callback(event, CL_COMPLETE, event_callback, user_data);

        if let Err(err) = status {
            // Callback wasn't registered: reclaim our resources.
            drop(Box::from_raw(user_data as *mut oneshot::Sender<cl_int>));

            release_event(event)?;

            return Err(err);
        }

        // Wait asynchronously.
        let execution_status = receiver.await.map_err(|_| -1)?;

        if execution_status == CL_COMPLETE {
            Ok(())
        } else {
            Err(execution_status)
        }
    }
}

pub async fn wait_for_event_async(event: Event) -> Result<(), ClError> {
    let result = wait_for_event_async_internal(event.get()).await;

    return match result {
        Ok(_) => Ok(()),
        Err(cl_err) => Err(ClError(cl_err)),
    };
}
