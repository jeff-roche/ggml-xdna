use std::os::fd::{FromRawFd, OwnedFd, RawFd};

use crate::device::do_ioctl;
use crate::error::Result;
use crate::sys;

/// Returns the current `CLOCK_MONOTONIC` timestamp in nanoseconds.
pub fn monotonic_now_ns() -> i64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    ts.tv_sec * 1_000_000_000 + ts.tv_nsec
}

/// Safe wrapper over Linux DRM syncobj ioctls (`drm_syncobj`).
pub struct DrmSyncobj {
    drm_fd: RawFd,
    handle: u32,
}

impl DrmSyncobj {
    pub(crate) fn from_owned_handle(drm_fd: RawFd, handle: u32) -> Self {
        Self { drm_fd, handle }
    }

    /// Creates a new DRM syncobj on `drm_fd` (e.g., `/dev/accel/accel0` or `/dev/dri/renderD128`).
    pub fn create(drm_fd: RawFd, signaled: bool) -> Result<Self> {
        let mut req = sys::drm_syncobj_create {
            handle: 0,
            flags: if signaled {
                sys::DRM_SYNCOBJ_CREATE_SIGNALED
            } else {
                0
            },
        };
        do_ioctl(
            drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_CREATE,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_CREATE",
        )?;
        Ok(Self {
            drm_fd,
            handle: req.handle,
        })
    }

    /// Imports a syncobj FD or `sync_file` FD into a DRM syncobj handle on `drm_fd`.
    pub fn from_fd(drm_fd: RawFd, fd: RawFd, import_sync_file: bool) -> Result<Self> {
        if import_sync_file {
            // Importing a sync_file requires an existing syncobj handle as target.
            let obj = Self::create(drm_fd, false)?;
            obj.import_sync_file(fd)?;
            Ok(obj)
        } else {
            let mut req = sys::drm_syncobj_handle {
                handle: 0,
                flags: 0,
                fd,
                pad: 0,
                point: 0,
            };
            do_ioctl(
                drm_fd,
                sys::DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE,
                &mut req,
                "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE",
            )?;
            Ok(Self {
                drm_fd,
                handle: req.handle,
            })
        }
    }

    pub fn handle(&self) -> u32 {
        self.handle
    }

    /// Imports a Linux `sync_file` FD into this existing syncobj.
    pub fn import_sync_file(&self, sync_file_fd: RawFd) -> Result<()> {
        let mut req = sys::drm_syncobj_handle {
            handle: self.handle,
            flags: sys::DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE,
            fd: sync_file_fd,
            pad: 0,
            point: 0,
        };
        do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE(SYNC_FILE)",
        )
    }

    /// Exports this syncobj as either a shareable syncobj FD (`export_sync_file = false`)
    /// or a Linux `sync_file` FD (`export_sync_file = true`).
    pub fn export_fd(&self, export_sync_file: bool) -> Result<OwnedFd> {
        let mut req = sys::drm_syncobj_handle {
            handle: self.handle,
            flags: if export_sync_file {
                sys::DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE
            } else {
                0
            },
            fd: -1,
            pad: 0,
            point: 0,
        };
        do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD",
        )?;
        Ok(unsafe { OwnedFd::from_raw_fd(req.fd) })
    }

    /// Signals this binary syncobj from userspace.
    pub fn signal(&self) -> Result<()> {
        let handles = [self.handle];
        let mut req = sys::drm_syncobj_array {
            handles: handles.as_ptr() as u64,
            count_handles: 1,
            pad: 0,
        };
        do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_SIGNAL,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_SIGNAL",
        )
    }

    /// Resets this binary syncobj to unsignaled state.
    pub fn reset(&self) -> Result<()> {
        let handles = [self.handle];
        let mut req = sys::drm_syncobj_array {
            handles: handles.as_ptr() as u64,
            count_handles: 1,
            pad: 0,
        };
        do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_RESET,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_RESET",
        )
    }

    /// Waits for this binary syncobj to signal with a relative timeout in nanoseconds.
    pub fn wait(&self, timeout_rel_ns: i64) -> Result<()> {
        let handles = [self.handle];
        let abs_timeout = monotonic_now_ns().saturating_add(timeout_rel_ns);
        let mut req = sys::drm_syncobj_wait {
            handles: handles.as_ptr() as u64,
            timeout_nsec: abs_timeout,
            count_handles: 1,
            flags: sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL
                | sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
            first_signaled: 0,
            pad: 0,
            deadline_nsec: 0,
        };
        do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_WAIT,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_WAIT",
        )
    }

    /// Signals a timeline point on this syncobj.
    pub fn timeline_signal(&self, point: u64) -> Result<()> {
        let handles = [self.handle];
        let points = [point];
        let mut req = sys::drm_syncobj_timeline_array {
            handles: handles.as_ptr() as u64,
            points: points.as_ptr() as u64,
            count_handles: 1,
            flags: 0,
        };
        do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL",
        )
    }

    /// Waits for a timeline point on this syncobj with a relative timeout in nanoseconds.
    pub fn timeline_wait(&self, point: u64, timeout_rel_ns: i64) -> Result<()> {
        let handles = [self.handle];
        let points = [point];
        let abs_timeout = monotonic_now_ns().saturating_add(timeout_rel_ns);
        let mut req = sys::drm_syncobj_timeline_wait {
            handles: handles.as_ptr() as u64,
            points: points.as_ptr() as u64,
            timeout_nsec: abs_timeout,
            count_handles: 1,
            flags: sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL
                | sys::DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
            first_signaled: 0,
            pad: 0,
            deadline_nsec: 0,
        };
        do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT",
        )
    }
}

impl Drop for DrmSyncobj {
    fn drop(&mut self) {
        let mut req = sys::drm_syncobj_destroy {
            handle: self.handle,
            pad: 0,
        };
        let _ = do_ioctl(
            self.drm_fd,
            sys::DRM_IOCTL_SYNCOBJ_DESTROY,
            &mut req,
            "DRM_IOCTL_SYNCOBJ_DESTROY",
        );
    }
}
