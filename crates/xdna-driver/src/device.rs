use std::fs::{File, OpenOptions};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::ptr::NonNull;

use crate::error::{Result, XdnaError};
use crate::sys;

pub const DEFAULT_DEVICE_PATH: &str = "/dev/accel/accel0";

/// Wrapper over a Linux `/dev/accel/accel0` (`amdxdna`) file descriptor.
pub struct XdnaDevice {
    file: File,
}

/// Power modes exposed by the manual `DRM_IOCTL_AMDXDNA_SET_STATE` helper.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PowerMode {
    Default = 0,
    /// `POWER_MODE_HIGH` in the kernel UAPI.
    Performance = 3,
    Turbo = 4,
}

/// Information returned by `DRM_IOCTL_AMDXDNA_GET_BO_INFO`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoInfo {
    pub handle: u32,
    pub map_offset: u64,
    pub vaddr: u64,
    pub xdna_addr: u64,
}

/// AIE2P array topology queried via `DRM_AMDXDNA_QUERY_AIE_METADATA`.
#[derive(Clone, Copy, Debug, Default)]
pub struct AieMetadata {
    pub col_size: u32,
    pub cols: u16,
    pub rows: u16,
    pub version_major: u32,
    pub version_minor: u32,
    pub core_rows: u16,
    pub core_row_start: u16,
    pub mem_rows: u16,
    pub mem_row_start: u16,
    pub shim_rows: u16,
    pub shim_row_start: u16,
}

/// Firmware version queried via `DRM_AMDXDNA_QUERY_FIRMWARE_VERSION`.
#[derive(Clone, Copy, Debug, Default)]
pub struct FirmwareVersion {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub build: u32,
}

/// Resource info queried via `DRM_AMDXDNA_QUERY_RESOURCE_INFO`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ResourceInfo {
    pub npu_clk_max: u64,
    pub npu_tops_max: u64,
    pub npu_task_max: u64,
    pub npu_tops_curr: u64,
    pub npu_task_curr: u64,
}

/// RAII wrapper over a `libc::mmap` region.
pub struct MmapRegion {
    ptr: NonNull<u8>,
    len: usize,
}

// Safety: Mapped memory is valid across threads when synchronized by the caller.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.len);
        }
    }
}

pub(crate) fn do_ioctl<T>(
    fd: RawFd,
    request: libc::c_ulong,
    arg: &mut T,
    name: &'static str,
) -> Result<()> {
    let ret = unsafe { libc::ioctl(fd, request, arg as *mut T) };
    if ret < 0 {
        return Err(XdnaError::Ioctl {
            name,
            source: std::io::Error::last_os_error(),
        });
    }
    Ok(())
}

impl XdnaDevice {
    pub fn open_default() -> Result<Self> {
        Self::open(DEFAULT_DEVICE_PATH)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(p)
            .map_err(|source| XdnaError::Open {
                path: p.display().to_string(),
                source,
            })?;
        Ok(Self { file })
    }

    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).map_err(|source| XdnaError::Open {
            path: path.display().to_string(),
            source,
        })?;
        Ok(Self { file })
    }

    pub fn power_mode(&self) -> Result<u8> {
        let mode: sys::amdxdna_drm_get_power_mode =
            self.get_info_raw(sys::DRM_AMDXDNA_GET_POWER_MODE)?;
        Ok(mode.power_mode)
    }

    pub fn query_clocks(&self) -> Result<sys::amdxdna_drm_query_clock_metadata> {
        self.get_info_raw(sys::DRM_AMDXDNA_QUERY_CLOCK_METADATA)
    }

    pub fn as_raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    /// Changes the device-wide NPU power mode. The kernel requires root.
    pub fn set_power_mode(&self, mode: PowerMode) -> Result<()> {
        let mut power = sys::amdxdna_drm_set_power_mode {
            power_mode: mode as u8,
            pad: [0; 7],
        };
        let mut req = sys::amdxdna_drm_set_state {
            param: sys::DRM_AMDXDNA_SET_POWER_MODE,
            buffer_size: core::mem::size_of_val(&power) as u32,
            buffer: (&mut power as *mut sys::amdxdna_drm_set_power_mode) as u64,
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_SET_STATE,
            &mut req,
            "DRM_IOCTL_AMDXDNA_SET_STATE",
        )
    }

    /// Queries raw `AMDXDNA_GET_INFO` parameter into `out`.
    pub fn get_info_raw<T: Default>(&self, param: u32) -> Result<T> {
        let mut out = T::default();
        let mut req = sys::amdxdna_drm_get_info {
            param,
            buffer_size: core::mem::size_of::<T>() as u32,
            buffer: &mut out as *mut T as u64,
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_GET_INFO,
            &mut req,
            "DRM_IOCTL_AMDXDNA_GET_INFO",
        )?;
        Ok(out)
    }

    pub fn query_aie_metadata(&self) -> Result<AieMetadata> {
        let raw: sys::amdxdna_drm_query_aie_metadata =
            self.get_info_raw(sys::DRM_AMDXDNA_QUERY_AIE_METADATA)?;
        Ok(AieMetadata {
            col_size: raw.col_size,
            cols: raw.cols,
            rows: raw.rows,
            version_major: raw.version.major,
            version_minor: raw.version.minor,
            core_rows: raw.core.row_count,
            core_row_start: raw.core.row_start,
            mem_rows: raw.mem.row_count,
            mem_row_start: raw.mem.row_start,
            shim_rows: raw.shim.row_count,
            shim_row_start: raw.shim.row_start,
        })
    }

    pub fn query_aie_version(&self) -> Result<(u32, u32)> {
        let raw: sys::amdxdna_drm_query_aie_version =
            self.get_info_raw(sys::DRM_AMDXDNA_QUERY_AIE_VERSION)?;
        Ok((raw.major, raw.minor))
    }

    pub fn query_firmware_version(&self) -> Result<FirmwareVersion> {
        let raw: sys::amdxdna_drm_query_firmware_version =
            self.get_info_raw(sys::DRM_AMDXDNA_QUERY_FIRMWARE_VERSION)?;
        Ok(FirmwareVersion {
            major: raw.major,
            minor: raw.minor,
            patch: raw.patch,
            build: raw.build,
        })
    }

    pub fn query_resource_info(&self) -> Result<ResourceInfo> {
        let raw: sys::amdxdna_drm_get_resource_info =
            self.get_info_raw(sys::DRM_AMDXDNA_QUERY_RESOURCE_INFO)?;
        Ok(ResourceInfo {
            npu_clk_max: raw.npu_clk_max,
            npu_tops_max: raw.npu_tops_max,
            npu_task_max: raw.npu_task_max,
            npu_tops_curr: raw.npu_tops_curr,
            npu_task_curr: raw.npu_task_curr,
        })
    }

    /// Imports an external Linux `dma-buf` FD into `amdxdna` as a GEM BO handle.
    pub fn prime_fd_to_handle(&self, dmabuf_fd: RawFd) -> Result<u32> {
        let mut req = sys::drm_prime_handle {
            handle: 0,
            flags: 0,
            fd: dmabuf_fd,
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_PRIME_FD_TO_HANDLE,
            &mut req,
            "DRM_IOCTL_PRIME_FD_TO_HANDLE",
        )?;
        Ok(req.handle)
    }

    /// Exports a GEM BO handle as a Linux `dma-buf` FD.
    pub fn prime_handle_to_fd(&self, handle: u32, flags: u32) -> Result<OwnedFd> {
        let mut req = sys::drm_prime_handle {
            handle,
            flags,
            fd: -1,
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_PRIME_HANDLE_TO_FD,
            &mut req,
            "DRM_IOCTL_PRIME_HANDLE_TO_FD",
        )?;
        Ok(unsafe { OwnedFd::from_raw_fd(req.fd) })
    }

    /// Closes a GEM BO handle via `DRM_IOCTL_GEM_CLOSE`.
    pub fn gem_close(&self, handle: u32) -> Result<()> {
        let mut req = sys::drm_gem_close { handle, pad: 0 };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_GEM_CLOSE,
            &mut req,
            "DRM_IOCTL_GEM_CLOSE",
        )
    }

    /// Allocates an `amdxdna` BO (e.g. `AMDXDNA_BO_SHMEM` or `AMDXDNA_BO_CMD`).
    pub fn create_bo(&self, size: u64, bo_type: u32) -> Result<u32> {
        let mut req = sys::amdxdna_drm_create_bo {
            flags: 0,
            vaddr: 0,
            size,
            type_: bo_type,
            handle: 0,
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_CREATE_BO,
            &mut req,
            "DRM_IOCTL_AMDXDNA_CREATE_BO",
        )?;
        Ok(req.handle)
    }

    /// Queries BO mmap offset and XDNA device virtual address.
    pub fn get_bo_info(&self, handle: u32) -> Result<BoInfo> {
        let mut req = sys::amdxdna_drm_get_bo_info {
            handle,
            ..Default::default()
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_GET_BO_INFO,
            &mut req,
            "DRM_IOCTL_AMDXDNA_GET_BO_INFO",
        )?;
        Ok(BoInfo {
            handle: req.handle,
            map_offset: req.map_offset,
            vaddr: req.vaddr,
            xdna_addr: req.xdna_addr,
        })
    }

    /// Syncs BO cache coherence (`SYNC_DIRECT_TO_DEVICE` or `SYNC_DIRECT_FROM_DEVICE`).
    pub fn sync_bo(&self, handle: u32, direction: u32, offset: u64, size: u64) -> Result<()> {
        let mut req = sys::amdxdna_drm_sync_bo {
            handle,
            direction,
            offset,
            size,
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_SYNC_BO,
            &mut req,
            "DRM_IOCTL_AMDXDNA_SYNC_BO",
        )
    }

    /// Maps an `amdxdna` BO using `map_offset` returned by `get_bo_info`.
    pub fn mmap_bo(&self, map_offset: u64, size: usize) -> Result<MmapRegion> {
        mmap_fd(self.as_raw_fd(), map_offset, size)
    }

    /// Some NPU apertures require the host mapping to have the same alignment
    /// as the device aperture. Only replace an address range reserved here.
    pub(crate) fn mmap_heap(&self, map_offset: u64, size: usize) -> Result<MmapRegion> {
        debug_assert!(size.is_power_of_two());
        let reservation = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size * 2,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if reservation == libc::MAP_FAILED {
            return Err(XdnaError::Mmap {
                size,
                offset: map_offset,
                source: std::io::Error::last_os_error(),
            });
        }
        let start = reservation as usize;
        let aligned = start.next_multiple_of(size);
        let mapped = unsafe {
            libc::mmap(
                aligned as *mut libc::c_void,
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                self.as_raw_fd(),
                map_offset as libc::off_t,
            )
        };
        if mapped == libc::MAP_FAILED {
            let source = std::io::Error::last_os_error();
            unsafe { libc::munmap(reservation, size * 2) };
            return Err(XdnaError::Mmap {
                size,
                offset: map_offset,
                source,
            });
        }
        unsafe {
            if aligned > start {
                libc::munmap(reservation, aligned - start);
            }
            libc::munmap(
                (aligned + size) as *mut libc::c_void,
                start + size - aligned,
            );
        }
        Ok(MmapRegion {
            ptr: NonNull::new(mapped.cast()).unwrap(),
            len: size,
        })
    }

    /// Creates a hardware context on the NPU.
    pub fn create_hwctx(&self, req: &mut sys::amdxdna_drm_create_hwctx) -> Result<()> {
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_CREATE_HWCTX,
            req,
            "DRM_IOCTL_AMDXDNA_CREATE_HWCTX",
        )
    }

    /// Destroys a hardware context.
    pub fn destroy_hwctx(&self, handle: u32) -> Result<()> {
        let mut req = sys::amdxdna_drm_destroy_hwctx { handle, pad: 0 };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_DESTROY_HWCTX,
            &mut req,
            "DRM_IOCTL_AMDXDNA_DESTROY_HWCTX",
        )
    }

    /// Configures a hardware context (e.g., `DRM_AMDXDNA_HWCTX_CONFIG_CU`).
    pub fn config_hwctx(&self, req: &mut sys::amdxdna_drm_config_hwctx) -> Result<()> {
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_CONFIG_HWCTX,
            req,
            "DRM_IOCTL_AMDXDNA_CONFIG_HWCTX",
        )
    }

    /// Submits a command buffer to a hardware context.
    pub fn exec_cmd(&self, req: &mut sys::amdxdna_drm_exec_cmd) -> Result<u64> {
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_EXEC_CMD,
            req,
            "DRM_IOCTL_AMDXDNA_EXEC_CMD",
        )?;
        Ok(req.seq)
    }

    /// Waits for a submitted command sequence number to finish.
    pub fn wait_cmd(&self, hwctx: u32, seq: u64, timeout_ms: u32) -> Result<()> {
        let mut req = sys::amdxdna_drm_wait_cmd {
            hwctx,
            timeout: timeout_ms,
            seq,
        };
        do_ioctl(
            self.as_raw_fd(),
            sys::DRM_IOCTL_AMDXDNA_WAIT_CMD,
            &mut req,
            "DRM_IOCTL_AMDXDNA_WAIT_CMD",
        )
    }
}

/// Maps any file descriptor (such as a `dma-buf` fd or DRM device fd) read-write.
pub fn mmap_fd(fd: RawFd, offset: u64, size: usize) -> Result<MmapRegion> {
    let ptr = unsafe {
        libc::mmap(
            core::ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_SHARED,
            fd,
            offset as libc::off_t,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(XdnaError::Mmap {
            size,
            offset,
            source: std::io::Error::last_os_error(),
        });
    }
    Ok(MmapRegion {
        ptr: NonNull::new(ptr as *mut u8).expect("mmap returned null without MAP_FAILED"),
        len: size,
    })
}

/// Calls `DMA_BUF_IOCTL_SYNC` on a `dma-buf` file descriptor.
pub fn dmabuf_sync(dmabuf_fd: RawFd, flags: u64) -> Result<()> {
    let mut arg = sys::dma_buf_sync { flags };
    do_ioctl(
        dmabuf_fd,
        sys::DMA_BUF_IOCTL_SYNC,
        &mut arg,
        "DMA_BUF_IOCTL_SYNC",
    )
}
