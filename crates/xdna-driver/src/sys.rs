//! Raw Linux DRM and `amdxdna` kernel UAPI definitions.
//! Matches `/usr/include/drm/drm.h` and `/usr/include/drm/amdxdna_accel.h`.

#![allow(non_camel_case_types, dead_code)]

use core::mem::size_of;

// Linux x86_64 ioctl encoding constants.
const IOC_NRBITS: u32 = 8;
const IOC_TYPEBITS: u32 = 8;
const IOC_SIZEBITS: u32 = 14;

const IOC_NRSHIFT: u32 = 0;
const IOC_TYPESHIFT: u32 = IOC_NRSHIFT + IOC_NRBITS;
const IOC_SIZESHIFT: u32 = IOC_TYPESHIFT + IOC_TYPEBITS;
const IOC_DIRSHIFT: u32 = IOC_SIZESHIFT + IOC_SIZEBITS;

const IOC_NONE: u32 = 0;
const IOC_WRITE: u32 = 1;
const IOC_READ: u32 = 2;

pub const fn ioc(dir: u32, ty: u8, nr: u8, size: usize) -> libc::c_ulong {
    (((dir) << IOC_DIRSHIFT)
        | ((ty as u32) << IOC_TYPESHIFT)
        | ((nr as u32) << IOC_NRSHIFT)
        | ((size as u32) << IOC_SIZESHIFT)) as libc::c_ulong
}

pub const fn drm_iow<T>(nr: u8) -> libc::c_ulong {
    ioc(IOC_WRITE, b'd', nr, size_of::<T>())
}

pub const fn drm_iowr<T>(nr: u8) -> libc::c_ulong {
    ioc(IOC_READ | IOC_WRITE, b'd', nr, size_of::<T>())
}

pub const DRM_COMMAND_BASE: u8 = 0x40;

// ---------------------------------------------------------------------------
// Core DRM structs & ioctls
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_gem_close {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_prime_handle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
}

pub const DRM_CLOEXEC: u32 = libc::O_CLOEXEC as u32;
pub const DRM_RDWR: u32 = libc::O_RDWR as u32;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_syncobj_create {
    pub handle: u32,
    pub flags: u32,
}
pub const DRM_SYNCOBJ_CREATE_SIGNALED: u32 = 1 << 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_syncobj_destroy {
    pub handle: u32,
    pub pad: u32,
}

pub const DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE: u32 = 1 << 0;
pub const DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_TIMELINE: u32 = 1 << 1;
pub const DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE: u32 = 1 << 0;
pub const DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_TIMELINE: u32 = 1 << 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_syncobj_handle {
    pub handle: u32,
    pub flags: u32,
    pub fd: i32,
    pub pad: u32,
    pub point: u64,
}

pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL: u32 = 1 << 0;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT: u32 = 1 << 1;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_AVAILABLE: u32 = 1 << 2;
pub const DRM_SYNCOBJ_WAIT_FLAGS_WAIT_DEADLINE: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_syncobj_wait {
    pub handles: u64,
    pub timeout_nsec: i64,
    pub count_handles: u32,
    pub flags: u32,
    pub first_signaled: u32,
    pub pad: u32,
    pub deadline_nsec: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_syncobj_timeline_wait {
    pub handles: u64,
    pub points: u64,
    pub timeout_nsec: i64,
    pub count_handles: u32,
    pub flags: u32,
    pub first_signaled: u32,
    pub pad: u32,
    pub deadline_nsec: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_syncobj_array {
    pub handles: u64,
    pub count_handles: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct drm_syncobj_timeline_array {
    pub handles: u64,
    pub points: u64,
    pub count_handles: u32,
    pub flags: u32,
}

pub const DRM_IOCTL_GEM_CLOSE: libc::c_ulong = drm_iow::<drm_gem_close>(0x09);
pub const DRM_IOCTL_PRIME_HANDLE_TO_FD: libc::c_ulong = drm_iowr::<drm_prime_handle>(0x2d);
pub const DRM_IOCTL_PRIME_FD_TO_HANDLE: libc::c_ulong = drm_iowr::<drm_prime_handle>(0x2e);

pub const DRM_IOCTL_SYNCOBJ_CREATE: libc::c_ulong = drm_iowr::<drm_syncobj_create>(0xBF);
pub const DRM_IOCTL_SYNCOBJ_DESTROY: libc::c_ulong = drm_iowr::<drm_syncobj_destroy>(0xC0);
pub const DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD: libc::c_ulong = drm_iowr::<drm_syncobj_handle>(0xC1);
pub const DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE: libc::c_ulong = drm_iowr::<drm_syncobj_handle>(0xC2);
pub const DRM_IOCTL_SYNCOBJ_WAIT: libc::c_ulong = drm_iowr::<drm_syncobj_wait>(0xC3);
pub const DRM_IOCTL_SYNCOBJ_RESET: libc::c_ulong = drm_iowr::<drm_syncobj_array>(0xC4);
pub const DRM_IOCTL_SYNCOBJ_SIGNAL: libc::c_ulong = drm_iowr::<drm_syncobj_array>(0xC5);
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT: libc::c_ulong =
    drm_iowr::<drm_syncobj_timeline_wait>(0xCA);
pub const DRM_IOCTL_SYNCOBJ_QUERY: libc::c_ulong = drm_iowr::<drm_syncobj_timeline_array>(0xCB);
pub const DRM_IOCTL_SYNCOBJ_TIMELINE_SIGNAL: libc::c_ulong =
    drm_iowr::<drm_syncobj_timeline_array>(0xCD);

// dma-buf sync ioctl (<linux/dma-buf.h>)
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct dma_buf_sync {
    pub flags: u64,
}
pub const DMA_BUF_SYNC_READ: u64 = 1 << 0;
pub const DMA_BUF_SYNC_WRITE: u64 = 2;
pub const DMA_BUF_SYNC_RW: u64 = DMA_BUF_SYNC_READ | DMA_BUF_SYNC_WRITE;
pub const DMA_BUF_SYNC_START: u64 = 0 << 2;
pub const DMA_BUF_SYNC_END: u64 = 1 << 2;
pub const DMA_BUF_IOCTL_SYNC: libc::c_ulong = ioc(IOC_WRITE, b'b', 0, size_of::<dma_buf_sync>());

// ---------------------------------------------------------------------------
// amdxdna UAPI structs & ioctls (<drm/amdxdna_accel.h>)
// ---------------------------------------------------------------------------

pub const DRM_AMDXDNA_CREATE_HWCTX: u8 = 0;
pub const DRM_AMDXDNA_DESTROY_HWCTX: u8 = 1;
pub const DRM_AMDXDNA_CONFIG_HWCTX: u8 = 2;
pub const DRM_AMDXDNA_CREATE_BO: u8 = 3;
pub const DRM_AMDXDNA_GET_BO_INFO: u8 = 4;
pub const DRM_AMDXDNA_SYNC_BO: u8 = 5;
pub const DRM_AMDXDNA_EXEC_CMD: u8 = 6;
pub const DRM_AMDXDNA_GET_INFO: u8 = 7;
pub const DRM_AMDXDNA_SET_STATE: u8 = 8;
pub const DRM_AMDXDNA_WAIT_CMD: u8 = 9;
pub const DRM_AMDXDNA_GET_ARRAY: u8 = 10;

pub const AMDXDNA_BO_INVALID: u32 = 0;
pub const AMDXDNA_BO_SHMEM: u32 = 1;
pub const AMDXDNA_BO_SHARE: u32 = 1;
pub const AMDXDNA_BO_DEV_HEAP: u32 = 2;
pub const AMDXDNA_BO_DEV: u32 = 3;
pub const AMDXDNA_BO_CMD: u32 = 4;

pub const SYNC_DIRECT_TO_DEVICE: u32 = 0;
pub const SYNC_DIRECT_FROM_DEVICE: u32 = 1;

pub const AMDXDNA_CMD_SUBMIT_EXEC_BUF: u32 = 0;
pub const AMDXDNA_CMD_SUBMIT_DEPENDENCY: u32 = 1;
pub const AMDXDNA_CMD_SUBMIT_SIGNAL: u32 = 2;

pub const DRM_AMDXDNA_QUERY_AIE_STATUS: u32 = 0;
pub const DRM_AMDXDNA_QUERY_AIE_METADATA: u32 = 1;
pub const DRM_AMDXDNA_QUERY_AIE_VERSION: u32 = 2;
pub const DRM_AMDXDNA_QUERY_CLOCK_METADATA: u32 = 3;
pub const DRM_AMDXDNA_QUERY_SENSORS: u32 = 4;
pub const DRM_AMDXDNA_QUERY_HW_CONTEXTS: u32 = 5;
pub const DRM_AMDXDNA_QUERY_FIRMWARE_VERSION: u32 = 8;
pub const DRM_AMDXDNA_GET_POWER_MODE: u32 = 9;
pub const DRM_AMDXDNA_QUERY_TELEMETRY: u32 = 10;
pub const DRM_AMDXDNA_GET_FORCE_PREEMPT_STATE: u32 = 11;
pub const DRM_AMDXDNA_QUERY_RESOURCE_INFO: u32 = 12;
pub const DRM_AMDXDNA_SET_POWER_MODE: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_qos_info {
    pub gops: u32,
    pub fps: u32,
    pub dma_bandwidth: u32,
    pub latency: u32,
    pub frame_exec_time: u32,
    pub priority: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_create_hwctx {
    pub ext: u64,
    pub ext_flags: u64,
    pub qos_p: u64,
    pub umq_bo: u32,
    pub log_buf_bo: u32,
    pub max_opc: u32,
    pub num_tiles: u32,
    pub mem_size: u32,
    pub umq_doorbell: u32,
    pub handle: u32,
    pub syncobj_handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_destroy_hwctx {
    pub handle: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_config_hwctx {
    pub handle: u32,
    pub param_type: u32,
    pub param_val: u64,
    pub param_val_size: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_create_bo {
    pub flags: u64,
    pub vaddr: u64,
    pub size: u64,
    pub type_: u32,
    pub handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_get_bo_info {
    pub ext: u64,
    pub ext_flags: u64,
    pub handle: u32,
    pub pad: u32,
    pub map_offset: u64,
    pub vaddr: u64,
    pub xdna_addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_sync_bo {
    pub handle: u32,
    pub direction: u32,
    pub offset: u64,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_exec_cmd {
    pub ext: u64,
    pub ext_flags: u64,
    pub hwctx: u32,
    pub type_: u32,
    pub cmd_handles: u64,
    pub args: u64,
    pub cmd_count: u32,
    pub arg_count: u32,
    pub seq: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_wait_cmd {
    pub hwctx: u32,
    pub timeout: u32,
    pub seq: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_query_aie_version {
    pub major: u32,
    pub minor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_query_aie_tile_metadata {
    pub row_count: u16,
    pub row_start: u16,
    pub dma_channel_count: u16,
    pub lock_count: u16,
    pub event_reg_count: u16,
    pub pad: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_query_aie_metadata {
    pub col_size: u32,
    pub cols: u16,
    pub rows: u16,
    pub version: amdxdna_drm_query_aie_version,
    pub core: amdxdna_drm_query_aie_tile_metadata,
    pub mem: amdxdna_drm_query_aie_tile_metadata,
    pub shim: amdxdna_drm_query_aie_tile_metadata,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_query_clock {
    pub name: [u8; 16],
    pub freq_mhz: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_query_clock_metadata {
    pub mp_npu_clock: amdxdna_drm_query_clock,
    pub h_clock: amdxdna_drm_query_clock,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_query_firmware_version {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
    pub build: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_get_resource_info {
    pub npu_clk_max: u64,
    pub npu_tops_max: u64,
    pub npu_task_max: u64,
    pub npu_tops_curr: u64,
    pub npu_task_curr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_get_info {
    pub param: u32,
    pub buffer_size: u32,
    pub buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_set_state {
    pub param: u32,
    pub buffer_size: u32,
    pub buffer: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_set_power_mode {
    pub power_mode: u8,
    pub pad: [u8; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct amdxdna_drm_get_power_mode {
    pub power_mode: u8,
    pub pad: [u8; 7],
}

pub const DRM_IOCTL_AMDXDNA_CREATE_HWCTX: libc::c_ulong =
    drm_iowr::<amdxdna_drm_create_hwctx>(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_HWCTX);
pub const DRM_IOCTL_AMDXDNA_DESTROY_HWCTX: libc::c_ulong =
    drm_iowr::<amdxdna_drm_destroy_hwctx>(DRM_COMMAND_BASE + DRM_AMDXDNA_DESTROY_HWCTX);
pub const DRM_IOCTL_AMDXDNA_CONFIG_HWCTX: libc::c_ulong =
    drm_iowr::<amdxdna_drm_config_hwctx>(DRM_COMMAND_BASE + DRM_AMDXDNA_CONFIG_HWCTX);
pub const DRM_IOCTL_AMDXDNA_CREATE_BO: libc::c_ulong =
    drm_iowr::<amdxdna_drm_create_bo>(DRM_COMMAND_BASE + DRM_AMDXDNA_CREATE_BO);
pub const DRM_IOCTL_AMDXDNA_GET_BO_INFO: libc::c_ulong =
    drm_iowr::<amdxdna_drm_get_bo_info>(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_BO_INFO);
pub const DRM_IOCTL_AMDXDNA_SYNC_BO: libc::c_ulong =
    drm_iowr::<amdxdna_drm_sync_bo>(DRM_COMMAND_BASE + DRM_AMDXDNA_SYNC_BO);
pub const DRM_IOCTL_AMDXDNA_EXEC_CMD: libc::c_ulong =
    drm_iowr::<amdxdna_drm_exec_cmd>(DRM_COMMAND_BASE + DRM_AMDXDNA_EXEC_CMD);
pub const DRM_IOCTL_AMDXDNA_GET_INFO: libc::c_ulong =
    drm_iowr::<amdxdna_drm_get_info>(DRM_COMMAND_BASE + DRM_AMDXDNA_GET_INFO);
pub const DRM_IOCTL_AMDXDNA_SET_STATE: libc::c_ulong =
    drm_iowr::<amdxdna_drm_set_state>(DRM_COMMAND_BASE + DRM_AMDXDNA_SET_STATE);
pub const DRM_IOCTL_AMDXDNA_WAIT_CMD: libc::c_ulong =
    drm_iow::<amdxdna_drm_wait_cmd>(DRM_COMMAND_BASE + DRM_AMDXDNA_WAIT_CMD);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_uapi_struct_sizes() {
        assert_eq!(size_of::<drm_gem_close>(), 8);
        assert_eq!(size_of::<drm_prime_handle>(), 12);
        assert_eq!(size_of::<drm_syncobj_create>(), 8);
        assert_eq!(size_of::<drm_syncobj_destroy>(), 8);
        assert_eq!(size_of::<drm_syncobj_handle>(), 24);
        assert_eq!(size_of::<drm_syncobj_wait>(), 40);
        assert_eq!(size_of::<drm_syncobj_timeline_wait>(), 48);
        assert_eq!(size_of::<drm_syncobj_array>(), 16);
        assert_eq!(size_of::<drm_syncobj_timeline_array>(), 24);

        assert_eq!(size_of::<amdxdna_drm_create_hwctx>(), 56);
        assert_eq!(size_of::<amdxdna_drm_create_bo>(), 32);
        assert_eq!(size_of::<amdxdna_drm_get_bo_info>(), 48);
        assert_eq!(size_of::<amdxdna_drm_sync_bo>(), 24);
        assert_eq!(size_of::<amdxdna_drm_exec_cmd>(), 56);
        assert_eq!(size_of::<amdxdna_drm_wait_cmd>(), 16);
        assert_eq!(size_of::<amdxdna_drm_get_info>(), 16);
        assert_eq!(size_of::<amdxdna_drm_query_aie_metadata>(), 64);
    }

    #[test]
    fn test_set_power_mode_uapi() {
        use core::mem::{align_of, offset_of};

        // Values checked against <drm/amdxdna_accel.h>.
        assert_eq!(size_of::<amdxdna_drm_set_state>(), 16);
        assert_eq!(align_of::<amdxdna_drm_set_state>(), 8);
        assert_eq!(offset_of!(amdxdna_drm_set_state, param), 0);
        assert_eq!(offset_of!(amdxdna_drm_set_state, buffer_size), 4);
        assert_eq!(offset_of!(amdxdna_drm_set_state, buffer), 8);
        assert_eq!(size_of::<amdxdna_drm_set_power_mode>(), 8);
        assert_eq!(align_of::<amdxdna_drm_set_power_mode>(), 1);
        assert_eq!(offset_of!(amdxdna_drm_set_power_mode, power_mode), 0);
        assert_eq!(offset_of!(amdxdna_drm_set_power_mode, pad), 1);
        assert_eq!(DRM_AMDXDNA_SET_POWER_MODE, 0);
        assert_eq!(DRM_IOCTL_AMDXDNA_SET_STATE, 0xc010_6448);
        assert_eq!(crate::PowerMode::Default as u8, 0);
        assert_eq!(crate::PowerMode::Performance as u8, 3);
        assert_eq!(crate::PowerMode::Turbo as u8, 4);
    }
}
