//! Safe Rust wrapper over Linux `/dev/accel/accel0` (`amdxdna`) ioctls,
//! PRIME `dma-buf` import with 18 GiB LRU BO windowing, and `drm_syncobj` fences.

pub mod bo_window;
pub mod catalog;
pub mod device;
pub mod dma_patch;
pub mod error;
pub mod gemm;
pub mod syncobj;
pub mod sys;

pub use bo_window::{
    BoBackend, BoWindowManager, BoWindowStats, MappedBo, SlabKey, DEFAULT_MAX_BO_BYTES,
};
pub use device::{
    dmabuf_sync, mmap_fd, AieMetadata, BoInfo, FirmwareVersion, MmapRegion, PowerMode,
    ResourceInfo, XdnaDevice, DEFAULT_DEVICE_PATH,
};
pub use dma_patch::{DualGemmShape, RuntimeGemmShape};
pub use error::{Result, XdnaError};
pub use gemm::{GemmKernel, SharedBo};
pub use syncobj::DrmSyncobj;
