//! Runtime `dlsym(RTLD_DEFAULT, ...)` interop with patched `libggml-vulkan.so`
//! and zero-copy `dma-buf` slab mmap caching.

use std::collections::HashMap;
use std::ffi::c_void;
use std::os::fd::RawFd;
use std::sync::{Mutex, OnceLock};

use q4_xdna2_abi::XdnaVkSlabExport;
use xdna_driver::{mmap_fd, MmapRegion, SlabKey};

type ExportDmabufFn = unsafe extern "C" fn(*const c_void, *mut XdnaVkSlabExport) -> bool;
type ExportTensorDmabufFn = unsafe extern "C" fn(*const c_void, *mut XdnaVkSlabExport) -> bool;
type TensorIsQ4Xdna2Fn = unsafe extern "C" fn(*const c_void) -> bool;

struct VkSymbols {
    export_dmabuf: Option<ExportDmabufFn>,
    export_tensor_dmabuf: Option<ExportTensorDmabufFn>,
    tensor_is_q4_xdna2: Option<TensorIsQ4Xdna2Fn>,
}

// Safety: Function pointers resolved from RTLD_DEFAULT are process-global and thread-safe.
unsafe impl Send for VkSymbols {}
unsafe impl Sync for VkSymbols {}

fn resolve_sym<T>(name: &[u8]) -> Option<T> {
    unsafe {
        let ptr = libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr() as *const libc::c_char);
        if ptr.is_null() {
            None
        } else {
            Some(core::mem::transmute_copy(&ptr))
        }
    }
}

fn vk_symbols() -> &'static VkSymbols {
    static SYMS: OnceLock<VkSymbols> = OnceLock::new();
    SYMS.get_or_init(|| VkSymbols {
        export_dmabuf: resolve_sym(b"ggml_vk_export_dmabuf\0"),
        export_tensor_dmabuf: resolve_sym(b"ggml_vk_export_tensor_dmabuf\0"),
        tensor_is_q4_xdna2: resolve_sym(b"ggml_vk_tensor_is_q4_xdna2\0"),
    })
}

pub fn export_buffer_dmabuf(ggml_buffer: *const c_void) -> Option<XdnaVkSlabExport> {
    let f = vk_symbols().export_dmabuf?;
    let mut out = XdnaVkSlabExport {
        magic: 0,
        version: 0,
        dmabuf_fd: -1,
        byte_offset: 0,
        byte_size: 0,
        syncobj_handle: 0,
        flags: 0,
    };
    let ok = unsafe { f(ggml_buffer, &mut out) };
    if ok && out.is_valid() {
        Some(out)
    } else {
        None
    }
}

pub fn export_tensor_dmabuf(ggml_tensor: *const c_void) -> Option<XdnaVkSlabExport> {
    let f = vk_symbols().export_tensor_dmabuf?;
    let mut out = XdnaVkSlabExport {
        magic: 0,
        version: 0,
        dmabuf_fd: -1,
        byte_offset: 0,
        byte_size: 0,
        syncobj_handle: 0,
        flags: 0,
    };
    let ok = unsafe { f(ggml_tensor, &mut out) };
    if ok && out.is_valid() {
        Some(out)
    } else {
        None
    }
}

pub fn tensor_is_q4_xdna2(ggml_tensor: *const c_void) -> bool {
    let Some(f) = vk_symbols().tensor_is_q4_xdna2 else {
        return false;
    };
    unsafe { f(ggml_tensor) }
}

/// Caches zero-copy `mmap` views of Vulkan-owned `dma-buf` slabs keyed by `(inode, slab_size)`.
pub struct DmabufMmapCache {
    entries: Mutex<HashMap<(u64, usize), MmapRegion>>,
}

impl DmabufMmapCache {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Returns a raw pointer to the start of the `dma-buf` slab (valid while slab is alive).
    pub fn get_or_map(&self, fd: RawFd, slab_size: usize) -> Option<(*mut u8, SlabKey)> {
        let key = SlabKey::from_fd(fd, slab_size as u64).ok()?;
        let map_key = (key.dmabuf_inode, slab_size);
        let mut guard = self.entries.lock().ok()?;
        if let Some(region) = guard.get(&map_key) {
            return Some((region.as_ptr() as *mut u8, key));
        }
        let region = mmap_fd(fd, 0, slab_size).ok()?;
        let ptr = region.as_ptr() as *mut u8;
        guard.insert(map_key, region);
        Some((ptr, key))
    }
}
