//! Runtime registry interop with patched `libggml-vulkan.so`.

use std::ffi::{c_char, c_void};

use q4_xdna2_abi::XdnaVkSlabExport;

use crate::sys;

type ExportDmabufFn = unsafe extern "C" fn(*const c_void, *mut XdnaVkSlabExport) -> bool;

fn resolve_proc(name: &[u8]) -> *mut c_void {
    unsafe {
        let mut ptr = libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr().cast());
        if ptr.is_null() {
            // Backend DSOs are opened with RTLD_LOCAL by ggml.
            let lookup = libc::dlsym(libc::RTLD_DEFAULT, c"ggml_backend_reg_by_name".as_ptr());
            if !lookup.is_null() {
                let lookup: unsafe extern "C" fn(*const c_char) -> sys::ggml_backend_reg_t =
                    core::mem::transmute(lookup);
                let reg = lookup(c"Vulkan".as_ptr());
                if let Some(backend) = reg.as_ref() {
                    if let Some(get_proc) = backend.iface.get_proc_address {
                        ptr = get_proc(reg, name.as_ptr().cast());
                    }
                }
            }
        }
        ptr
    }
}

pub fn weight_flushed_at_repack(tensor: *const c_void) -> bool {
    let ptr = resolve_proc(b"ggml_vk_weight_flushed_at_repack\0");
    if ptr.is_null() {
        return false;
    }
    let is_flushed: unsafe extern "C" fn(*const c_void) -> bool =
        unsafe { core::mem::transmute(ptr) };
    unsafe { is_flushed(tensor) }
}

pub fn export_buffer_dmabuf(ggml_buffer: *const c_void) -> Option<XdnaVkSlabExport> {
    export(b"ggml_vk_export_dmabuf\0", ggml_buffer)
}

pub fn export_tensor_dmabuf(ggml_tensor: *const c_void) -> Option<XdnaVkSlabExport> {
    export(b"ggml_vk_export_tensor_dmabuf\0", ggml_tensor)
}

fn export(name: &[u8], object: *const c_void) -> Option<XdnaVkSlabExport> {
    let ptr = resolve_proc(name);
    if ptr.is_null() {
        return None;
    }
    let f: ExportDmabufFn = unsafe { core::mem::transmute(ptr) };
    let mut out = XdnaVkSlabExport {
        magic: 0,
        version: 0,
        dmabuf_fd: -1,
        byte_offset: 0,
        byte_size: 0,
        syncobj_handle: 0,
        flags: 0,
    };
    let ok = unsafe { f(object, &mut out) };
    (ok && out.is_valid()).then_some(out)
}
