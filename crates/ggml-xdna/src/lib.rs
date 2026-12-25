//! Dynamically loadable `llama.cpp` backend plugin (`libggml-xdna.so`)
//! pairing AMD XDNA 2 (AIE2P) NPU prefill with `ggml-vulkan` decode over
//! zero-copy `Vulkan_XDNA_Shared` `dma-buf` slabs.

#![allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    unnecessary_transmutes
)]

mod compute;
mod fusion;
mod moe;
mod native_prefill;
mod vk_interop;

#[allow(clippy::ptr_offset_with_cast, clippy::upper_case_acronyms)]
mod sys {
    include!(concat!(env!("OUT_DIR"), "/ggml_bindings.rs"));
}

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::{Arc, OnceLock};

use xdna_driver::{XdnaDevice, DEFAULT_MAX_BO_BYTES};

const BACKEND_NAME: &[u8] = b"XDNA2\0";
const DEVICE_DESC: &[u8] = b"AMD Ryzen AI XDNA 2 NPU (AIE2P)\0";
const BUFT_NAME: &[u8] = b"XDNA2_Shared\0";
const VK_SHARED_BUFT_NAME: &str = "Vulkan_XDNA_Shared";

// Unique 16-byte GUID for XDNA2 backend
static XDNA_GUID: sys::ggml_guid = [
    0x58, 0x44, 0x4E, 0x41, 0x32, 0x5F, 0x47, 0x47, 0x4D, 0x4C, 0x5F, 0x4E, 0x50, 0x55, 0x00, 0x01,
];

struct XdnaGlobalState {
    device: Option<Arc<XdnaDevice>>,
    min_prefill_tokens: i64,
    min_prefill_tokens_explicit: bool,
    min_mac_threshold: i64,
}

pub(crate) const DEFAULT_MOE_MIN_PREFILL_TOKENS: i64 = 128;

impl XdnaGlobalState {
    pub(crate) fn effective_min_prefill_tokens(&self, is_moe_graph: bool) -> i64 {
        if self.min_prefill_tokens_explicit {
            self.min_prefill_tokens
        } else if is_moe_graph {
            self.min_prefill_tokens.max(DEFAULT_MOE_MIN_PREFILL_TOKENS)
        } else {
            self.min_prefill_tokens
        }
    }
}

unsafe impl Send for XdnaGlobalState {}
unsafe impl Sync for XdnaGlobalState {}

fn global_state() -> &'static XdnaGlobalState {
    static STATE: OnceLock<XdnaGlobalState> = OnceLock::new();
    STATE.get_or_init(|| {
        let device = XdnaDevice::open_default().ok().map(Arc::new);
        let parsed_min_tokens = std::env::var("GGML_XDNA_MIN_TOKENS")
            .ok()
            .and_then(|v| v.parse::<i64>().ok());
        let min_prefill_tokens_explicit = parsed_min_tokens.is_some();
        let min_prefill_tokens = parsed_min_tokens.unwrap_or(32);
        let min_mac_threshold = std::env::var("GGML_XDNA_MIN_MACS")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(32768);
        XdnaGlobalState {
            device,
            min_prefill_tokens,
            min_prefill_tokens_explicit,
            min_mac_threshold,
        }
    })
}

// ---------------------------------------------------------------------------
// Minimal XDNA2_Shared host buffer type (fallback if allocated standalone)
// ---------------------------------------------------------------------------

unsafe extern "C" fn xdna_buft_get_name(_buft: sys::ggml_backend_buffer_type_t) -> *const c_char {
    BUFT_NAME.as_ptr() as *const c_char
}

unsafe extern "C" fn xdna_buf_free(buffer: sys::ggml_backend_buffer_t) {
    if !buffer.is_null() && !(*buffer).context.is_null() {
        libc::free((*buffer).context);
    }
}

unsafe extern "C" fn xdna_buf_get_base(buffer: sys::ggml_backend_buffer_t) -> *mut c_void {
    (*buffer).context
}

unsafe extern "C" fn xdna_buf_set_tensor(
    _buffer: sys::ggml_backend_buffer_t,
    tensor: *mut sys::ggml_tensor,
    data: *const c_void,
    offset: usize,
    size: usize,
) {
    if size > 0 && !tensor.is_null() && !(*tensor).data.is_null() {
        ptr::copy_nonoverlapping(
            data as *const u8,
            ((*tensor).data as *mut u8).add(offset),
            size,
        );
    }
}

unsafe extern "C" fn xdna_buf_get_tensor(
    _buffer: sys::ggml_backend_buffer_t,
    tensor: *const sys::ggml_tensor,
    data: *mut c_void,
    offset: usize,
    size: usize,
) {
    if size > 0 && !tensor.is_null() && !(*tensor).data.is_null() {
        ptr::copy_nonoverlapping(
            ((*tensor).data as *const u8).add(offset),
            data as *mut u8,
            size,
        );
    }
}

unsafe extern "C" fn xdna_buf_clear(buffer: sys::ggml_backend_buffer_t, value: u8) {
    if !buffer.is_null() && !(*buffer).context.is_null() && (*buffer).size > 0 {
        ptr::write_bytes((*buffer).context as *mut u8, value, (*buffer).size);
    }
}

unsafe extern "C" fn xdna_buft_alloc_buffer(
    buft: sys::ggml_backend_buffer_type_t,
    size: usize,
) -> sys::ggml_backend_buffer_t {
    let alloc_size = size.max(256);
    let mut ptr_out: *mut c_void = ptr::null_mut();
    if libc::posix_memalign(&mut ptr_out, 256, alloc_size) != 0 || ptr_out.is_null() {
        return ptr::null_mut();
    }
    let iface = sys::ggml_backend_buffer_i {
        free_buffer: Some(xdna_buf_free),
        get_base: Some(xdna_buf_get_base),
        init_tensor: None,
        memset_tensor: None,
        set_tensor: Some(xdna_buf_set_tensor),
        get_tensor: Some(xdna_buf_get_tensor),
        set_tensor_2d: None,
        get_tensor_2d: None,
        cpy_tensor: None,
        clear: Some(xdna_buf_clear),
        reset: None,
        set_tensor_n: None,
        get_tensor_n: None,
        cpy_tensor_n: None,
    };
    let buf = Box::new(sys::ggml_backend_buffer {
        iface,
        buft,
        context: ptr_out,
        size,
        usage: sys::ggml_backend_buffer_usage_GGML_BACKEND_BUFFER_USAGE_ANY,
    });
    Box::into_raw(buf)
}

unsafe extern "C" fn xdna_buft_get_alignment(_buft: sys::ggml_backend_buffer_type_t) -> usize {
    256
}

unsafe extern "C" fn xdna_buft_is_host(_buft: sys::ggml_backend_buffer_type_t) -> bool {
    true
}

// ---------------------------------------------------------------------------
// Backend stream (graph_compute)
// ---------------------------------------------------------------------------

unsafe extern "C" fn xdna_backend_get_name(_backend: sys::ggml_backend_t) -> *const c_char {
    BACKEND_NAME.as_ptr() as *const c_char
}

unsafe extern "C" fn xdna_backend_free(backend: sys::ggml_backend_t) {
    if backend.is_null() {
        return;
    }
    drop(Box::from_raw(backend));
}

unsafe extern "C" fn xdna_backend_synchronize(_backend: sys::ggml_backend_t) {}

unsafe extern "C" fn xdna_backend_graph_compute(
    backend: sys::ggml_backend_t,
    cgraph: *mut sys::ggml_cgraph,
) -> sys::ggml_status {
    if backend.is_null() || cgraph.is_null() {
        return sys::ggml_status_GGML_STATUS_FAILED;
    }
    let n_nodes = (*cgraph).n_nodes as usize;
    if n_nodes == 0 {
        return sys::ggml_status_GGML_STATUS_SUCCESS;
    }
    if moe::bypass((*cgraph).nodes.cast(), n_nodes) {
        return sys::ggml_status_GGML_STATUS_FAILED;
    }
    let nodes = core::slice::from_raw_parts((*cgraph).nodes, n_nodes);

    for &node in nodes {
        if native_prefill::run(node.cast()) != 1 {
            return sys::ggml_status_GGML_STATUS_FAILED;
        }
    }
    sys::ggml_status_GGML_STATUS_SUCCESS
}

// ---------------------------------------------------------------------------
// Backend device (XDNA2)
// ---------------------------------------------------------------------------

unsafe extern "C" fn xdna_dev_get_name(_dev: sys::ggml_backend_dev_t) -> *const c_char {
    BACKEND_NAME.as_ptr() as *const c_char
}

unsafe extern "C" fn xdna_dev_get_description(_dev: sys::ggml_backend_dev_t) -> *const c_char {
    DEVICE_DESC.as_ptr() as *const c_char
}

unsafe extern "C" fn xdna_dev_get_memory(
    _dev: sys::ggml_backend_dev_t,
    free: *mut usize,
    total: *mut usize,
) {
    let cap = DEFAULT_MAX_BO_BYTES as usize;
    if !free.is_null() {
        *free = cap;
    }
    if !total.is_null() {
        *total = cap;
    }
}

unsafe extern "C" fn xdna_dev_get_type(
    _dev: sys::ggml_backend_dev_t,
) -> sys::ggml_backend_dev_type {
    sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_ACCEL
}

unsafe extern "C" fn xdna_dev_get_props(
    dev: sys::ggml_backend_dev_t,
    props: *mut sys::ggml_backend_dev_props,
) {
    if props.is_null() {
        return;
    }
    (*props).name = xdna_dev_get_name(dev);
    (*props).description = xdna_dev_get_description(dev);
    xdna_dev_get_memory(dev, &mut (*props).memory_free, &mut (*props).memory_total);
    (*props).type_ = xdna_dev_get_type(dev);
    (*props).device_id = ptr::null();
    (*props).caps = sys::ggml_backend_dev_caps {
        async_: false,
        host_buffer: false,
        buffer_from_host_ptr: false,
        events: false,
        ..Default::default()
    };
}

unsafe extern "C" fn xdna_dev_init_backend(
    dev: sys::ggml_backend_dev_t,
    _params: *const c_char,
) -> sys::ggml_backend_t {
    if global_state().device.is_none() {
        return ptr::null_mut();
    }
    let iface = sys::ggml_backend_i {
        get_name: Some(xdna_backend_get_name),
        free: Some(xdna_backend_free),
        set_tensor_async: None,
        get_tensor_async: None,
        set_tensor_2d_async: None,
        get_tensor_2d_async: None,
        cpy_tensor_async: None,
        synchronize: Some(xdna_backend_synchronize),
        graph_plan_create: None,
        graph_plan_free: None,
        graph_plan_update: None,
        graph_plan_compute: None,
        graph_compute: Some(xdna_backend_graph_compute),
        event_record: None,
        event_wait: None,
        graph_optimize: None,
    };
    let backend = Box::new(sys::ggml_backend {
        guid: XDNA_GUID.as_ptr() as sys::ggml_guid_t,
        iface,
        device: dev,
        context: ptr::null_mut(),
    });
    Box::into_raw(backend)
}

unsafe fn buft_name_str(buft: sys::ggml_backend_buffer_type_t) -> Option<&'static str> {
    if buft.is_null() {
        return None;
    }
    let get_name = (*buft).iface.get_name?;
    let cstr = get_name(buft);
    if cstr.is_null() {
        return None;
    }
    CStr::from_ptr(cstr).to_str().ok()
}

unsafe extern "C" fn xdna_dev_supports_buft(
    _dev: sys::ggml_backend_dev_t,
    buft: sys::ggml_backend_buffer_type_t,
) -> bool {
    matches!(
        buft_name_str(buft),
        Some(VK_SHARED_BUFT_NAME) | Some("XDNA2_Shared")
    )
}

unsafe extern "C" fn xdna_dev_supports_op(
    _dev: sys::ggml_backend_dev_t,
    _op: *const sys::ggml_tensor,
) -> bool {
    // Vulkan owns the graph allocation and can retry a failed prefill in place.
    // The scheduler must not allocate a separate output on this device.
    false
}

unsafe extern "C" fn xdna_dev_offload_op(
    dev: sys::ggml_backend_dev_t,
    op: *const sys::ggml_tensor,
) -> bool {
    xdna_dev_supports_op(dev, op)
}

struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

fn static_buft() -> sys::ggml_backend_buffer_type_t {
    static BUFT: OnceLock<SyncPtr<sys::ggml_backend_buffer_type>> = OnceLock::new();
    BUFT.get_or_init(|| {
        let b = Box::new(sys::ggml_backend_buffer_type {
            iface: sys::ggml_backend_buffer_type_i {
                get_name: Some(xdna_buft_get_name),
                alloc_buffer: Some(xdna_buft_alloc_buffer),
                alloc_buffer_n: None,
                get_alignment: Some(xdna_buft_get_alignment),
                get_max_size: None,
                get_alloc_size: None,
                get_alloc_size_n: None,
                is_host: Some(xdna_buft_is_host),
            },
            device: static_device(),
            context: ptr::null_mut(),
        });
        SyncPtr(Box::into_raw(b))
    })
    .0
}

unsafe extern "C" fn xdna_dev_get_buffer_type(
    _dev: sys::ggml_backend_dev_t,
) -> sys::ggml_backend_buffer_type_t {
    static_buft()
}

fn static_device() -> sys::ggml_backend_dev_t {
    static DEV: OnceLock<SyncPtr<sys::ggml_backend_device>> = OnceLock::new();
    DEV.get_or_init(|| {
        let d = Box::new(sys::ggml_backend_device {
            iface: sys::ggml_backend_device_i {
                get_name: Some(xdna_dev_get_name),
                get_description: Some(xdna_dev_get_description),
                get_memory: Some(xdna_dev_get_memory),
                get_type: Some(xdna_dev_get_type),
                get_props: Some(xdna_dev_get_props),
                init_backend: Some(xdna_dev_init_backend),
                get_buffer_type: Some(xdna_dev_get_buffer_type),
                get_host_buffer_type: None,
                buffer_from_host_ptr: None,
                supports_op: Some(xdna_dev_supports_op),
                supports_buft: Some(xdna_dev_supports_buft),
                offload_op: Some(xdna_dev_offload_op),
                event_new: None,
                event_free: None,
                event_synchronize: None,
            },
            reg: static_reg(),
            context: ptr::null_mut(),
        });
        SyncPtr(Box::into_raw(d))
    })
    .0
}

// ---------------------------------------------------------------------------
// Backend registry & GGML_BACKEND_DL entry points
// ---------------------------------------------------------------------------

unsafe extern "C" fn xdna_reg_get_name(_reg: sys::ggml_backend_reg_t) -> *const c_char {
    BACKEND_NAME.as_ptr() as *const c_char
}

unsafe extern "C" fn xdna_get_proc_address(
    _reg: sys::ggml_backend_reg_t,
    name: *const c_char,
) -> *mut c_void {
    match CStr::from_ptr(name).to_bytes() {
        b"ggml_xdna_bypass_moe" => moe::bypass as *mut c_void,
        b"ggml_xdna_begin_catalog" => native_prefill::begin_catalog as *mut c_void,
        b"ggml_xdna_begin_catalog_v2" => native_prefill::begin_catalog_v2 as *mut c_void,
        b"ggml_xdna_retain_catalog" => native_prefill::retain_catalog as *mut c_void,
        b"ggml_xdna_release_catalog" => native_prefill::release_catalog as *mut c_void,
        b"ggml_xdna_default_q8_placement" => native_prefill::default_q8_placement as *mut c_void,
        b"ggml_xdna_prefill_supports_q2_weight_shape" => {
            native_prefill::supports_q2_weight_shape as *mut c_void
        }
        b"ggml_xdna_prefill_supports_q4v3_weight_shape" => {
            native_prefill::supports_q4v3_weight_shape as *mut c_void
        }
        b"ggml_xdna_prefill_supports_mxfp4_weight_shape" => {
            native_prefill::supports_mxfp4_weight_shape as *mut c_void
        }
        b"ggml_xdna_prefill_supports" => native_prefill::supports as *mut c_void,
        b"ggml_xdna_prefill_supports_shape" => native_prefill::supports_shape as *mut c_void,
        b"ggml_xdna_prefill_supports_bfp16_weight_shape" => {
            native_prefill::supports_bfp16_weight_shape as *mut c_void
        }
        b"ggml_xdna_prefill_supports_weight_shape" => {
            native_prefill::supports_weight_shape as *mut c_void
        }
        b"ggml_xdna_prefill_run" => native_prefill::run as *mut c_void,
        b"ggml_xdna_prefill_run_group" => native_prefill::run_group as *mut c_void,
        b"ggml_xdna_gpu_pack_prepare" => native_prefill::gpu_pack_prepare as *mut c_void,
        b"ggml_xdna_prefill_run_group_prepacked" => {
            native_prefill::run_group_prepacked as *mut c_void
        }
        b"ggml_xdna_min_model_elems" => native_prefill::min_model_elems as *mut c_void,
        b"ggml_xdna_min_weight_elems" => native_prefill::min_weight_elems as *mut c_void,
        b"ggml_xdna_min_weight_k" => native_prefill::min_weight_k as *mut c_void,
        b"ggml_xdna_weight_n_align" => native_prefill::weight_n_align as *mut c_void,
        b"ggml_xdna_prefill_run_rms_group" => native_prefill::run_rms_group as *mut c_void,
        b"ggml_xdna_prefill_supports_rms_width" => {
            native_prefill::supports_rms_width as *mut c_void
        }
        b"ggml_xdna_prefill_run_swiglu" => native_prefill::run_swiglu as *mut c_void,
        b"ggml_xdna_prefill_supports_swiglu" => native_prefill::supports_swiglu as *mut c_void,
        b"ggml_xdna_allocate_shared" => native_prefill::allocate_shared as *mut c_void,
        b"ggml_xdna_release_shared" => native_prefill::release_shared as *mut c_void,
        _ => ptr::null_mut(),
    }
}

unsafe extern "C" fn xdna_reg_get_device_count(_reg: sys::ggml_backend_reg_t) -> usize {
    if global_state().device.is_some() {
        1
    } else {
        0
    }
}

unsafe extern "C" fn xdna_reg_get_device(
    _reg: sys::ggml_backend_reg_t,
    index: usize,
) -> sys::ggml_backend_dev_t {
    if index == 0 && global_state().device.is_some() {
        static_device()
    } else {
        ptr::null_mut()
    }
}

fn static_reg() -> sys::ggml_backend_reg_t {
    static REG: OnceLock<SyncPtr<sys::ggml_backend_reg>> = OnceLock::new();
    REG.get_or_init(|| {
        let r = Box::new(sys::ggml_backend_reg {
            api_version: sys::GGML_BACKEND_API_VERSION as c_int,
            iface: sys::ggml_backend_reg_i {
                get_name: Some(xdna_reg_get_name),
                get_device_count: Some(xdna_reg_get_device_count),
                get_device: Some(xdna_reg_get_device),
                get_proc_address: Some(xdna_get_proc_address),
            },
            context: ptr::null_mut(),
        });
        SyncPtr(Box::into_raw(r))
    })
    .0
}

#[no_mangle]
pub extern "C" fn ggml_backend_init() -> sys::ggml_backend_reg_t {
    static_reg()
}

#[no_mangle]
pub extern "C" fn ggml_backend_score() -> c_int {
    if global_state().device.is_some() {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_min_prefill_tokens_defaults_to_128_and_honors_explicit_override() {
        let default_state = XdnaGlobalState {
            device: None,
            min_prefill_tokens: 32,
            min_prefill_tokens_explicit: false,
            min_mac_threshold: 32768,
        };
        assert_eq!(default_state.effective_min_prefill_tokens(false), 32);
        assert_eq!(default_state.effective_min_prefill_tokens(true), 128);

        let override_state = XdnaGlobalState {
            device: None,
            min_prefill_tokens: 64,
            min_prefill_tokens_explicit: true,
            min_mac_threshold: 32768,
        };
        assert_eq!(override_state.effective_min_prefill_tokens(false), 64);
        assert_eq!(override_state.effective_min_prefill_tokens(true), 64);
    }
}
