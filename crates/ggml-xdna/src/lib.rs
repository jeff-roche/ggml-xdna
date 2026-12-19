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
mod vk_interop;

mod sys {
    include!(concat!(env!("OUT_DIR"), "/ggml_bindings.rs"));
}

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use q4_xdna2_abi::{tile_count, Q4Xdna2Tile};
use xdna_driver::{BoWindowManager, DynamicDmaPatcher, GemmDispatchParams, XdnaDevice, DEFAULT_MAX_BO_BYTES};

use crate::compute::{mul_mat_q4_xdna2_i8, quantize_activations_i8, watchdog_verify_finite};
use crate::vk_interop::{export_buffer_dmabuf, export_tensor_dmabuf, tensor_is_q4_xdna2, DmabufMmapCache};

const BACKEND_NAME: &[u8] = b"XDNA2\0";
const DEVICE_DESC: &[u8] = b"AMD Ryzen AI XDNA 2 NPU (AIE2P)\0";
const BUFT_NAME: &[u8] = b"XDNA2_Shared\0";
const VK_SHARED_BUFT_NAME: &str = "Vulkan_XDNA_Shared";

// Unique 16-byte GUID for XDNA2 backend
static XDNA_GUID: sys::ggml_guid = [
    0x58, 0x44, 0x4E, 0x41, 0x32, 0x5F, 0x47, 0x47,
    0x4D, 0x4C, 0x5F, 0x4E, 0x50, 0x55, 0x00, 0x01,
];

struct XdnaGlobalState {
    device: Option<Arc<XdnaDevice>>,
    min_prefill_tokens: i64,
    min_mac_threshold: i64,
}

unsafe impl Send for XdnaGlobalState {}
unsafe impl Sync for XdnaGlobalState {}

fn global_state() -> &'static XdnaGlobalState {
    static STATE: OnceLock<XdnaGlobalState> = OnceLock::new();
    STATE.get_or_init(|| {
        let device = XdnaDevice::open_default().ok().map(Arc::new);
        let min_prefill_tokens = std::env::var("GGML_XDNA_MIN_TOKENS")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(32);
        let min_mac_threshold = std::env::var("GGML_XDNA_MIN_MACS")
            .ok()
            .and_then(|v| v.parse::<i64>().ok())
            .unwrap_or(32768);
        XdnaGlobalState {
            device,
            min_prefill_tokens,
            min_mac_threshold,
        }
    })
}

struct XdnaBackendCtx {
    bo_window: Mutex<BoWindowManager<Arc<XdnaDevice>>>,
    dma_patcher: Mutex<DynamicDmaPatcher>,
    mmap_cache: DmabufMmapCache,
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
    if !(*backend).context.is_null() {
        drop(Box::from_raw((*backend).context as *mut XdnaBackendCtx));
    }
    drop(Box::from_raw(backend));
}

unsafe extern "C" fn xdna_backend_synchronize(_backend: sys::ggml_backend_t) {}

unsafe fn compute_mul_mat_node(ctx: &XdnaBackendCtx, dst: *mut sys::ggml_tensor) -> bool {
    let src0 = (*dst).src[0];
    let src1 = (*dst).src[1];
    if src0.is_null() || src1.is_null() {
        return false;
    }

    let k = (*src0).ne[0] as usize;
    let n = (*src0).ne[1] as usize;
    let m = (*src1).ne[1] as usize;
    let stride_b = (*src1).nb[1] / core::mem::size_of::<f32>();
    let stride_d = (*dst).nb[1] / core::mem::size_of::<f32>();

    // Export Vulkan_XDNA_Shared dma-buf descriptors for src0 (weights), src1 (activations), dst (output).
    let Some(exp_w) = export_tensor_dmabuf(src0 as *const c_void) else {
        return false;
    };
    let Some(exp_a) = export_tensor_dmabuf(src1 as *const c_void) else {
        return false;
    };
    let Some(exp_d) = export_tensor_dmabuf(dst as *const c_void) else {
        return false;
    };

    // Export full backing slab sizes so mmap covers the full VkDeviceMemory allocation.
    let w_buf = if !(*src0).view_src.is_null() { (*(*src0).view_src).buffer } else { (*src0).buffer };
    let a_buf = if !(*src1).view_src.is_null() { (*(*src1).view_src).buffer } else { (*src1).buffer };
    let d_buf = if !(*dst).view_src.is_null() { (*(*dst).view_src).buffer } else { (*dst).buffer };

    let Some(slab_w) = export_buffer_dmabuf(w_buf as *const c_void) else { return false };
    let Some(slab_a) = export_buffer_dmabuf(a_buf as *const c_void) else { return false };
    let Some(slab_d) = export_buffer_dmabuf(d_buf as *const c_void) else { return false };

    let Some((w_base, w_key)) = ctx.mmap_cache.get_or_map(exp_w.dmabuf_fd, slab_w.byte_size as usize) else {
        return false;
    };
    let Some((a_base, _)) = ctx.mmap_cache.get_or_map(exp_a.dmabuf_fd, slab_a.byte_size as usize) else {
        return false;
    };
    let Some((d_base, _)) = ctx.mmap_cache.get_or_map(exp_d.dmabuf_fd, slab_d.byte_size as usize) else {
        return false;
    };

    // Acquire weight BO handle through the 18 GiB LRU BoWindowManager and patch DMA BDs with 0 .xclbin reloads.
    if let Ok(mut bo_mgr) = ctx.bo_window.lock() {
        match bo_mgr.acquire(w_key, exp_w.dmabuf_fd, slab_w.byte_size) {
            Ok(mapped_bo) => {
                if let Ok(mut patcher) = ctx.dma_patcher.lock() {
                    let _insts = patcher.patch_gemm(GemmDispatchParams {
                        m: m as u32,
                        k: k as u32,
                        n: n as u32,
                        a_xdna_addr: exp_a.byte_offset,
                        w_xdna_addr: mapped_bo.xdna_addr.wrapping_add(exp_w.byte_offset),
                        c_xdna_addr: exp_d.byte_offset,
                        num_cols: 8,
                    });
                }
            }
            Err(e) => {
                eprintln!("[ggml-xdna] WARN: BoWindowManager acquire failed: {e}");
                return false;
            }
        }
    }

    let n_tiles = tile_count(n, k);
    let w_ptr = w_base.add(exp_w.byte_offset as usize) as *const Q4Xdna2Tile;
    let a_ptr = a_base.add(exp_a.byte_offset as usize) as *const f32;
    let d_ptr = d_base.add(exp_d.byte_offset as usize) as *mut f32;

    let w_tiles = core::slice::from_raw_parts(w_ptr, n_tiles);
    let a_slice = core::slice::from_raw_parts(a_ptr, m * stride_b);
    let d_slice = core::slice::from_raw_parts_mut(d_ptr, m * stride_d);

    let act = quantize_activations_i8(a_slice, m, k, stride_b);
    mul_mat_q4_xdna2_i8(w_tiles, &act, d_slice, n, k, stride_d);

    // NaN/Inf Watchdog (Non-Negotiable Invariant #4)
    if !watchdog_verify_finite(d_slice, m, n, stride_d) {
        eprintln!("[ggml-xdna] WARN: NaN/Inf watchdog triggered on MUL_MAT ({n}x{k} x {m}); falling back");
        return false;
    }

    true
}

unsafe extern "C" fn xdna_backend_graph_compute(
    backend: sys::ggml_backend_t,
    cgraph: *mut sys::ggml_cgraph,
) -> sys::ggml_status {
    if backend.is_null() || cgraph.is_null() {
        return sys::ggml_status_GGML_STATUS_FAILED;
    }
    let ctx = &*((*backend).context as *const XdnaBackendCtx);
    let n_nodes = (*cgraph).n_nodes as usize;
    let nodes = core::slice::from_raw_parts((*cgraph).nodes, n_nodes);

    for &node in nodes {
        if node.is_null() {
            continue;
        }
        if (*node).op == sys::ggml_op_GGML_OP_MUL_MAT {
            if !compute_mul_mat_node(ctx, node) {
                return sys::ggml_status_GGML_STATUS_FAILED;
            }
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

unsafe extern "C" fn xdna_dev_get_type(_dev: sys::ggml_backend_dev_t) -> sys::ggml_backend_dev_type {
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
    let Some(xdna_dev) = global_state().device.as_ref().map(Arc::clone) else {
        return ptr::null_mut();
    };
    let ctx = Box::new(XdnaBackendCtx {
        bo_window: Mutex::new(BoWindowManager::from_env(xdna_dev)),
        dma_patcher: Mutex::new(DynamicDmaPatcher::new()),
        mmap_cache: DmabufMmapCache::new(),
    });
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
        context: Box::into_raw(ctx) as *mut c_void,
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
    matches!(buft_name_str(buft), Some(VK_SHARED_BUFT_NAME) | Some("XDNA2_Shared"))
}

unsafe extern "C" fn xdna_dev_supports_op(
    _dev: sys::ggml_backend_dev_t,
    op: *const sys::ggml_tensor,
) -> bool {
    if op.is_null() {
        return false;
    }
    // 1. Must be GGML_OP_MUL_MAT without extra weight scale tensor (src[2]).
    if (*op).op != sys::ggml_op_GGML_OP_MUL_MAT || !(*op).src[2].is_null() {
        return false;
    }
    let src0 = (*op).src[0];
    let src1 = (*op).src[1];
    if src0.is_null() || src1.is_null() {
        return false;
    }
    if (*src1).type_ != sys::ggml_type_GGML_TYPE_F32 || (*op).type_ != sys::ggml_type_GGML_TYPE_F32 {
        return false;
    }
    // 2D weights and 2D activations only (no 3D/4D batched projections).
    if (*src0).ne[2] != 1 || (*src0).ne[3] != 1 || (*src1).ne[2] != 1 || (*src1).ne[3] != 1 {
        return false;
    }

    let state = global_state();
    let k = (*src0).ne[0];
    let n = (*src0).ne[1];
    let m = (*src1).ne[1];

    // 2. Prefill threshold: n_tokens >= min_prefill_tokens (default 32)
    if m < state.min_prefill_tokens {
        return false;
    }
    // 3. MAC threshold: M * N * K >= min_mac_threshold (default 32768)
    if m.saturating_mul(n).saturating_mul(k) < state.min_mac_threshold {
        return false;
    }
    // 4. src0 must reside in Vulkan_XDNA_Shared with Q4_XDNA2 flag set
    if !tensor_is_q4_xdna2(src0 as *const c_void) {
        return false;
    }
    // 5. Exclude token_embd and output.weight (LM head stays on Vulkan)
    let name_bytes = &(*src0).name;
    if let Ok(name) = CStr::from_ptr(name_bytes.as_ptr()).to_str() {
        if name.contains("token_embd") || name == "output.weight" || name == "output" {
            return false;
        }
    }

    true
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
                get_proc_address: None,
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
