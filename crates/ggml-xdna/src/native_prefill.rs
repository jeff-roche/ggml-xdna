use std::arch::x86_64::{__cpuid, __cpuid_count, _mm_clflush, _mm_mfence};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_int, c_void, CStr};
use std::os::fd::IntoRawFd;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use q4_xdna2_abi::{
    ActivationFormat, Q4Xdna2ActivationTile, Q4Xdna2GemmControl, XdnaGpuPackInfo,
    BFP16_XDNA2_TILE_BYTES, Q2_XDNA2_TILE_BYTES, Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION,
    Q4_XDNA2_ACTIVATION_FP_VERSION, Q4_XDNA2_ACTIVATION_ROW_SLICES, Q4_XDNA2_ACTIVATION_TILE_BYTES,
    Q4_XDNA2_ACTIVATION_TILE_VERSION, Q4_XDNA2_GEMM_ROW_ACTIVATIONS, Q4_XDNA2_GEMM_RUNTIME_VERSION,
    Q4_XDNA2_RMS_VERSION, Q4_XDNA2_RMS_WIDTH, Q4_XDNA2_SWIGLU_HIDDEN, Q4_XDNA2_SWIGLU_VERSION,
    Q4_XDNA2_SWIGLU_WIDTH, Q4_XDNA2_TILE_BYTES, Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_M, Q4_XDNA2_TILE_N,
    Q4_XDNA2_TILE_VERSION, Q4_XDNA2_V3_TILE_BYTES, XDNA_VK_FLAG_BFP16_XDNA2,
    XDNA_VK_FLAG_NPU_MAPPABLE, XDNA_VK_FLAG_Q2_XDNA2, XDNA_VK_FLAG_Q4_XDNA2,
    XDNA_VK_FLAG_Q4_XDNA2_V3,
};
use xdna_driver::gemm::{
    array_transaction_limits_for_weights, ArrayWeights, GemmHeap, MAX_RUNTIME_GEMM_BLOCKS,
};
use xdna_driver::{
    mmap_fd, sys as drm, BoWindowManager, GemmKernel, MappedBo, MmapRegion, RuntimeGemmShape,
    SharedBo, SlabKey, XdnaDevice, XdnaError,
};

use crate::{
    compute::{
        pack_activations_fp, pack_activations_fp_row_sliced, pack_activations_q8_1, Watchdog,
    },
    global_state, sys, vk_interop,
};

const RMS_ROW_BYTES: usize = Q4_XDNA2_RMS_WIDTH * std::mem::size_of::<f32>();
const MAX_BATCH_SCRATCH_BYTES: usize = 32 * 1024 * 1024;
const DEFAULT_MIN_WEIGHT_ELEMS: usize = 8_388_608;
const DEFAULT_SHAPE_POLICY: &str = include_str!("../catalogs/wp08-m256-shapes.json");

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    k: usize,
    n: usize,
}

struct ParametricShapes {
    k_align: usize,
    n_align: usize,
    k_min: usize,
    n_min: usize,
    max_k: usize,
    max_n: usize,
    max_weight_bytes: usize,
    format: ActivationFormat,
    columns: u32,
}

impl ParametricShapes {
    fn from_bounds(
        bounds: &serde_json::Value,
        format: ActivationFormat,
        columns: u32,
        max_dma_ops: usize,
    ) -> Option<Self> {
        let get = |key: &str| {
            usize::try_from(bounds[key].as_u64()?)
                .ok()
                .filter(|&n| n != 0)
        };
        let policy = Self {
            k_align: get("k_align")?,
            n_align: get("n_align")?,
            k_min: get("k_min")?,
            n_min: get("n_min")?,
            max_k: get("max_k")?,
            max_n: get("max_n")?,
            max_weight_bytes: get("max_weight_bytes")?,
            format,
            columns,
        };
        if max_dma_ops > get("max_dma_ops")?
            || !policy.k_align.is_multiple_of(Q4_XDNA2_TILE_K)
            || !policy
                .n_align
                .is_multiple_of(Q4_XDNA2_TILE_N * columns as usize)
            || policy.k_min > policy.max_k
            || policy.n_min > policy.max_n
            || !policy.k_min.is_multiple_of(policy.k_align)
            || !policy.n_min.is_multiple_of(policy.n_align)
            || !policy.max_k.is_multiple_of(policy.k_align)
            || !policy.max_n.is_multiple_of(policy.n_align)
        {
            return None;
        }
        let max_shape = RuntimeGemmShape::for_format(policy.max_k, policy.max_n, columns, format)?;
        (max_shape.activation_bo_bytes() <= MAX_BATCH_SCRATCH_BYTES).then_some(policy)
    }

    fn allows(&self, shape: Shape) -> bool {
        (self.k_min..=self.max_k).contains(&shape.k)
            && (self.n_min..=self.max_n).contains(&shape.n)
            && shape.k.is_multiple_of(self.k_align)
            && shape.n.is_multiple_of(self.n_align)
            && RuntimeGemmShape::for_format(shape.k, shape.n, self.columns, self.format)
                .is_some_and(|gemm| gemm.weight_bytes() <= self.max_weight_bytes)
    }
}

struct ShapePolicy {
    entries: HashSet<Shape>,
    bounds: Option<ParametricShapes>,
    strict_allowlist: bool,
    min_weight_elems: usize,
}

impl ShapePolicy {
    fn allows(&self, shape: Shape) -> bool {
        shape.k.saturating_mul(shape.n) >= self.min_weight_elems
            && self
                .bounds
                .as_ref()
                .is_none_or(|bounds| bounds.allows(shape))
            && ((self.bounds.is_some() && !self.strict_allowlist) || self.entries.contains(&shape))
    }
}

struct Artifact {
    pdi: PathBuf,
    instructions: PathBuf,
    rmsnorm: Option<PathBuf>,
    swiglu: Option<PathBuf>,
    columns: u32,
    array_columns: u32,
    weights: ArrayWeights,
}

impl Artifact {
    fn from_manifest(path: &std::path::Path, entry: &serde_json::Value) -> Option<Self> {
        let rmsnorm = if let Some(rms) = entry.get("rmsnorm") {
            if rms["version"].as_u64()? != u64::from(Q4_XDNA2_RMS_VERSION)
                || rms["width"].as_u64()? != Q4_XDNA2_RMS_WIDTH as u64
            {
                return None;
            }
            Some(path.join(rms["insts"].as_str()?))
        } else {
            None
        };
        let swiglu = if let Some(swiglu) = entry.get("swiglu") {
            if swiglu["version"].as_u64()? != u64::from(Q4_XDNA2_SWIGLU_VERSION)
                || swiglu["width"].as_u64()? != Q4_XDNA2_SWIGLU_WIDTH as u64
                || swiglu["hidden"].as_u64()? != Q4_XDNA2_SWIGLU_HIDDEN as u64
            {
                return None;
            }
            Some(path.join(swiglu["insts"].as_str()?))
        } else {
            None
        };
        let array_columns = match entry.get("array_columns") {
            Some(count) => u32::try_from(count.as_u64()?).ok()?,
            None => 1,
        };
        if !matches!(array_columns, 1 | 4 | 8)
            || (array_columns > 1 && (rmsnorm.is_some() || swiglu.is_some()))
        {
            return None;
        }
        let weights = match entry["weight_mode"].as_str() {
            None if entry.get("weight_mode").is_none() => ArrayWeights::Q4,
            Some("q4v3") if entry["weight_tile_bytes"] == Q4_XDNA2_V3_TILE_BYTES => {
                ArrayWeights::Q4V3
            }
            Some("unified") => ArrayWeights::Unified,
            Some("bfp16") => ArrayWeights::Bfp16,
            Some("q2") if entry["weight_tile_bytes"] == Q2_XDNA2_TILE_BYTES => ArrayWeights::Q2,
            _ => return None,
        };
        if weights != ArrayWeights::Q4
            && (array_columns != 8
                || entry["columns"] != 8
                || entry["token_tiles"].as_u64().is_none_or(|t| t < 4))
        {
            return None;
        }
        Some(Self {
            pdi: path.join(entry["pdi"].as_str()?),
            instructions: path.join(entry["insts"].as_str()?),
            rmsnorm,
            swiglu,
            columns: u32::try_from(entry["columns"].as_u64()?).ok()?,
            array_columns,
            weights,
        })
    }
}

const SCRATCH_STATUS_TRAILER_BYTES: usize = 64;
const DEFAULT_MIN_MODEL_ELEMS: u64 = 1_000_000_000;
const LEGACY_MIN_MODEL_ELEMS: u64 = 2_500_000_000;
static NEXT_SCRATCH_ID: AtomicU64 = AtomicU64::new(1);

struct ActiveKernel {
    fixed_shape: Option<Shape>,
    array_columns: u32,
    kernel: GemmKernel,
    scratch: SharedBo,
    scratch_id: u64,
}

struct Runtime {
    artifacts: HashMap<Shape, Artifact>,
    universal: Option<Artifact>,
    shape_policy: ShapePolicy,
    max_scratch: usize,
    active: Option<ActiveKernel>,
    heap: Option<Arc<GemmHeap>>,
    imports: BoWindowManager<Arc<XdnaDevice>>,
    flushed_weights: HashSet<SlabKey>,
    activation_mapping: Option<(SlabKey, MmapRegion)>,
    device: Arc<XdnaDevice>,
    cache: SharedCacheFlush,
    activation_format: ActivationFormat,
    profile_prefill: bool,
    trace: bool,
    trace_prime_peak: u64,
    watchdog: Watchdog,
    queue_depth: usize,
    failed: bool,
}

#[derive(Default)]
struct CatalogSlot {
    runtime: Option<Runtime>,
    path: Option<PathBuf>,
    leases: usize,
}

static NATIVE: Mutex<CatalogSlot> = Mutex::new(CatalogSlot {
    runtime: None,
    path: None,
    leases: 0,
});

struct ActiveRuntime(MutexGuard<'static, CatalogSlot>);

impl std::ops::Deref for ActiveRuntime {
    type Target = Runtime;

    fn deref(&self) -> &Self::Target {
        self.0.runtime.as_ref().unwrap()
    }
}

impl std::ops::DerefMut for ActiveRuntime {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.0.runtime.as_mut().unwrap()
    }
}

fn runtime() -> Option<ActiveRuntime> {
    let slot = NATIVE.lock().ok()?;
    slot.runtime.is_some().then_some(ActiveRuntime(slot))
}

// Q8 passed the measured promotion gate. Q2 needs explicit opt-in.
const PROMOTE_Q2: bool = false;
const PROMOTE_Q8: bool = true;

fn choose_catalog(histogram: [u64; 5], moe: bool, q2: bool, q8: bool) -> Option<ArrayWeights> {
    if moe {
        return None;
    }
    let [q4_k, q8_count, q2_count, other, q4_0] = histogram;
    let q4_total = q4_k.saturating_add(q4_0);
    if q8 && q8_count > q4_total.max(q2_count).max(other) {
        Some(ArrayWeights::Bfp16)
    } else if q2 && q2_count > q4_total.max(q8_count).max(other) {
        Some(ArrayWeights::Q2)
    } else if q4_k > q4_0 {
        Some(ArrayWeights::Q4V3)
    } else {
        Some(ArrayWeights::Q4)
    }
}

fn preferred_catalog_names(mode: ArrayWeights) -> &'static [(&'static str, ArrayWeights)] {
    match mode {
        ArrayWeights::Bfp16 => &[
            ("bfp16-4x8-v4-m512", ArrayWeights::Bfp16),
            ("bfp16-4x8", ArrayWeights::Bfp16),
        ],
        ArrayWeights::Q2 => &[("q2-4x8", ArrayWeights::Q2)],
        ArrayWeights::Q4V3 => &[
            ("q4v3-4x8-v4-m512", ArrayWeights::Q4V3),
            ("q4-4x8-v4-m512", ArrayWeights::Q4),
        ],
        ArrayWeights::Q4 => &[("q4-4x8-v4-m512", ArrayWeights::Q4)],
        _ => &[],
    }
}

fn begin_catalog_inner(histogram: [u64; 5]) -> bool {
    let selection = std::env::var_os("GGML_XDNA_KERNEL_DIR").unwrap_or_else(|| "auto".into());
    if selection.is_empty() {
        return false;
    }
    let Ok(mut slot) = NATIVE.lock() else {
        return false;
    };
    let auto = selection == "auto";
    let candidates = xdna_driver::catalog::candidates(&selection);
    let mut preferred = Vec::new();
    if auto {
        let q2 = std::env::var("GGML_XDNA_Q2").map_or(PROMOTE_Q2, |value| value == "1");
        let q8 = std::env::var("GGML_XDNA_BFP16_QUANTS").map_or(PROMOTE_Q8, |value| {
            value.split(',').any(|quant| quant == "q8_0")
        });
        let mode = choose_catalog(histogram, false, q2, q8).unwrap();
        for &(name, w_mode) in preferred_catalog_names(mode) {
            for path in &candidates {
                let candidate = if path.ends_with("kernels") {
                    path.join(name)
                } else if let Some(root) = path.parent() {
                    root.join(name)
                } else {
                    continue;
                };
                if candidate.join("catalog.json").is_file()
                    && !preferred.iter().any(|(p, _)| p == &candidate)
                {
                    preferred.push((candidate, w_mode));
                }
            }
        }
    }
    let fallback = candidates.into_iter().map(|path| (path, ArrayWeights::Q4));
    for (path, weights) in preferred.into_iter().chain(fallback) {
        if !path.join("catalog.json").is_file() {
            continue;
        }
        if slot.path.as_ref() == Some(&path) {
            slot.leases += 1;
            return true;
        }
        if slot.leases != 0 {
            continue;
        }
        let Some(runtime) = Runtime::new(path.clone(), auto) else {
            continue;
        };
        if auto
            && (!matches!(
                runtime.activation_format,
                ActivationFormat::Bfp16 | ActivationFormat::Bfp16RowSlice
            ) || runtime.array_weights() != weights)
        {
            continue;
        }
        eprintln!("[ggml-xdna] kernel catalog: {}", path.display());
        slot.runtime = Some(runtime);
        slot.path = Some(path);
        slot.leases = 1;
        return true;
    }
    false
}

/// Hold the chosen catalog during allocation. Each native weight slab holds its
/// own lease, so another model cannot switch the runtime while those slabs exist.
pub unsafe extern "C" fn begin_catalog(histogram: *const u64) -> bool {
    if histogram.is_null() {
        return false;
    }
    let h = histogram.cast::<[u64; 4]>().read();
    begin_catalog_inner([h[0], h[1], h[2], h[3], 0])
}

/// Variant of `begin_catalog` accepting a length-checked histogram slice:
/// `[q4_k, q8_0, q2_k, other, q4_0]`. A 4-element slice defaults `q4_0` to 0.
pub unsafe extern "C" fn begin_catalog_v2(histogram: *const u64, len: usize) -> bool {
    if histogram.is_null() || len < 4 {
        return false;
    }
    let s = std::slice::from_raw_parts(histogram, len);
    begin_catalog_inner([s[0], s[1], s[2], s[3], s.get(4).copied().unwrap_or(0)])
}

pub extern "C" fn retain_catalog() {
    if let Ok(mut slot) = NATIVE.lock() {
        slot.leases += 1;
    }
}

pub extern "C" fn release_catalog() {
    if let Ok(mut slot) = NATIVE.lock() {
        slot.leases = slot.leases.saturating_sub(1);
    }
}

/// Export storage with page-backed mappings for amdxdna's SVA path. Vulkan
/// takes ownership of the fd; the allocator does not keep a mapped BO.
pub extern "C" fn allocate_shared(size: u64) -> c_int {
    static ALLOCATOR: OnceLock<Option<XdnaDevice>> = OnceLock::new();
    if size == 0 || !NATIVE.lock().is_ok_and(|slot| slot.leases != 0) {
        return -1;
    }
    let Some(allocator) = ALLOCATOR.get_or_init(|| XdnaDevice::open_default().ok()) else {
        return -1;
    };
    let Ok(handle) = allocator.create_bo(size, drm::AMDXDNA_BO_SHARE) else {
        return -1;
    };
    let result = allocator.prime_handle_to_fd(handle, drm::DRM_CLOEXEC | drm::DRM_RDWR);
    if allocator.gem_close(handle).is_err() {
        return -1;
    }
    result.map_or(-1, |fd| fd.into_raw_fd())
}

pub extern "C" fn release_shared(fd: c_int, bytes: u64) {
    let Some(mut runtime) = runtime() else { return };
    let Ok(key) = SlabKey::from_fd(fd, bytes) else {
        return;
    };
    runtime.flushed_weights.remove(&key);
    if runtime
        .activation_mapping
        .as_ref()
        .is_some_and(|(mapped, _)| *mapped == key)
    {
        runtime.activation_mapping = None;
    }
    if let Err(err) = runtime.imports.evict_key(&key) {
        eprintln!("[ggml-xdna] WARN: releasing shared NPU allocation: {err}");
    }
}

impl Runtime {
    fn array_weights(&self) -> ArrayWeights {
        self.universal
            .as_ref()
            .map_or(ArrayWeights::Q4, |a| a.weights)
    }

    fn new(path: PathBuf, auto: bool) -> Option<Self> {
        let cache = SharedCacheFlush::detect()?;
        let device = Arc::clone(global_state().device.as_ref()?);
        let manifest = std::fs::read(path.join("catalog.json")).ok()?;
        let catalog: serde_json::Value = serde_json::from_slice(&manifest).ok()?;
        if catalog["abi_version"].as_u64()? != u64::from(Q4_XDNA2_TILE_VERSION)
            || catalog["tile_bytes"].as_u64()? != Q4_XDNA2_TILE_BYTES as u64
        {
            return None;
        }
        let activation_format = match (
            u32::try_from(catalog["activation_tile_version"].as_u64()?).ok()?,
            catalog["compute_mode"].as_str(),
        ) {
            (Q4_XDNA2_ACTIVATION_TILE_VERSION, None | Some("int8")) => ActivationFormat::Q8_1,
            (Q4_XDNA2_ACTIVATION_FP_VERSION, Some("bfp16")) => ActivationFormat::Bfp16,
            (Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION, Some("bfp16"))
                if catalog["activation_slices"].as_u64()
                    == Some(Q4_XDNA2_ACTIVATION_ROW_SLICES as u64) =>
            {
                ActivationFormat::Bfp16RowSlice
            }
            (Q4_XDNA2_ACTIVATION_FP_VERSION, Some("bf16")) => ActivationFormat::Bf16,
            _ => return None,
        };
        if catalog["activation_tile_bytes"].as_u64()? != activation_format.slice_bytes() as u64 {
            return None;
        }
        let universal = if let Some(entry) = catalog.get("runtime_gemm") {
            if entry["version"].as_u64()? != u64::from(Q4_XDNA2_GEMM_RUNTIME_VERSION) {
                return None;
            }
            Some(Artifact::from_manifest(&path, entry)?)
        } else {
            None
        };
        if universal.as_ref().is_some_and(|artifact| {
            (auto && artifact.weights == ArrayWeights::Unified)
                || (artifact.weights != ArrayWeights::Q4
                    && !matches!(
                        activation_format,
                        ActivationFormat::Bfp16 | ActivationFormat::Bfp16RowSlice
                    ))
        }) {
            return None;
        }
        if activation_format != ActivationFormat::Q8_1
            && !universal
                .as_ref()
                .is_some_and(|artifact| artifact.array_columns > 1)
        {
            return None;
        }
        let mut shape_policy = ShapePolicy {
            entries: HashSet::new(),
            bounds: None,
            strict_allowlist: std::env::var_os("GGML_XDNA_STRICT_ALLOWLIST")
                .is_some_and(|v| v == "1"),
            min_weight_elems: std::env::var("GGML_XDNA_MIN_WEIGHT_ELEMS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_MIN_WEIGHT_ELEMS),
        };
        let defaults: serde_json::Value;
        let policy_manifest = match catalog.get("shape_policy") {
            Some(policy) if policy == "parametric" => Some(&catalog),
            Some(_) => return None,
            None if (auto
                || universal
                    .as_ref()
                    .is_some_and(|artifact| artifact.weights != ArrayWeights::Q4))
                && activation_format == ActivationFormat::Bfp16
                && catalog["runtime_gemm"]["array_columns"] == 8
                && catalog["runtime_gemm"]["token_tiles"] == 4 =>
            {
                // Older kernel builders emit the same runtime template with a static list.
                defaults = serde_json::from_str(DEFAULT_SHAPE_POLICY).ok()?;
                Some(&defaults)
            }
            None => None,
        };
        let mut artifacts = HashMap::new();
        let mut max_scratch = 0usize;
        if let Some(manifest) = policy_manifest {
            let artifact = universal.as_ref()?;
            let instructions = std::fs::read(&artifact.instructions).ok()?;
            let (_, max_dma_ops) = array_transaction_limits_for_weights(
                &instructions,
                artifact.array_columns,
                activation_format,
                artifact.weights,
            )
            .ok()?;
            let bounds = ParametricShapes::from_bounds(
                &manifest["shape_bounds"],
                activation_format,
                artifact.array_columns,
                max_dma_ops,
            )?;
            max_scratch = RuntimeGemmShape::for_format(
                bounds.max_k,
                bounds.max_n,
                artifact.array_columns,
                activation_format,
            )?
            .activation_bo_bytes();
            shape_policy.bounds = Some(bounds);
        }
        if universal
            .as_ref()
            .is_some_and(|artifact| artifact.rmsnorm.is_some())
        {
            max_scratch = RMS_ROW_BYTES + scratch_bytes(Q4_XDNA2_RMS_WIDTH)?;
        }
        let entries = match catalog.get("entries") {
            Some(entries) => Some(entries.as_object()?),
            None if shape_policy.bounds.is_some() => None,
            None => return None,
        };
        for entry in entries.into_iter().flat_map(|entries| entries.values()) {
            let shape = Shape {
                k: usize::try_from(entry["k"].as_u64()?).ok()?,
                n: usize::try_from(entry["n"].as_u64()?).ok()?,
            };
            if shape.k == 0
                || !shape.k.is_multiple_of(Q4_XDNA2_TILE_K)
                || shape.n == 0
                || !shape.n.is_multiple_of(Q4_XDNA2_TILE_N)
            {
                return None;
            }
            let bytes = if let Some(artifact) = &universal {
                RuntimeGemmShape::for_format(
                    shape.k,
                    shape.n,
                    artifact.array_columns,
                    activation_format,
                )?
                .activation_bo_bytes()
            } else {
                let artifact = Artifact::from_manifest(&path, entry)?;
                if artifact.array_columns != 1 {
                    return None;
                }
                artifacts.insert(shape, artifact);
                scratch_bytes(shape.k)?
            };
            max_scratch = max_scratch.max(bytes);
            shape_policy.entries.insert(shape);
        }
        if universal.is_some() {
            max_scratch = max_scratch
                .saturating_mul(MAX_RUNTIME_GEMM_BLOCKS)
                .min(MAX_BATCH_SCRATCH_BYTES)
                .max(max_scratch);
        }
        let cap = BoWindowManager::from_env(Arc::clone(&device))
            .stats()
            .max_bo_bytes;
        // Scratch, the device heap and the command page are outside the PRIME LRU.
        let reserve = (xdna_driver::gemm::HEAP_BYTES as u64)
            .checked_add(max_scratch as u64)?
            .checked_add(8192)?;
        let imports = BoWindowManager::new(Arc::clone(&device), cap.checked_sub(reserve)?);
        (shape_policy.bounds.is_some() || !shape_policy.entries.is_empty()).then_some(Self {
            artifacts,
            universal,
            shape_policy,
            max_scratch,
            active: None,
            heap: None,
            imports,
            flushed_weights: HashSet::new(),
            activation_mapping: None,
            device,
            cache,
            activation_format,
            profile_prefill: std::env::var_os("GGML_XDNA_PROFILE_PREFILL").is_some(),
            trace: std::env::var_os("GGML_XDNA_TRACE").is_some(),
            trace_prime_peak: 0,
            watchdog: Watchdog::from_env(),
            queue_depth: std::env::var("GGML_XDNA_QUEUE_DEPTH")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|d| d.clamp(1, 2))
                .unwrap_or(2),
            failed: false,
        })
    }

    fn load(&mut self, shape: Shape) -> Result<(), Box<dyn std::error::Error>> {
        let fixed_shape = self.universal.is_none().then_some(shape);
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.fixed_shape == fixed_shape)
        {
            return Ok(());
        }
        self.active = None;
        let artifact = self
            .universal
            .as_ref()
            .unwrap_or_else(|| &self.artifacts[&shape]);
        let pdi = std::fs::read(&artifact.pdi)?;
        let instructions = std::fs::read(&artifact.instructions)?;
        let rmsnorm = artifact.rmsnorm.as_ref().map(std::fs::read).transpose()?;
        let swiglu = artifact.swiglu.as_ref().map(std::fs::read).transpose()?;
        let heap = match &mut self.heap {
            Some(heap) => heap,
            slot @ None => slot.insert(Arc::new(GemmHeap::new(&self.device)?)),
        };
        let (mut kernel, scratch_extent) = if artifact.weights != ArrayWeights::Q4 {
            (
                GemmKernel::with_specialized_array_heap_for_format(
                    Arc::clone(heap),
                    &pdi,
                    &instructions,
                    self.activation_format,
                    artifact.weights,
                )?,
                self.max_scratch,
            )
        } else if artifact.array_columns > 1 {
            (
                GemmKernel::with_array_heap_for_format(
                    Arc::clone(heap),
                    artifact.columns,
                    artifact.array_columns,
                    &pdi,
                    &instructions,
                    self.activation_format,
                )?,
                self.max_scratch,
            )
        } else if self.universal.is_some() {
            (
                GemmKernel::with_runtime_heap(
                    Arc::clone(heap),
                    artifact.columns,
                    &pdi,
                    &instructions,
                    rmsnorm.as_deref(),
                    swiglu.as_deref(),
                )?,
                self.max_scratch,
            )
        } else {
            (
                GemmKernel::with_heap(
                    Arc::clone(heap),
                    shape.k,
                    shape.n,
                    artifact.columns,
                    &pdi,
                    &instructions,
                )?,
                scratch_bytes(shape.k).ok_or(XdnaError::InvalidKernel("scratch extent"))?,
            )
        };
        kernel.profile_dispatches(self.profile_prefill);
        let scratch = SharedBo::new(&self.device, scratch_extent + SCRATCH_STATUS_TRAILER_BYTES)?;
        let scratch_id = NEXT_SCRATCH_ID.fetch_add(1, Ordering::Relaxed);
        self.active = Some(ActiveKernel {
            fixed_shape,
            array_columns: artifact.array_columns,
            kernel,
            scratch,
            scratch_id,
        });
        Ok(())
    }

    fn import_slabs(
        &mut self,
        slabs: HashMap<SlabKey, TensorBuffer>,
    ) -> xdna_driver::Result<Option<HashMap<SlabKey, MappedBo>>> {
        let bytes = slabs
            .values()
            .fold(0u64, |sum, slab| sum.saturating_add(slab.slab_bytes));
        if bytes > self.imports.stats().max_bo_bytes {
            return Ok(None);
        }
        let mut imported = HashMap::with_capacity(slabs.len());
        for (key, slab) in slabs {
            imported.insert(
                key,
                self.imports.acquire_mapped(key, slab.fd, slab.slab_bytes)?,
            );
        }
        Ok(Some(imported))
    }

    fn trace_prime_peak(&mut self) {
        if !self.trace {
            return;
        }
        let stats = self.imports.stats();
        if stats.mapped_bytes > self.trace_prime_peak {
            self.trace_prime_peak = stats.mapped_bytes;
            eprintln!(
                "[ggml-xdna] PRIME window: {} of {} bytes mapped",
                stats.mapped_bytes, stats.max_bo_bytes
            );
        }
    }

    unsafe fn flush_weights_once(
        &mut self,
        key: SlabKey,
        weight: TensorBuffer,
        timing: &mut Option<PrefillTiming>,
    ) -> xdna_driver::Result<()> {
        if !weight.flushed_at_repack && !self.flushed_weights.contains(&key) {
            let map = self
                .imports
                .mapping(key)
                .ok_or(XdnaError::InvalidKernel("missing weight mapping"))?;
            time_phase(timing.as_mut().map(|t| &mut t.first_weight_flush), || {
                self.cache.flush_shared(map, 0, map.len())
            })?;
            // Re-importing a live Vulkan slab does not write its weights.
            // Only the allocation's release callback removes this entry.
            self.flushed_weights.insert(key);
        }
        Ok(())
    }

    unsafe fn run_swiglu(
        &mut self,
        gate: &Operation,
        up: &Operation,
        down: &Operation,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let mut timing = self.profile_prefill.then(PrefillTiming::new);
        let a = gate.a;
        let c = down.c;
        let a_key = a.key()?;
        let (gate_key, up_key, down_key, c_key) =
            (gate.w.key()?, up.w.key()?, down.w.key()?, c.key()?);
        if [gate_key, up_key, down_key].contains(&c_key) || (a_key == c_key && a.overlaps(c)) {
            if self.trace {
                eprintln!("[ggml-xdna] using separate projections: SwiGLU output aliases an input");
            }
            return Ok(false);
        }
        let weights = [(gate_key, gate.w), (up_key, up.w), (down_key, down.w)];
        let Some(imported) =
            self.import_slabs(weights.into_iter().chain([(c_key, c)]).collect())?
        else {
            return Ok(false);
        };
        if let Some(t) = timing.as_mut() {
            t.binding += t.start.elapsed();
        }
        if self.trace {
            time_phase(timing.as_mut().map(|t| &mut t.trace), || {
                self.trace_prime_peak()
            });
        }
        self.load(gate.shape)?;
        for (key, weight) in weights {
            self.flush_weights_once(key, weight, &mut timing)?;
        }
        let (a_map, c_map, c_bo, gate_binding, up_binding, down_binding) =
            time_phase(timing.as_mut().map(|t| &mut t.binding), || {
                let a_map = a.host_mapping(a_key, &self.imports, &mut self.activation_mapping)?;
                let c_map = self
                    .imports
                    .mapping(c_key)
                    .ok_or(XdnaError::InvalidKernel("missing SwiGLU output mapping"))?;
                Ok::<_, XdnaError>((
                    a_map,
                    c_map,
                    imported[&c_key],
                    gate.w.binding(imported[&gate_key]),
                    up.w.binding(imported[&up_key]),
                    down.w.binding(imported[&down_key]),
                ))
            })?;
        time_flush(&mut timing, || {
            self.cache.flush_shared(a_map, a.offset, a.bytes)
        })?;
        let inputs = std::slice::from_raw_parts(
            a_map.as_ptr().add(a.offset).cast::<f32>(),
            gate.tokens * gate.shape.k,
        );
        let active = self.active.as_mut().unwrap();
        let tile_count = gate.shape.k / Q4_XDNA2_TILE_K;
        let output_bytes = Q4_XDNA2_TILE_M * down.shape.n * std::mem::size_of::<f32>();
        for (block, rows) in inputs
            .chunks_exact(Q4_XDNA2_TILE_M * gate.shape.k)
            .enumerate()
        {
            let scratch = std::slice::from_raw_parts_mut(
                active
                    .scratch
                    .as_bytes_mut()
                    .as_mut_ptr()
                    .cast::<Q4Xdna2ActivationTile>(),
                tile_count,
            );
            time_phase(timing.as_mut().map(|t| &mut t.packing), || {
                pack_activations_q8_1(rows, gate.shape.k, scratch)
            });
            time_phase(timing.as_mut().map(|t| &mut t.scratch_sync), || {
                active
                    .scratch
                    .sync_prefix_to_device(tile_count * Q4_XDNA2_ACTIVATION_TILE_BYTES)
            })?;
            let offset = c.offset + block * output_bytes;
            time_flush(&mut timing, || {
                self.cache.flush_shared(c_map, offset, output_bytes)
            })?;
            active.kernel.dispatch_swiglu(
                active.scratch.binding(),
                gate_binding,
                (c_bo.handle, c_bo.xdna_addr + offset as u64, output_bytes),
                up_binding,
                down_binding,
            )?;
            time_flush(&mut timing, || {
                self.cache.flush_shared(c_map, offset, output_bytes)
            })?;
            let outputs = std::slice::from_raw_parts(
                c_map.as_ptr().add(offset).cast::<f32>(),
                Q4_XDNA2_TILE_M * down.shape.n,
            );
            if !time_phase(timing.as_mut().map(|t| &mut t.watchdog), || {
                self.watchdog
                    .verify(outputs, Q4_XDNA2_TILE_M, down.shape.n, down.shape.n)
            }) {
                return Err(XdnaError::InvalidKernel("SwiGLU NaN/Inf watchdog triggered").into());
            }
        }
        if self.trace {
            time_phase(timing.as_mut().map(|t| &mut t.trace), || {
                eprintln!(
                    "[ggml-xdna] native MemTile SwiGLU M={} D={} H={}; {} dispatches",
                    gate.tokens,
                    gate.shape.k,
                    gate.shape.n,
                    gate.tokens / Q4_XDNA2_TILE_M
                );
            });
        }
        if let Some(t) = timing {
            t.report(&mut active.kernel);
        }
        Ok(true)
    }

    unsafe fn run(
        &mut self,
        ops: &[Operation],
        rms: Option<RmsInput>,
        prepacked: bool,
        gpu_watchdog: bool,
    ) -> Result<bool, Box<dyn std::error::Error>> {
        let mut timing = self.profile_prefill.then(PrefillTiming::new);
        let first = &ops[0];
        let Operation {
            shape: Shape { k, .. },
            tokens,
            a,
            ..
        } = *first;
        let a = rms.map_or(a, |input| input.raw);
        let activation_key = a.key()?;
        let mut slabs = HashMap::new();
        let gamma_key = if let Some(rms) = rms {
            let gamma = rms.gamma.key()?;
            slabs.insert(activation_key, rms.raw);
            slabs.insert(gamma, rms.gamma);
            Some(gamma)
        } else {
            None
        };
        let mut bindings = Vec::with_capacity(ops.len());
        for op in ops {
            let (weight, output) = (op.w.key()?, op.c.key()?);
            if weight == output
                || (output == activation_key && op.c.overlaps(a))
                || rms.is_some_and(|input| Some(output) == gamma_key && op.c.overlaps(input.gamma))
            {
                return Ok(false);
            }
            for (prev, &(prev_weight, prev_output)) in ops.iter().zip(&bindings) {
                if weight == prev_output
                    || output == prev_weight
                    || (output == prev_output && op.c.overlaps(prev.c))
                {
                    return Ok(false);
                }
            }
            slabs.insert(weight, op.w);
            slabs.insert(output, op.c);
            bindings.push((weight, output));
        }
        let Some(imported) = self.import_slabs(slabs)? else {
            return Ok(false);
        };
        if let Some(t) = timing.as_mut() {
            t.binding += t.start.elapsed();
        }
        if self.trace {
            time_phase(timing.as_mut().map(|t| &mut t.trace), || {
                self.trace_prime_peak()
            });
        }
        self.load(first.shape)?;
        for (&(key, _), op) in bindings.iter().zip(ops) {
            self.flush_weights_once(key, op.w, &mut timing)?;
        }
        let host_map = if prepacked {
            None
        } else if let Some(gamma) = gamma_key {
            for (key, buffer) in [(activation_key, a), (gamma, rms.unwrap().gamma)] {
                let map = self
                    .imports
                    .mapping(key)
                    .ok_or(XdnaError::InvalidKernel("missing RMSNorm mapping"))?;
                time_flush(&mut timing, || {
                    self.cache.flush_shared(map, buffer.offset, buffer.bytes)
                })?;
            }
            None
        } else {
            let map = time_phase(timing.as_mut().map(|t| &mut t.binding), || {
                a.host_mapping(activation_key, &self.imports, &mut self.activation_mapping)
            })?;
            time_flush(&mut timing, || {
                self.cache.flush_shared(map, a.offset, a.bytes)
            })?;
            Some(map)
        };
        let active = self.active.as_mut().unwrap();
        let runtime = active.fixed_shape.is_none();
        let row_sliced = self.activation_format.slices() > 1;
        let activation_tile_bytes = self.activation_format.tile_bytes();
        let slice_bytes = self.activation_format.slice_bytes();
        let usable_scratch = active
            .scratch
            .binding()
            .2
            .saturating_sub(SCRATCH_STATUS_TRAILER_BYTES);
        let status_offset = usable_scratch;
        let a_offset = if rms.is_some() {
            RMS_ROW_BYTES
        } else if runtime {
            slice_bytes
        } else {
            0
        };
        let activation_bytes = (k / Q4_XDNA2_TILE_K)
            .checked_mul(activation_tile_bytes)
            .ok_or(XdnaError::InvalidKernel("scratch extent"))?;
        let scratch_extent = activation_bytes + a_offset;
        let control_offset = a_offset.saturating_sub(slice_bytes);
        let total_blocks = tokens / Q4_XDNA2_TILE_M;
        let token_tiles = active.kernel.token_tiles_per_block();
        let group_stride = if row_sliced {
            slice_bytes + activation_bytes * token_tiles
        } else {
            scratch_extent * token_tiles
        };
        let plane_stride_bytes = (activation_bytes / self.activation_format.slices()) * token_tiles;
        let batch_blocks = if runtime && rms.is_none() {
            if row_sliced {
                ((usable_scratch / group_stride) * token_tiles)
                    .min(MAX_RUNTIME_GEMM_BLOCKS)
                    .max(token_tiles)
            } else {
                (usable_scratch / scratch_extent).min(MAX_RUNTIME_GEMM_BLOCKS)
            }
        } else {
            1
        };
        if prepacked {
            if !runtime || rms.is_some() || total_blocks > batch_blocks {
                return Ok(false);
            }
            let scratch = active.scratch.as_bytes();
            let lines = self
                .cache
                .lines(scratch.len(), status_offset, 4)
                .ok_or(XdnaError::InvalidKernel("GPU pack status flush range"))?;
            self.cache.flush_lines(scratch.as_ptr(), lines);
            let status = u32::from_le_bytes(
                scratch[status_offset..status_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            if status != 0 {
                return Ok(false);
            }
        }
        let overlap_outputs = runtime
            && rms.is_none()
            && !gpu_watchdog
            && ops.len() > 1
            && ops.iter().all(|op| {
                op.c.offset % self.cache.line_bytes == 0 && op.c.bytes % self.cache.line_bytes == 0
            });
        let verify_output = |(map, offset, bytes, n): (&MmapRegion, usize, usize, usize),
                             timing: &mut Option<PrefillTiming>| {
            time_flush(timing, || self.cache.flush_shared(map, offset, bytes))?;
            let values = std::slice::from_raw_parts(
                map.as_ptr().add(offset).cast::<f32>(),
                bytes / std::mem::size_of::<f32>(),
            );
            if !time_phase(timing.as_mut().map(|t| &mut t.watchdog), || {
                self.watchdog.verify(values, values.len() / n, n, n)
            }) {
                return Err(XdnaError::InvalidKernel(
                    "prefill NaN/Inf watchdog triggered",
                ));
            }
            Ok(())
        };
        let mut pack_hits = 0;
        for block in (0..total_blocks).step_by(batch_blocks) {
            let blocks = (total_blocks - block).min(batch_blocks);
            if prepacked {
                // Activations are already packed in active.scratch by Vulkan pack_bfp16_xdna2.
            } else if let Some(rms) = rms {
                let raw = imported[&activation_key];
                let gamma = imported[&gamma_key.unwrap()];
                let block_bytes = Q4_XDNA2_TILE_M * RMS_ROW_BYTES;
                let src_offset = a.offset + block * block_bytes;
                active.scratch.as_bytes_mut()[..4].copy_from_slice(&rms.epsilon.to_ne_bytes());
                time_phase(timing.as_mut().map(|t| &mut t.scratch_sync), || {
                    active.scratch.sync_prefix_to_device(scratch_extent)
                })?;
                active.kernel.dispatch_rmsnorm(
                    (raw.handle, raw.xdna_addr + src_offset as u64, block_bytes),
                    (
                        gamma.handle,
                        gamma.xdna_addr + rms.gamma.offset as u64,
                        rms.gamma.bytes,
                    ),
                    active.scratch.binding(),
                )?;
            } else {
                let pack_start = timing.as_ref().map(|_| Instant::now());
                let block_values = Q4_XDNA2_TILE_M * k;
                let a_ptr = host_map.as_ref().unwrap().as_ptr().add(a.offset);
                for (group_idx, local) in (0..blocks).step_by(token_tiles).enumerate() {
                    let tiles = (blocks - local).min(token_tiles);
                    let start = (block + local) * block_values;
                    let group_base = group_idx * group_stride;
                    let offset = group_base + a_offset;
                    let payload_len = if row_sliced {
                        4 * plane_stride_bytes
                    } else {
                        tiles * activation_bytes
                    };
                    let scratch = &mut active.scratch.as_bytes_mut()[offset..offset + payload_len];
                    if first.activation_f16 {
                        let rows = std::slice::from_raw_parts(
                            a_ptr.cast::<half::f16>().add(start),
                            tiles * block_values,
                        );
                        let ok = if row_sliced {
                            pack_activations_fp_row_sliced(rows, k, scratch, plane_stride_bytes)
                        } else {
                            pack_activations_fp(rows, k, scratch, self.activation_format)
                        };
                        if !ok {
                            return Err(XdnaError::InvalidKernel(
                                "nonfinite floating-point activation",
                            )
                            .into());
                        }
                        continue;
                    }
                    let rows = std::slice::from_raw_parts(
                        a_ptr.cast::<f32>().add(start),
                        tiles * block_values,
                    );
                    if self.activation_format == ActivationFormat::Q8_1 {
                        let tiles = std::slice::from_raw_parts_mut(
                            scratch.as_mut_ptr().cast::<Q4Xdna2ActivationTile>(),
                            k / Q4_XDNA2_TILE_K,
                        );
                        pack_activations_q8_1(rows, k, tiles);
                    } else {
                        let ok = if row_sliced {
                            pack_activations_fp_row_sliced(rows, k, scratch, plane_stride_bytes)
                        } else {
                            pack_activations_fp(rows, k, scratch, self.activation_format)
                        };
                        if !ok {
                            return Err(XdnaError::InvalidKernel(
                                "nonfinite floating-point activation",
                            )
                            .into());
                        }
                    }
                }
                if let Some((timing, start)) = timing.as_mut().zip(pack_start) {
                    timing.packing += start.elapsed();
                }
                if !runtime {
                    time_phase(timing.as_mut().map(|t| &mut t.scratch_sync), || {
                        active.scratch.sync_to_device()
                    })?;
                }
            }
            // Scratch belongs to this block of this call. No graph writes or
            // other microbatches can intervene between these projections.
            let mut packed = None;
            let mut pending_output = None;
            let mut op_idx = 0usize;
            while op_idx < ops.len() {
                let op = &ops[op_idx];
                let (weight, output) = bindings[op_idx];
                let bind_start = timing.as_ref().map(|_| Instant::now());
                let n = op.shape.n;
                let c_map = self
                    .imports
                    .mapping(output)
                    .ok_or(XdnaError::InvalidKernel("missing output mapping"))?;
                let w_bo = imported[&weight];
                let c_bo = imported[&output];
                let block_bytes = Q4_XDNA2_TILE_M * n * std::mem::size_of::<f32>();
                let out_bytes = blocks * block_bytes;
                let c_offset = op.c.offset + block * block_bytes;
                let (a_handle, a_addr, _) = active.scratch.binding();
                let a_binding = (
                    a_handle,
                    a_addr + control_offset as u64,
                    usable_scratch - control_offset,
                );
                let w_binding = (w_bo.handle, w_bo.xdna_addr + op.w.offset as u64, op.w.bytes);
                let c_binding = (c_bo.handle, c_bo.xdna_addr + c_offset as u64, out_bytes);
                if let Some((t, start)) = timing.as_mut().zip(bind_start) {
                    t.binding += start.elapsed();
                }
                if !gpu_watchdog {
                    time_flush(&mut timing, || {
                        self.cache.flush_shared(c_map, c_offset, out_bytes)
                    })?;
                }
                if runtime {
                    let shape = match op.weights {
                        WeightLayout::Bfp16 => RuntimeGemmShape::for_bfp16_weights_with_format(
                            k,
                            n,
                            self.activation_format,
                        ),
                        WeightLayout::Q2 => RuntimeGemmShape::for_q2_weights(k, n),
                        WeightLayout::Q4V3 => RuntimeGemmShape::for_q4v3_weights_with_format(
                            k,
                            n,
                            self.activation_format,
                        ),
                        WeightLayout::Q4 => RuntimeGemmShape::for_format(
                            k,
                            n,
                            active.array_columns,
                            self.activation_format,
                        ),
                    }
                    .ok_or(XdnaError::InvalidKernel("GEMM shape"))?;
                    let reused = PackedActivation::lookup(packed, op.activation);
                    pack_hits += usize::from(reused.is_some());
                    if reused.is_none_or(|last| {
                        last.control_n != n || last.control_weights != op.weights
                    }) {
                        for (group_idx, local) in (0..blocks).step_by(token_tiles).enumerate() {
                            let mut control = shape.control();
                            if rms.is_some() {
                                control.input_layout = Q4_XDNA2_GEMM_ROW_ACTIVATIONS;
                            }
                            control.reserved[0] = ((blocks - local).min(token_tiles) - 1) as u32;
                            active.scratch.as_bytes_mut()
                                [group_idx * group_stride + control_offset..]
                                .as_mut_ptr()
                                .cast::<Q4Xdna2GemmControl>()
                                .write(control);
                        }
                        time_phase(timing.as_mut().map(|t| &mut t.scratch_sync), || {
                            if reused.is_some() || prepacked {
                                // Only shape records changed (or GPU already wrote payload).
                                let scratch = active.scratch.as_bytes();
                                for (group_idx, _) in (0..blocks).step_by(token_tiles).enumerate() {
                                    let offset = group_idx * group_stride + control_offset;
                                    let lines = self
                                        .cache
                                        .lines(
                                            scratch.len(),
                                            offset,
                                            std::mem::size_of::<Q4Xdna2GemmControl>(),
                                        )
                                        .ok_or(XdnaError::InvalidKernel(
                                            "GEMM control cache flush range",
                                        ))?;
                                    self.cache.flush_lines(scratch.as_ptr(), lines);
                                }
                                Ok(())
                            } else {
                                let bytes = if rms.is_none() {
                                    if row_sliced {
                                        blocks.div_ceil(token_tiles) * group_stride
                                    } else {
                                        scratch_extent * blocks
                                    }
                                } else {
                                    a_offset
                                };
                                active.scratch.sync_prefix_to_device(bytes)
                            }
                        })?;
                    }
                    if rms.is_none() {
                        packed = Some(PackedActivation {
                            input: op.activation,
                            control_n: n,
                            control_weights: op.weights,
                        });
                    }
                    // Queue-depth-2 sibling burst when two consecutive projections share the exact
                    // same control header (N and weight layout), e.g., ffn_gate + ffn_up or attn_k + attn_v.
                    if self.queue_depth >= 2
                        && op_idx + 1 < ops.len()
                        && ops[op_idx + 1].shape.n == n
                        && ops[op_idx + 1].weights == op.weights
                    {
                        let op1 = &ops[op_idx + 1];
                        let (weight1, output1) = bindings[op_idx + 1];
                        let c_map1 = self
                            .imports
                            .mapping(output1)
                            .ok_or(XdnaError::InvalidKernel("missing output mapping"))?;
                        let w_bo1 = imported[&weight1];
                        let c_bo1 = imported[&output1];
                        let c_offset1 = op1.c.offset + block * block_bytes;
                        let w_binding1 = (
                            w_bo1.handle,
                            w_bo1.xdna_addr + op1.w.offset as u64,
                            op1.w.bytes,
                        );
                        let c_binding1 =
                            (c_bo1.handle, c_bo1.xdna_addr + c_offset1 as u64, out_bytes);
                        if !gpu_watchdog {
                            time_flush(&mut timing, || {
                                self.cache.flush_shared(c_map1, c_offset1, out_bytes)
                            })?;
                        }
                        type SlotBinding = (u32, u64, usize);
                        type OutputDesc<'a> = (&'a MmapRegion, usize, usize, usize);
                        struct ActiveQd2Burst<'a, 'b, F> {
                            kernel: &'a mut GemmKernel,
                            timing: &'a mut Option<PrefillTiming>,
                            pending_output: &'a mut Option<OutputDesc<'b>>,
                            verify_output: &'a F,
                            gpu_watchdog: bool,
                            shape: &'a RuntimeGemmShape,
                            blocks: usize,
                            a_binding: SlotBinding,
                            slots: [(SlotBinding, SlotBinding); 2],
                            outputs: [OutputDesc<'b>; 2],
                        }
                        impl<'b, F> Qd2Burst for ActiveQd2Burst<'_, 'b, F>
                        where
                            F: Fn(
                                OutputDesc<'b>,
                                &mut Option<PrefillTiming>,
                            ) -> xdna_driver::Result<()>,
                        {
                            fn submit_slot(&mut self, slot: usize) -> xdna_driver::Result<u64> {
                                let (w_binding, c_binding) = self.slots[slot];
                                unsafe {
                                    self.kernel.submit_runtime_batch_slot(
                                        slot,
                                        self.shape,
                                        self.blocks,
                                        self.a_binding,
                                        w_binding,
                                        c_binding,
                                    )
                                }
                            }

                            fn wait_slot(
                                &mut self,
                                slot: usize,
                                seq: u64,
                            ) -> xdna_driver::Result<()> {
                                self.kernel.wait_slot(slot, seq)
                            }

                            fn verify_prev(&mut self) -> xdna_driver::Result<()> {
                                if let Some(previous) = self.pending_output.take() {
                                    let start = self.timing.as_ref().map(|_| Instant::now());
                                    let result = (self.verify_output)(previous, self.timing);
                                    if let Some((t, start)) = self.timing.as_mut().zip(start) {
                                        t.host_overlap += start.elapsed();
                                    }
                                    result
                                } else {
                                    Ok(())
                                }
                            }

                            fn verify_slot(&mut self, slot: usize) -> xdna_driver::Result<()> {
                                if !self.gpu_watchdog {
                                    (self.verify_output)(self.outputs[slot], self.timing)
                                } else {
                                    Ok(())
                                }
                            }
                        }
                        let mut burst = ActiveQd2Burst {
                            kernel: &mut active.kernel,
                            timing: &mut timing,
                            pending_output: &mut pending_output,
                            verify_output: &verify_output,
                            gpu_watchdog,
                            shape: &shape,
                            blocks,
                            a_binding,
                            slots: [(w_binding, c_binding), (w_binding1, c_binding1)],
                            outputs: [
                                (c_map, c_offset, out_bytes, n),
                                (c_map1, c_offset1, out_bytes, n),
                            ],
                        };
                        execute_qd2_burst(&mut burst)?;
                        pack_hits += 1;
                        op_idx += 2;
                        continue;
                    }
                    let mut previous_result = Ok(());
                    active.kernel.dispatch_runtime_batch_with_overlap(
                        &shape,
                        blocks,
                        a_binding,
                        w_binding,
                        c_binding,
                        || {
                            if let Some(previous) = pending_output.take() {
                                let start = timing.as_ref().map(|_| Instant::now());
                                previous_result = verify_output(previous, &mut timing);
                                if let Some((t, start)) = timing.as_mut().zip(start) {
                                    t.host_overlap += start.elapsed();
                                }
                            }
                        },
                    )?;
                    previous_result?;
                } else {
                    active.kernel.dispatch(a_binding, w_binding, c_binding)?;
                }
                if !gpu_watchdog {
                    let output = (c_map, c_offset, out_bytes, n);
                    if overlap_outputs {
                        pending_output = Some(output);
                    } else {
                        verify_output(output, &mut timing)?;
                    }
                }
                op_idx += 1;
            }
            if let Some(output) = pending_output {
                verify_output(output, &mut timing)?;
            }
        }
        let trace_start = timing
            .as_ref()
            .filter(|_| self.trace)
            .map(|_| Instant::now());
        if self.trace {
            for op in ops {
                let n = op.shape.n;
                eprintln!(
                    "[ggml-xdna] NPU prefill M={tokens} K={k} N={n}; {} dispatches; weights={}",
                    total_blocks.div_ceil(batch_blocks),
                    op.weights.name(),
                );
            }
            if rms.is_some() {
                eprintln!(
                    "[ggml-xdna] native RMSNorm + Q8_1 for {} NPU projections",
                    ops.len()
                );
            } else {
                eprintln!(
                    "[ggml-xdna] prefill packs: hits={pack_hits} projections={}",
                    ops.len() * total_blocks.div_ceil(batch_blocks),
                );
            }
        }
        if let Some(mut timing) = timing {
            if let Some(start) = trace_start {
                timing.trace += start.elapsed();
            }
            timing.report(&mut active.kernel);
        }
        Ok(true)
    }
}

trait Qd2Burst {
    fn submit_slot(&mut self, slot: usize) -> xdna_driver::Result<u64>;
    fn wait_slot(&mut self, slot: usize, seq: u64) -> xdna_driver::Result<()>;
    fn verify_prev(&mut self) -> xdna_driver::Result<()>;
    fn verify_slot(&mut self, slot: usize) -> xdna_driver::Result<()>;
}

fn merge_burst_error(first: &mut Option<XdnaError>, next: xdna_driver::Result<()>) {
    if let Err(err) = next {
        if matches!(err, XdnaError::Unquiesced { .. }) || first.is_none() {
            *first = Some(err);
        }
    }
}

fn execute_qd2_burst<B: Qd2Burst>(burst: &mut B) -> xdna_driver::Result<()> {
    let seq0 = burst.submit_slot(0)?;
    let seq1 = match burst.submit_slot(1) {
        Ok(seq1) => seq1,
        Err(submit1_err) => {
            let mut first = Some(submit1_err);
            merge_burst_error(&mut first, burst.wait_slot(0, seq0));
            return Err(first.unwrap());
        }
    };

    let mut first_err = None;
    merge_burst_error(&mut first_err, burst.verify_prev());

    let wait0_res = burst.wait_slot(0, seq0);
    let wait0_ok = wait0_res.is_ok();
    merge_burst_error(&mut first_err, wait0_res);

    if first_err.is_none() && wait0_ok {
        merge_burst_error(&mut first_err, burst.verify_slot(0));
    }

    let wait1_res = burst.wait_slot(1, seq1);
    let wait1_ok = wait1_res.is_ok();
    merge_burst_error(&mut first_err, wait1_res);

    if first_err.is_none() && wait1_ok {
        merge_burst_error(&mut first_err, burst.verify_slot(1));
    }

    match first_err {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

struct PrefillTiming {
    start: Instant,
    packing: Duration,
    flush: Duration,
    first_weight_flush: Duration,
    binding: Duration,
    scratch_sync: Duration,
    watchdog: Duration,
    host_overlap: Duration,
    trace: Duration,
}

impl PrefillTiming {
    fn new() -> Self {
        Self {
            start: Instant::now(),
            packing: Duration::ZERO,
            flush: Duration::ZERO,
            first_weight_flush: Duration::ZERO,
            binding: Duration::ZERO,
            scratch_sync: Duration::ZERO,
            watchdog: Duration::ZERO,
            host_overlap: Duration::ZERO,
            trace: Duration::ZERO,
        }
    }

    fn report(self, kernel: &mut GemmKernel) {
        let dispatch = kernel.take_dispatch_timing().unwrap_or_default();
        eprintln!(
            "[ggml-xdna] prefill timing: packing_ns={} flush_ns={} native_ns={} first_weight_flush_ns={} binding_ns={} scratch_sync_ns={} dma_patch_ns={} instruction_sync_ns={} watchdog_ns={} trace_ns={} host_overlap_ns={}",
            self.packing.as_nanos(),
            (self.flush + self.first_weight_flush).as_nanos(),
            self.start.elapsed().as_nanos(),
            self.first_weight_flush.as_nanos(),
            self.binding.as_nanos(),
            self.scratch_sync.as_nanos(),
            dispatch.dma_patch.as_nanos(),
            dispatch.instruction_sync.as_nanos(),
            self.watchdog.as_nanos(),
            self.trace.as_nanos(),
            self.host_overlap.as_nanos(),
        );
    }
}

fn time_flush<T>(timing: &mut Option<PrefillTiming>, flush: impl FnOnce() -> T) -> T {
    time_phase(timing.as_mut().map(|t| &mut t.flush), flush)
}

fn time_phase<T>(elapsed: Option<&mut Duration>, work: impl FnOnce() -> T) -> T {
    let Some(elapsed) = elapsed else {
        return work();
    };
    let start = Instant::now();
    let result = work();
    *elapsed += start.elapsed();
    result
}

struct SharedCacheFlush {
    line_bytes: usize,
    optimized: bool,
}

impl SharedCacheFlush {
    fn detect() -> Option<Self> {
        let cpu = __cpuid(1);
        let line_bytes = ((cpu.ebx >> 8) & 0xff) as usize * 8;
        if cpu.edx & (1 << 19) == 0 || !line_bytes.is_power_of_two() {
            return None;
        }
        let optimized = __cpuid(0).eax >= 7 && __cpuid_count(7, 0).ebx & (1 << 23) != 0;
        Some(Self {
            line_bytes,
            optimized,
        })
    }

    fn lines(&self, len: usize, offset: usize, bytes: usize) -> Option<std::ops::Range<usize>> {
        let end = offset.checked_add(bytes).filter(|&end| end <= len)?;
        let first = if bytes == 0 {
            offset
        } else {
            offset & !(self.line_bytes - 1)
        };
        Some(first..end)
    }

    /// SYNC_BO does not support these PRIME imports. Flush between producers
    /// and consumers, including only cache lines that intersect the tensor.
    unsafe fn flush_shared(
        &self,
        mapping: &MmapRegion,
        offset: usize,
        bytes: usize,
    ) -> xdna_driver::Result<()> {
        let lines = self
            .lines(mapping.len(), offset, bytes)
            .ok_or(XdnaError::InvalidKernel("shared cache flush range"))?;
        self.flush_lines(mapping.as_ptr(), lines);
        Ok(())
    }

    // The base must be cache-line aligned, and all line starts must be mapped.
    unsafe fn flush_lines(&self, base: *const u8, lines: std::ops::Range<usize>) {
        if self.optimized {
            for line in lines.step_by(self.line_bytes) {
                std::arch::asm!("clflushopt [{address}]", address = in(reg) base.add(line),
                    options(nostack, preserves_flags));
            }
        } else {
            for line in lines.step_by(self.line_bytes) {
                _mm_clflush(base.add(line));
            }
        }
        _mm_mfence();
    }
}

#[cfg(test)]
mod cache_flush_tests {
    use super::SharedCacheFlush;
    use std::time::{Duration, Instant};

    #[test]
    fn flush_bounds() {
        let cache = SharedCacheFlush {
            line_bytes: 64,
            optimized: false,
        };
        let lines = |offset, bytes| {
            cache
                .lines(256, offset, bytes)
                .unwrap()
                .step_by(64)
                .collect::<Vec<_>>()
        };
        assert_eq!(lines(65, 63), [64]);
        assert_eq!(lines(65, 64), [64, 128]);
        assert_eq!(lines(192, 64), [192]);
        assert!(lines(65, 0).is_empty());
        assert!(lines(256, 0).is_empty());
        assert!(cache.lines(256, 255, 2).is_none());
        assert!(cache.lines(256, usize::MAX, 2).is_none());
    }

    #[test]
    #[ignore = "hardware-dependent cache flush bandwidth"]
    fn cache_flush_bandwidth() {
        const BYTES: usize = 16 * 1024 * 1024;
        let mut cache = SharedCacheFlush::detect().expect("CLFLUSH is required");
        let mut storage = vec![0u8; BYTES + cache.line_bytes];
        let offset = storage.as_ptr().align_offset(cache.line_bytes);
        let buffer = &mut storage[offset..offset + BYTES];
        let mut measure = |cache: &SharedCacheFlush| {
            let mut samples = [Duration::ZERO; 9];
            for sample in &mut samples {
                buffer.fill(0x5a);
                let base = std::hint::black_box(buffer.as_ptr());
                let start = Instant::now();
                unsafe { cache.flush_lines(base, 0..BYTES) };
                *sample = start.elapsed();
            }
            samples.sort_unstable();
            samples[samples.len() / 2]
        };
        let optimized = cache.optimized.then(|| measure(&cache));
        cache.optimized = false;
        let fallback = measure(&cache);
        eprintln!(
            "16 MiB CLFLUSH median: {:.3} ms",
            fallback.as_secs_f64() * 1e3
        );
        if let Some(optimized) = optimized {
            eprintln!(
                "16 MiB CLFLUSHOPT median: {:.3} ms",
                optimized.as_secs_f64() * 1e3
            );
            assert!(optimized < Duration::from_millis(2));
        }
    }
}

fn scratch_bytes(k: usize) -> Option<usize> {
    (k / Q4_XDNA2_TILE_K).checked_mul(Q4_XDNA2_ACTIVATION_TILE_BYTES)
}

#[derive(Clone, Copy)]
struct TensorBuffer {
    fd: c_int,
    offset: usize,
    bytes: usize,
    slab_bytes: u64,
    flushed_at_repack: bool,
}

impl TensorBuffer {
    fn host_mapping<'a>(
        self,
        key: SlabKey,
        imports: &'a BoWindowManager<Arc<XdnaDevice>>,
        cached: &'a mut Option<(SlabKey, MmapRegion)>,
    ) -> xdna_driver::Result<&'a MmapRegion> {
        if let Some(map) = imports.mapping(key) {
            return Ok(map);
        }
        if cached
            .as_ref()
            .is_none_or(|(cached_key, _)| *cached_key != key)
        {
            let map = mmap_fd(self.fd, 0, self.slab_bytes as usize)?;
            *cached = Some((key, map));
        }
        Ok(&cached.as_ref().unwrap().1)
    }

    fn binding(self, bo: MappedBo) -> (u32, u64, usize) {
        (bo.handle, bo.xdna_addr + self.offset as u64, self.bytes)
    }

    fn key(self) -> xdna_driver::Result<SlabKey> {
        SlabKey::from_fd(self.fd, self.slab_bytes)
    }

    fn overlaps(self, other: Self) -> bool {
        self.offset < other.offset + other.bytes && other.offset < self.offset + self.bytes
    }

    unsafe fn get(tensor: &sys::ggml_tensor, flags: u32, expected_bytes: usize) -> Option<Self> {
        let tensor_ptr = (tensor as *const sys::ggml_tensor).cast();
        let desc = vk_interop::export_tensor_dmabuf(tensor_ptr)?;
        let slab = vk_interop::export_buffer_dmabuf(tensor.buffer.cast())?;
        let offset = usize::try_from(desc.byte_offset).ok()?;
        let bytes = usize::try_from(desc.byte_size).ok()?;
        if desc.dmabuf_fd == slab.dmabuf_fd
            && desc.flags == (flags | XDNA_VK_FLAG_NPU_MAPPABLE)
            && bytes == expected_bytes
            && offset % std::mem::align_of::<f32>() == 0
            && desc.byte_offset.checked_add(desc.byte_size)? <= slab.byte_size
        {
            Some(Self {
                fd: desc.dmabuf_fd,
                offset,
                bytes,
                slab_bytes: slab.byte_size,
                flushed_at_repack: flags != 0 && vk_interop::weight_flushed_at_repack(tensor_ptr),
            })
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ActivationKey {
    tensor: usize,
    data: usize,
    bytes: usize,
    m: usize,
    k: usize,
}

#[derive(Clone, Copy)]
struct PackedActivation {
    input: ActivationKey,
    control_n: usize,
    control_weights: WeightLayout,
}

impl PackedActivation {
    fn lookup(packed: Option<Self>, input: ActivationKey) -> Option<Self> {
        packed.filter(|packed| packed.input == input)
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum WeightLayout {
    Q4,
    Q4V3,
    Bfp16,
    Q2,
}

impl WeightLayout {
    fn name(self) -> &'static str {
        match self {
            Self::Q4 => "Q4_XDNA2",
            Self::Q4V3 => "Q4_XDNA2_V3",
            Self::Bfp16 => "BFP16_XDNA2",
            Self::Q2 => "Q2_XDNA2",
        }
    }
}

struct Operation {
    shape: Shape,
    tokens: usize,
    activation: ActivationKey,
    activation_f16: bool,
    weights: WeightLayout,
    a: TensorBuffer,
    w: TensorBuffer,
    c: TensorBuffer,
}

#[derive(Clone, Copy)]
struct RmsInput {
    raw: TensorBuffer,
    gamma: TensorBuffer,
    epsilon: u32,
}

impl RmsInput {
    unsafe fn get(projection: &sys::ggml_tensor, op: &Operation) -> Option<Self> {
        let weighted = projection.src[1].as_ref()?;
        if weighted.op != sys::ggml_op_GGML_OP_MUL || op.shape.k != Q4_XDNA2_RMS_WIDTH {
            return None;
        }
        let mut norm = weighted.src[0].as_ref()?;
        let mut gamma = weighted.src[1].as_ref()?;
        if norm.op != sys::ggml_op_GGML_OP_RMS_NORM {
            std::mem::swap(&mut norm, &mut gamma);
        }
        let raw = norm.src[0].as_ref()?;
        let width = Q4_XDNA2_RMS_WIDTH as i64;
        if norm.op != sys::ggml_op_GGML_OP_RMS_NORM
            || raw.type_ != sys::ggml_type_GGML_TYPE_F32
            || gamma.type_ != sys::ggml_type_GGML_TYPE_F32
            || raw.ne != [width, op.tokens as i64, 1, 1]
            || raw.nb[..2] != [4, RMS_ROW_BYTES]
            || gamma.ne != [width, 1, 1, 1]
            || gamma.nb[0] != 4
        {
            return None;
        }
        let epsilon = norm.op_params[0] as u32;
        let value = f32::from_bits(epsilon);
        if !value.is_normal() || value <= 0.0 {
            return None;
        }
        Some(Self {
            raw: TensorBuffer::get(raw, 0, op.tokens.checked_mul(RMS_ROW_BYTES)?)?,
            gamma: TensorBuffer::get(gamma, 0, RMS_ROW_BYTES)?,
            epsilon,
        })
    }
}

impl Operation {
    unsafe fn get(node: *const sys::ggml_tensor, runtime: &Runtime) -> Option<Self> {
        let node = node.as_ref()?;
        if node.op != sys::ggml_op_GGML_OP_MUL_MAT || !node.src[2].is_null() {
            return None;
        }
        let weight = node.src[0].as_ref()?;
        let input = node.src[1].as_ref()?;
        let input_bytes = match input.type_ {
            sys::ggml_type_GGML_TYPE_F32 => 4,
            sys::ggml_type_GGML_TYPE_F16 if runtime.activation_format != ActivationFormat::Q8_1 => {
                2
            }
            _ => return None,
        };
        if [weight, input, node]
            .iter()
            .any(|tensor| tensor.ne[2..] != [1, 1])
            || !weight.view_src.is_null()
            || !node.view_src.is_null()
            || node.type_ != sys::ggml_type_GGML_TYPE_F32
        {
            return None;
        }
        // Square attention outputs can read the existing Flash Attention allocation.
        // Keep expanding and contracting projections on their existing Vulkan path.
        if let Some(base) = input.view_src.as_ref() {
            if input.op != sys::ggml_op_GGML_OP_RESHAPE
                || weight.ne[0] != weight.ne[1]
                || input.view_offs != 0
                || input.type_ != base.type_
                || input.buffer != base.buffer
                || input.data != base.data
            {
                return None;
            }
        }
        let state = global_state();
        let [k, n, m] = [weight.ne[0], weight.ne[1], input.ne[1]];
        if k <= 0
            || n <= 0
            || m < state.min_prefill_tokens
            || m <= 0
            || m.saturating_mul(n).saturating_mul(k) < state.min_mac_threshold
        {
            return None;
        }
        let name = CStr::from_ptr(weight.name.as_ptr()).to_bytes();
        if name
            .windows(b"token_embd".len())
            .any(|part| part == b"token_embd")
            || name == b"output.weight"
            || name == b"output"
        {
            return None;
        }
        let (k, n, m) = (k as usize, n as usize, m as usize);
        if m % Q4_XDNA2_TILE_M != 0
            || input.ne[0] != k as i64
            || node.ne[..2] != [n as i64, m as i64]
            || input.nb[..2] != [input_bytes, k.checked_mul(input_bytes)?]
            || node.nb[..2] != [4, n.checked_mul(4)?]
        {
            return None;
        }
        let shape = Shape { k, n };
        if !runtime.shape_policy.allows(shape) {
            return None;
        }
        let a = TensorBuffer::get(input, 0, m.checked_mul(k)?.checked_mul(input_bytes)?)?;
        let (weights, weight_flag, tile_bytes) = match weight.type_ {
            sys::ggml_type_GGML_TYPE_Q4_K if runtime.allows_q4v3(shape) => (
                WeightLayout::Q4V3,
                XDNA_VK_FLAG_Q4_XDNA2_V3,
                Q4_XDNA2_V3_TILE_BYTES,
            ),
            sys::ggml_type_GGML_TYPE_Q4_0 | sys::ggml_type_GGML_TYPE_Q4_K
                if runtime.allows_q4(shape) =>
            {
                (WeightLayout::Q4, XDNA_VK_FLAG_Q4_XDNA2, Q4_XDNA2_TILE_BYTES)
            }
            sys::ggml_type_GGML_TYPE_Q2_K if runtime.allows_q2(shape) => {
                (WeightLayout::Q2, XDNA_VK_FLAG_Q2_XDNA2, Q2_XDNA2_TILE_BYTES)
            }
            sys::ggml_type_GGML_TYPE_Q8_0
            | sys::ggml_type_GGML_TYPE_Q6_K
            | sys::ggml_type_GGML_TYPE_Q5_K
            | sys::ggml_type_GGML_TYPE_Q4_1
                if runtime.allows_bfp16(shape) =>
            {
                (
                    WeightLayout::Bfp16,
                    XDNA_VK_FLAG_BFP16_XDNA2,
                    BFP16_XDNA2_TILE_BYTES,
                )
            }
            _ => return None,
        };
        Some(Self {
            shape,
            tokens: m,
            activation: ActivationKey {
                tensor: node.src[1] as usize,
                data: input.data as usize,
                bytes: a.bytes,
                m,
                k,
            },
            activation_f16: input_bytes == 2,
            weights,
            a,
            w: TensorBuffer::get(
                weight,
                weight_flag,
                (k / Q4_XDNA2_TILE_K)
                    .checked_mul(n / Q4_XDNA2_TILE_N)?
                    .checked_mul(tile_bytes)?,
            )?,
            c: TensorBuffer::get(node, 0, m.checked_mul(n)?.checked_mul(4)?)?,
        })
    }
}

pub unsafe extern "C" fn supports(node: *const c_void) -> bool {
    runtime().is_some_and(|r| !r.failed && Operation::get(node.cast(), &r).is_some())
}

pub extern "C" fn supports_shape(k: usize, n: usize) -> bool {
    runtime().is_some_and(|r| !r.failed && r.allows_q4(Shape { k, n }))
}

// Allocation and upload must agree even if a concurrent dispatch trips the watchdog.
pub extern "C" fn supports_weight_shape(k: usize, n: usize) -> bool {
    runtime().is_some_and(|r| r.allows_q4(Shape { k, n }))
}

impl Runtime {
    fn allows_q4(&self, shape: Shape) -> bool {
        matches!(
            self.array_weights(),
            ArrayWeights::Q4 | ArrayWeights::Unified
        ) && self.shape_policy.allows(shape)
    }

    fn allows_q4v3(&self, shape: Shape) -> bool {
        self.array_weights() == ArrayWeights::Q4V3
            && self.shape_policy.allows(shape)
            && RuntimeGemmShape::for_q4v3_weights_with_format(
                shape.k,
                shape.n,
                self.activation_format,
            )
            .is_some()
    }

    fn allows_q2(&self, shape: Shape) -> bool {
        self.array_weights() == ArrayWeights::Q2
            && self.shape_policy.allows(shape)
            && RuntimeGemmShape::for_q2_weights(shape.k, shape.n).is_some()
    }

    fn allows_bfp16(&self, shape: Shape) -> bool {
        matches!(
            self.array_weights(),
            ArrayWeights::Bfp16 | ArrayWeights::Unified
        ) && self.shape_policy.allows(shape)
            && RuntimeGemmShape::for_bfp16_weights_with_format(
                shape.k,
                shape.n,
                self.activation_format,
            )
            .is_some_and(|gemm| {
                self.shape_policy
                    .bounds
                    .as_ref()
                    .is_none_or(|bounds| gemm.weight_bytes() <= bounds.max_weight_bytes)
            })
    }
}

pub extern "C" fn supports_bfp16_weight_shape(k: usize, n: usize) -> bool {
    runtime().is_some_and(|r| r.allows_bfp16(Shape { k, n }))
}

pub extern "C" fn supports_q2_weight_shape(k: usize, n: usize) -> bool {
    runtime().is_some_and(|r| r.allows_q2(Shape { k, n }))
}

pub extern "C" fn supports_q4v3_weight_shape(k: usize, n: usize) -> bool {
    runtime().is_some_and(|r| r.allows_q4v3(Shape { k, n }))
}

pub extern "C" fn default_q8_placement() -> bool {
    runtime().is_some_and(|r| r.array_weights() == ArrayWeights::Bfp16)
}

pub extern "C" fn supports_rms_width(k: usize) -> bool {
    k == Q4_XDNA2_RMS_WIDTH
        && runtime().is_some_and(|r| {
            !r.failed
                && r.universal
                    .as_ref()
                    .is_some_and(|artifact| artifact.rmsnorm.is_some())
        })
}

pub extern "C" fn supports_swiglu() -> bool {
    runtime().is_some_and(|r| {
        !r.failed
            && r.universal
                .as_ref()
                .is_some_and(|artifact| artifact.swiglu.is_some())
    })
}

pub unsafe extern "C" fn run_swiglu(down: *const sys::ggml_tensor) -> c_int {
    let Some(mut runtime) = runtime() else {
        return 0;
    };
    if runtime.failed
        || !runtime
            .universal
            .as_ref()
            .is_some_and(|artifact| artifact.swiglu.is_some())
    {
        return 0;
    }
    let Some(node) = down.as_ref() else { return 0 };
    let Some(glu) = node.src[1].as_ref() else {
        return 0;
    };
    let Some((gate, up)) = crate::fusion::swiglu_inputs(glu) else {
        return 0;
    };
    let (Some(gate_op), Some(up_op), Some(down_op)) = (
        Operation::get(gate, &runtime),
        Operation::get(up, &runtime),
        Operation::get(down, &runtime),
    ) else {
        return 0;
    };
    if (*gate).src[1] != (*up).src[1]
        || gate_op.tokens != down_op.tokens
        || gate_op.shape
            != (Shape {
                k: Q4_XDNA2_SWIGLU_WIDTH,
                n: Q4_XDNA2_SWIGLU_HIDDEN,
            })
        || up_op.shape != gate_op.shape
        || down_op.shape
            != (Shape {
                k: Q4_XDNA2_SWIGLU_HIDDEN,
                n: Q4_XDNA2_SWIGLU_WIDTH,
            })
    {
        return 0;
    }
    let result = unsafe { runtime.run_swiglu(&gate_op, &up_op, &down_op) };
    finish(&mut runtime, result)
}

fn has_v4_m512_catalog(candidates: &[PathBuf]) -> bool {
    const V4_M512_CATALOGS: [&str; 2] = ["q4v3-4x8-v4-m512", "bfp16-4x8-v4-m512"];
    candidates.iter().any(|path| {
        let root = if path.ends_with("kernels") {
            Some(path.as_path())
        } else {
            path.parent()
        };
        root.is_some_and(|root| {
            V4_M512_CATALOGS
                .iter()
                .any(|name| root.join(name).join("catalog.json").is_file())
        })
    })
}

fn resolve_min_model_elems(
    force: bool,
    override_val: Option<&str>,
    selection: &std::ffi::OsStr,
    gpu_pack_disabled: bool,
    has_v4_m512: bool,
) -> u64 {
    if force {
        return 0;
    }
    if let Some(val) = override_val {
        if let Ok(n) = val.parse::<u64>() {
            return n;
        }
    }
    if selection != "auto" {
        return 0;
    }
    if !gpu_pack_disabled && has_v4_m512 {
        DEFAULT_MIN_MODEL_ELEMS
    } else {
        LEGACY_MIN_MODEL_ELEMS
    }
}

pub extern "C" fn min_model_elems() -> u64 {
    let force = std::env::var("GGML_XDNA_FORCE").as_deref() == Ok("1");
    let override_val = std::env::var("GGML_XDNA_MIN_MODEL_ELEMS").ok();
    let selection = std::env::var_os("GGML_XDNA_KERNEL_DIR").unwrap_or_else(|| "auto".into());
    let gpu_pack_disabled = std::env::var("GGML_XDNA_GPU_PACK").as_deref() == Ok("0");
    let has_v4_m512 = selection == "auto"
        && !force
        && override_val
            .as_deref()
            .and_then(|v| v.parse::<u64>().ok())
            .is_none()
        && !gpu_pack_disabled
        && has_v4_m512_catalog(&xdna_driver::catalog::candidates(&selection));
    resolve_min_model_elems(
        force,
        override_val.as_deref(),
        &selection,
        gpu_pack_disabled,
        has_v4_m512,
    )
}

pub unsafe extern "C" fn gpu_pack_prepare(
    first_node: *const c_void,
    out: *mut XdnaGpuPackInfo,
) -> bool {
    if first_node.is_null() || out.is_null() {
        return false;
    }
    if std::env::var("GGML_XDNA_GPU_PACK").as_deref() == Ok("0") {
        return false;
    }
    let Some(mut runtime) = runtime() else {
        return false;
    };
    if runtime.failed || runtime.universal.is_none() {
        return false;
    }
    let act_fmt_ver = match runtime.activation_format {
        ActivationFormat::Bfp16 => Q4_XDNA2_ACTIVATION_FP_VERSION,
        ActivationFormat::Bfp16RowSlice => Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION,
        _ => return false,
    };
    let Some(op) = Operation::get(first_node.cast(), &runtime) else {
        return false;
    };
    if runtime.load(op.shape).is_err() {
        return false;
    }
    let row_sliced = runtime.activation_format.slices() > 1;
    let activation_tile_bytes = runtime.activation_format.tile_bytes();
    let slice_bytes = runtime.activation_format.slice_bytes();
    let active = runtime.active.as_ref().unwrap();
    let scratch_bytes = active.scratch.binding().2;
    let usable_scratch = scratch_bytes.saturating_sub(SCRATCH_STATUS_TRAILER_BYTES);
    let Some(activation_bytes) = (op.shape.k / Q4_XDNA2_TILE_K).checked_mul(activation_tile_bytes)
    else {
        return false;
    };
    let scratch_extent = activation_bytes + slice_bytes;
    let token_tiles = active.kernel.token_tiles_per_block();
    let group_stride = if row_sliced {
        slice_bytes + activation_bytes * token_tiles
    } else {
        scratch_extent * token_tiles
    };
    let plane_stride = if row_sliced {
        (activation_bytes / runtime.activation_format.slices()) * token_tiles
    } else {
        0
    };
    let batch_blocks = if row_sliced {
        ((usable_scratch / group_stride) * token_tiles)
            .min(MAX_RUNTIME_GEMM_BLOCKS)
            .max(token_tiles)
    } else {
        (usable_scratch / scratch_extent).min(MAX_RUNTIME_GEMM_BLOCKS)
    };
    let total_blocks = op.tokens / Q4_XDNA2_TILE_M;
    if total_blocks > batch_blocks
        || total_blocks.div_ceil(token_tiles) * group_stride > usable_scratch
    {
        return false;
    }
    let prev_id = (*out).scratch_id;
    let dmabuf_fd = if prev_id != active.scratch_id {
        match active.scratch.export_dmabuf_fd() {
            Ok(fd) => fd.into_raw_fd(),
            Err(_) => return false,
        }
    } else {
        -1
    };
    let watchdog_mode = match runtime.watchdog {
        Watchdog::Off => 0,
        Watchdog::Sampled => 1,
        Watchdog::Full => 2,
    };
    *out = XdnaGpuPackInfo {
        scratch_dmabuf_fd: dmabuf_fd,
        activation_format: act_fmt_ver,
        scratch_id: active.scratch_id,
        scratch_bytes: scratch_bytes as u64,
        token_tiles: token_tiles as u32,
        batch_blocks: batch_blocks as u32,
        slice_bytes: slice_bytes as u32,
        group_stride: group_stride as u32,
        plane_stride: plane_stride as u32,
        status_offset: usable_scratch as u32,
        watchdog_mode,
        _pad: 0,
    };
    true
}

pub unsafe extern "C" fn run_group_prepacked(
    nodes: *const *const sys::ggml_tensor,
    count: usize,
    gpu_watchdog: bool,
) -> c_int {
    if nodes.is_null() || !(1..=3).contains(&count) {
        return 0;
    }
    unsafe {
        run_projections_ex(
            std::slice::from_raw_parts(nodes, count),
            false,
            true,
            gpu_watchdog,
        )
    }
}

pub unsafe extern "C" fn run(node: *const c_void) -> c_int {
    unsafe { run_projections_ex(&[node.cast()], false, false, false) }
}

pub unsafe extern "C" fn run_group(nodes: *const *const sys::ggml_tensor, count: usize) -> c_int {
    if nodes.is_null() || !(2..=3).contains(&count) {
        return 0;
    }
    unsafe {
        run_projections_ex(
            std::slice::from_raw_parts(nodes, count),
            false,
            false,
            false,
        )
    }
}

pub unsafe extern "C" fn run_rms_group(
    nodes: *const *const sys::ggml_tensor,
    count: usize,
) -> c_int {
    if nodes.is_null() || !(1..=3).contains(&count) {
        return 0;
    }
    unsafe { run_projections_ex(std::slice::from_raw_parts(nodes, count), true, false, false) }
}

unsafe fn run_projections_ex(
    nodes: &[*const sys::ggml_tensor],
    fuse_rms: bool,
    prepacked: bool,
    gpu_watchdog: bool,
) -> c_int {
    let Some(mut runtime) = runtime() else {
        return 0;
    };
    if runtime.failed || (nodes.len() > 1 && runtime.universal.is_none()) {
        return 0;
    }
    if fuse_rms && !crate::fusion::rmsnorm_projections(nodes) {
        return 0;
    }
    let Some(ops) = nodes
        .iter()
        .map(|&node| Operation::get(node, &runtime))
        .collect::<Option<Vec<_>>>()
    else {
        return 0;
    };
    if ops.iter().any(|op| op.activation != ops[0].activation) {
        return 0;
    }
    let rms = if fuse_rms {
        if !runtime
            .universal
            .as_ref()
            .is_some_and(|artifact| artifact.rmsnorm.is_some())
        {
            return 0;
        }
        let Some(input) = RmsInput::get(&*nodes[0], &ops[0]) else {
            return 0;
        };
        Some(input)
    } else {
        None
    };
    let result = runtime.run(&ops, rms, prepacked, gpu_watchdog);
    finish(&mut runtime, result)
}

fn finish(runtime: &mut Runtime, result: Result<bool, Box<dyn std::error::Error>>) -> c_int {
    match result {
        Ok(done) => c_int::from(done),
        Err(err) => {
            runtime.failed = true;
            if matches!(
                err.downcast_ref::<XdnaError>(),
                Some(XdnaError::Unquiesced { .. })
            ) {
                eprintln!("[ggml-xdna] ERROR: {err}");
                return -1;
            }
            runtime.active = None;
            if let Err(err) = runtime.imports.clear() {
                eprintln!("[ggml-xdna] WARN: releasing NPU mappings: {err}");
            }
            eprintln!("[ggml-xdna] WARN: {err}; using Vulkan");
            0
        }
    }
}

#[cfg(test)]
mod shape_policy_tests {
    use super::*;

    #[test]
    fn load_time_weight_histograms_select_only_eligible_modes() {
        for (model, histogram, expected) in [
            ("Q4_K_M", [90, 1, 0, 9, 0], ArrayWeights::Q4V3),
            ("Q4_0", [0, 0, 0, 0, 100], ArrayWeights::Q4),
            ("mixed Q4_K dominant", [80, 0, 0, 5, 15], ArrayWeights::Q4V3),
            ("mixed Q4_0 dominant", [15, 0, 0, 5, 80], ArrayWeights::Q4),
            ("tie Q4_K == Q4_0", [50, 0, 0, 0, 50], ArrayWeights::Q4),
            ("Q8_0", [0, 99, 0, 1, 0], ArrayWeights::Bfp16),
            ("Q6_K", [0, 1, 0, 99, 0], ArrayWeights::Q4),
            ("Q2_K", [5, 0, 71, 24, 0], ArrayWeights::Q2),
            ("UD-Q4_K_M", [67, 1, 12, 20, 0], ArrayWeights::Q4V3),
        ] {
            assert_eq!(
                choose_catalog(histogram, false, true, true),
                Some(expected),
                "{model}"
            );
            let disabled_expected = if histogram[0] > histogram[4] {
                ArrayWeights::Q4V3
            } else {
                ArrayWeights::Q4
            };
            assert_eq!(
                choose_catalog(histogram, false, false, false),
                Some(disabled_expected),
                "{model}"
            );
            assert_eq!(
                choose_catalog(histogram, true, true, true),
                None,
                "{model} MoE"
            );
        }
    }

    #[test]
    fn preferred_catalog_names_keep_q4_0_off_q4v3() {
        assert!(!preferred_catalog_names(ArrayWeights::Q4)
            .iter()
            .any(|&(name, mode)| name == "q4v3-4x8-v4-m512" || mode == ArrayWeights::Q4V3));
        assert_eq!(
            preferred_catalog_names(ArrayWeights::Q4),
            &[("q4-4x8-v4-m512", ArrayWeights::Q4)]
        );
        assert_eq!(
            preferred_catalog_names(ArrayWeights::Q4V3),
            &[
                ("q4v3-4x8-v4-m512", ArrayWeights::Q4V3),
                ("q4-4x8-v4-m512", ArrayWeights::Q4),
            ]
        );
    }

    fn bounds() -> ParametricShapes {
        let manifest: serde_json::Value = serde_json::from_str(DEFAULT_SHAPE_POLICY).unwrap();
        ParametricShapes::from_bounds(&manifest["shape_bounds"], ActivationFormat::Bfp16, 8, 720)
            .unwrap()
    }

    #[test]
    fn unlisted_shapes_must_fit_the_dma_and_scratch_envelope() {
        let policy = bounds();
        for (k, n) in [
            (4096, 14336),
            (14336, 4096),
            (5120, 13824),
            (13824, 5120),
            (3584, 18944),
            (6656, 19968),
        ] {
            assert!(policy.allows(Shape { k, n }));
        }
        for (k, n) in [
            (96, 512),
            (4096, 513),
            (0, 512),
            (32832, 512),
            (64, 131584),
            (32768, 131072),
        ] {
            assert!(!policy.allows(Shape { k, n }));
        }
        assert!(policy.allows(Shape { k: 64, n: 131072 }));
        assert!(RuntimeGemmShape::for_format(64, 131584, 8, ActivationFormat::Bfp16).is_none());
        assert!(
            RuntimeGemmShape::for_format(1 << 31, 131072, 8, ActivationFormat::Bfp16).is_none()
        );
        let manifest: serde_json::Value = serde_json::from_str(DEFAULT_SHAPE_POLICY).unwrap();
        assert!(ParametricShapes::from_bounds(
            &manifest["shape_bounds"],
            ActivationFormat::Bfp16,
            8,
            721,
        )
        .is_none());
    }

    #[test]
    fn legacy_and_strict_catalogs_require_listed_shapes_and_respect_threshold() {
        let listed = Shape { k: 4096, n: 2048 };
        let unlisted = Shape { k: 6656, n: 19968 };
        let mut policy = ShapePolicy {
            entries: HashSet::from([listed]),
            bounds: None,
            strict_allowlist: false,
            min_weight_elems: 8_388_608,
        };
        assert!(policy.allows(listed));
        assert!(!policy.allows(unlisted));
        policy.min_weight_elems += 1;
        assert!(!policy.allows(listed));
        policy.bounds = Some(bounds());
        assert!(policy.allows(unlisted));
        assert!(!policy.allows(Shape { k: 5120, n: 1024 }));
        policy.strict_allowlist = true;
        assert!(!policy.allows(unlisted));
        policy.min_weight_elems = 0;
        assert!(policy.allows(listed));
    }

    #[test]
    fn min_model_elems_policy_lowers_cutoff_only_for_v4_m512_gpu_pack() {
        let auto = std::ffi::OsStr::new("auto");
        let explicit = std::ffi::OsStr::new("/tmp/custom-catalog");
        // WP-20/21 v4-m512 + GPU pack admits 2B-4B dense models (Gemma 4 E2B = 1.30B, E4B = 2.82B).
        assert_eq!(
            resolve_min_model_elems(false, None, auto, false, true),
            1_000_000_000
        );
        // Legacy M256 catalogs or disabled GPU pack preserve the 2.5B floor.
        assert_eq!(
            resolve_min_model_elems(false, None, auto, false, false),
            2_500_000_000
        );
        assert_eq!(
            resolve_min_model_elems(false, None, auto, true, true),
            2_500_000_000
        );
        // Explicit overrides and explicit catalog paths bypass the auto floor.
        assert_eq!(
            resolve_min_model_elems(true, Some("500"), auto, true, false),
            0
        );
        assert_eq!(
            resolve_min_model_elems(false, Some("500000000"), auto, false, true),
            500_000_000
        );
        assert_eq!(
            resolve_min_model_elems(false, Some("not-a-number"), auto, false, true),
            1_000_000_000
        );
        assert_eq!(
            resolve_min_model_elems(false, None, explicit, false, false),
            0
        );
    }

    #[test]
    fn has_v4_m512_catalog_detects_wp20_21_manifests() {
        let base =
            std::env::temp_dir().join(format!("ggml-xdna-issue4-test-{}", std::process::id()));
        let kernels = base.join("kernels");
        let legacy = kernels.join("xdna2-m256-4x8-bfp16");
        let q4v3 = kernels.join("q4v3-4x8-v4-m512");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&legacy).unwrap();
        std::fs::write(legacy.join("catalog.json"), "{}").unwrap();
        assert!(!has_v4_m512_catalog(&[legacy.clone(), kernels.clone()]));

        std::fs::create_dir_all(&q4v3).unwrap();
        std::fs::write(q4v3.join("catalog.json"), "{}").unwrap();
        assert!(has_v4_m512_catalog(std::slice::from_ref(&legacy)));
        assert!(has_v4_m512_catalog(std::slice::from_ref(&kernels)));
        let _ = std::fs::remove_dir_all(&base);
    }
}

#[cfg(test)]
mod activation_reuse_tests {
    use super::{ActivationKey, PackedActivation, WeightLayout};

    #[test]
    fn packed_input_is_reused_only_in_the_current_batch() {
        let input = ActivationKey {
            tensor: 1,
            data: 64,
            bytes: 512 * 2048 * 4,
            m: 512,
            k: 2048,
        };
        let packed = Some(PackedActivation {
            input,
            control_n: 1024,
            control_weights: WeightLayout::Q4,
        });
        assert_eq!(
            PackedActivation::lookup(packed, input).unwrap().control_n,
            1024
        );
        assert!(PackedActivation::lookup(packed, ActivationKey { data: 128, ..input }).is_none());
        assert!(PackedActivation::lookup(packed, ActivationKey { tensor: 2, ..input }).is_none());
        assert!(PackedActivation::lookup(packed, ActivationKey { m: 256, ..input }).is_none());
        assert!(PackedActivation::lookup(packed, ActivationKey { k: 1024, ..input }).is_none());
        assert!(PackedActivation::lookup(packed, ActivationKey { bytes: 4, ..input }).is_none());
        // A new block or graph starts with an empty slot even at the same address.
        assert!(PackedActivation::lookup(None, input).is_none());
    }
}

#[cfg(test)]
mod qd2_retirement_tests {
    use super::{execute_qd2_burst, Qd2Burst, Watchdog, XdnaError};

    #[derive(Debug, PartialEq, Eq)]
    enum Event {
        Submit(usize),
        VerifyPrev,
        Wait(usize, u64),
        Verify(usize),
    }

    struct FakeQd2Burst {
        events: Vec<Event>,
        retired: [bool; 2],
        seqs: [u64; 2],
        submit_err: [Option<fn() -> XdnaError>; 2],
        wait_err: [Option<fn() -> XdnaError>; 2],
        prev_buf: Vec<f32>,
        slot_bufs: [Vec<f32>; 2],
    }

    impl FakeQd2Burst {
        fn ok() -> Self {
            Self {
                events: Vec::new(),
                retired: [false, false],
                seqs: [10, 11],
                submit_err: [None, None],
                wait_err: [None, None],
                prev_buf: vec![1.0; 4],
                slot_bufs: [vec![1.0; 4], vec![2.0; 4]],
            }
        }

        fn verify_buf(buf: &[f32]) -> xdna_driver::Result<()> {
            if !Watchdog::Full.verify(buf, 1, buf.len(), buf.len()) {
                return Err(XdnaError::InvalidKernel(
                    "prefill NaN/Inf watchdog triggered",
                ));
            }
            Ok(())
        }
    }

    impl Qd2Burst for FakeQd2Burst {
        fn submit_slot(&mut self, slot: usize) -> xdna_driver::Result<u64> {
            self.events.push(Event::Submit(slot));
            if let Some(err) = self.submit_err[slot] {
                return Err(err());
            }
            self.retired[slot] = false;
            Ok(self.seqs[slot])
        }

        fn wait_slot(&mut self, slot: usize, seq: u64) -> xdna_driver::Result<()> {
            self.events.push(Event::Wait(slot, seq));
            assert_eq!(seq, self.seqs[slot]);
            self.retired[slot] = true;
            match self.wait_err[slot] {
                Some(err) => Err(err()),
                None => Ok(()),
            }
        }

        fn verify_prev(&mut self) -> xdna_driver::Result<()> {
            self.events.push(Event::VerifyPrev);
            Self::verify_buf(&self.prev_buf)
        }

        fn verify_slot(&mut self, slot: usize) -> xdna_driver::Result<()> {
            self.events.push(Event::Verify(slot));
            Self::verify_buf(&self.slot_bufs[slot])
        }
    }

    #[test]
    fn happy_path_runs_expected_event_sequence() {
        let mut burst = FakeQd2Burst::ok();
        assert!(execute_qd2_burst(&mut burst).is_ok());
        assert_eq!(burst.retired, [true, true]);
        assert_eq!(
            burst.events,
            vec![
                Event::Submit(0),
                Event::Submit(1),
                Event::VerifyPrev,
                Event::Wait(0, 10),
                Event::Verify(0),
                Event::Wait(1, 11),
                Event::Verify(1),
            ]
        );
    }

    #[test]
    fn slot0_nan_retires_slot1_before_returning_watchdog_error() {
        let mut burst = FakeQd2Burst::ok();
        burst.slot_bufs[0][2] = f32::NAN;
        let err = execute_qd2_burst(&mut burst).unwrap_err();
        assert!(matches!(
            err,
            XdnaError::InvalidKernel("prefill NaN/Inf watchdog triggered")
        ));
        assert_eq!(burst.retired, [true, true]);
        assert_eq!(
            burst.events,
            vec![
                Event::Submit(0),
                Event::Submit(1),
                Event::VerifyPrev,
                Event::Wait(0, 10),
                Event::Verify(0),
                Event::Wait(1, 11),
            ]
        );
    }

    #[test]
    fn submit1_failure_retires_slot0_before_returning_submit_error() {
        let mut burst = FakeQd2Burst::ok();
        burst.submit_err[1] = Some(|| XdnaError::InvalidKernel("submit1 failed"));
        let err = execute_qd2_burst(&mut burst).unwrap_err();
        assert!(matches!(err, XdnaError::InvalidKernel("submit1 failed")));
        assert_eq!(burst.retired, [true, false]);
        assert_eq!(
            burst.events,
            vec![Event::Submit(0), Event::Submit(1), Event::Wait(0, 10)]
        );
    }

    #[test]
    fn verify_prev_nan_retires_both_slots_before_returning_watchdog_error() {
        let mut burst = FakeQd2Burst::ok();
        burst.prev_buf[0] = f32::NAN;
        let err = execute_qd2_burst(&mut burst).unwrap_err();
        assert!(matches!(
            err,
            XdnaError::InvalidKernel("prefill NaN/Inf watchdog triggered")
        ));
        assert_eq!(burst.retired, [true, true]);
        assert_eq!(
            burst.events,
            vec![
                Event::Submit(0),
                Event::Submit(1),
                Event::VerifyPrev,
                Event::Wait(0, 10),
                Event::Wait(1, 11),
            ]
        );
    }

    #[test]
    fn wait0_command_state_still_retires_slot1() {
        let mut burst = FakeQd2Burst::ok();
        burst.wait_err[0] = Some(|| XdnaError::CommandState(4));
        let err = execute_qd2_burst(&mut burst).unwrap_err();
        assert!(matches!(err, XdnaError::CommandState(4)));
        assert_eq!(burst.retired, [true, true]);
        assert_eq!(
            burst.events,
            vec![
                Event::Submit(0),
                Event::Submit(1),
                Event::VerifyPrev,
                Event::Wait(0, 10),
                Event::Wait(1, 11),
            ]
        );
    }

    #[test]
    fn wait1_unquiesced_overrides_slot0_watchdog_error() {
        let mut burst = FakeQd2Burst::ok();
        burst.slot_bufs[0][1] = f32::NAN;
        burst.wait_err[1] = Some(|| XdnaError::Unquiesced {
            source: Box::new(XdnaError::CommandState(9)),
        });
        let err = execute_qd2_burst(&mut burst).unwrap_err();
        assert!(matches!(err, XdnaError::Unquiesced { .. }));
        assert_eq!(burst.retired, [true, true]);
        assert_eq!(
            burst.events,
            vec![
                Event::Submit(0),
                Event::Submit(1),
                Event::VerifyPrev,
                Event::Wait(0, 10),
                Event::Verify(0),
                Event::Wait(1, 11),
            ]
        );
    }
}
