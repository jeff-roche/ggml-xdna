//! Native KMQ submission for compiler-generated AIE2P GEMM programs.

use std::os::fd::OwnedFd;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use q4_xdna2_abi::{
    ActivationFormat, Q4_XDNA2_ACTIVATION_TILE_BYTES, Q4_XDNA2_RMS_WIDTH, Q4_XDNA2_SWIGLU_HIDDEN,
    Q4_XDNA2_SWIGLU_WIDTH, Q4_XDNA2_TILE_BYTES, Q4_XDNA2_TILE_K, Q4_XDNA2_TILE_M, Q4_XDNA2_TILE_N,
};

pub use crate::dma_patch::{ArrayWeights, DualGemmShape};
use crate::dma_patch::{RuntimeDma, RuntimeGemmShape};
use crate::{sys, BoInfo, DrmSyncobj, MmapRegion, Result, XdnaDevice, XdnaError};

pub const HEAP_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_RUNTIME_GEMM_BLOCKS: usize = 32;

/// Validate the array template and return its token tiles and maximum transaction
/// operation count. Each shim task group is retired before the next starts.
pub fn array_transaction_limits(
    instructions: &[u8],
    columns: u32,
    format: ActivationFormat,
) -> Result<(usize, usize)> {
    array_transaction_limits_for_weights(instructions, columns, format, ArrayWeights::Q4)
}

pub fn array_transaction_limits_for_weights(
    instructions: &[u8],
    columns: u32,
    format: ActivationFormat,
    weights: ArrayWeights,
) -> Result<(usize, usize)> {
    array_transaction_limits_for_weights_split(instructions, columns, format, weights, 1)
}

pub fn array_transaction_limits_for_weights_split(
    instructions: &[u8],
    columns: u32,
    format: ActivationFormat,
    weights: ArrayWeights,
    split_broadcast: u32,
) -> Result<(usize, usize)> {
    let dma = RuntimeDma::array_for_weights_split(
        instructions,
        columns,
        format,
        weights,
        split_broadcast,
    )?;
    let tiles = dma.token_tiles_per_block();
    let ops = u32::from_le_bytes(instructions[8..12].try_into().unwrap()) as usize;
    Ok((tiles, ops * MAX_RUNTIME_GEMM_BLOCKS.div_ceil(tiles)))
}
const TXN_HEADER_BYTES: usize = 16;
const ERT_START_NPU: u32 = 20;
const ERT_NEW: u32 = 1;
const ERT_COMPLETED: u32 = 4;
const ERT_STATE_MASK: u32 = 0xf;
const WAIT_TIMEOUT_NS: i64 = 160_000_000_000;
const DDR_APERTURE_OFFSET: u64 = 0x8000_0000;
type Binding = (u32, u64, usize);

struct AddressPatch {
    offset: usize,
    binding: usize,
    addend: u64,
}

fn address_patches(txn: &[u8], binding_count: usize) -> Option<Vec<AddressPatch>> {
    let word = |offset: usize| -> Option<u32> {
        Some(u32::from_le_bytes(
            txn.get(offset..offset + 4)?.try_into().ok()?,
        ))
    };
    // The compiler emits the XAie transaction header followed by register
    // writes, DDR_PATCH and shim-DMA wait operations.
    if txn.get(..2)? != [0, 1] || word(12)? as usize != txn.len() {
        return None;
    }
    let mut blocks = Vec::new();
    let mut patches = Vec::new();
    let mut bindings = vec![false; binding_count];
    let mut offset = 16;
    for _ in 0..word(8)? {
        let opcode = *txn.get(offset)?;
        let size = match opcode {
            0 => word(offset + 20)? as usize,
            1 => word(offset + 12)? as usize,
            3 => word(offset + 24)? as usize,
            0x80 | 0x81 => word(offset + 4)? as usize,
            _ => return None,
        };
        let end = offset.checked_add(size)?;
        if end > txn.len() || size % 4 != 0 {
            return None;
        }
        match (opcode, size) {
            (0, 24) | (3, 28) | (0x80, 16) => {}
            (1, 24..) => blocks.push((word(offset + 8)?, offset + 16, end)),
            (0x81, 48) => {
                let register = word(offset + 24)?;
                let binding = word(offset + 32)? as usize;
                *bindings.get_mut(binding)? = true;
                let addend = u64::from(word(offset + 40)?) | (u64::from(word(offset + 44)?) << 32);
                let target = blocks.iter().rev().find_map(|&(base, data, end)| {
                    let byte_offset = register.checked_sub(base)? as usize;
                    (byte_offset.is_multiple_of(4) && byte_offset + 8 <= end - data)
                        .then_some(data + byte_offset)
                })?;
                patches.push(AddressPatch {
                    offset: target,
                    binding,
                    addend,
                });
            }
            _ => return None,
        }
        offset = end;
    }
    (offset == txn.len() && bindings.into_iter().all(|seen| seen)).then_some(patches)
}

struct Bo {
    device: Arc<XdnaDevice>,
    handle: u32,
}

impl Bo {
    fn new(device: &Arc<XdnaDevice>, size: usize, kind: u32) -> Result<Self> {
        let handle = device.create_bo(size as u64, kind)?;
        Ok(Self {
            device: Arc::clone(device),
            handle,
        })
    }

    fn info(&self) -> Result<BoInfo> {
        self.device.get_bo_info(self.handle)
    }

    fn map(&self, size: usize) -> Result<MmapRegion> {
        self.device.mmap_bo(self.info()?.map_offset, size)
    }

    fn sync_to_device(&self, size: usize) -> Result<()> {
        self.device
            .sync_bo(self.handle, sys::SYNC_DIRECT_TO_DEVICE, 0, size as u64)
    }
}

impl Drop for Bo {
    fn drop(&mut self) {
        let _ = self.device.gem_close(self.handle);
    }
}

/// Scratch buffer allocated by amdxdna. Imported Vulkan buffers are tracked by
/// the sliding-window manager instead.
pub struct SharedBo {
    mapping: MmapRegion,
    bo: Bo,
    address: u64,
}

impl SharedBo {
    pub fn new(device: &Arc<XdnaDevice>, size: usize) -> Result<Self> {
        let bo = Bo::new(device, size, sys::AMDXDNA_BO_SHARE)?;
        let mapping = bo.map(size)?;
        let address = bo.info()?.xdna_addr;
        if address == 0 || address == u64::MAX {
            return Err(XdnaError::InvalidKernel("shared BO has no device address"));
        }
        Ok(Self {
            mapping,
            bo,
            address,
        })
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.mapping.as_slice()
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.mapping.as_mut_slice()
    }

    pub fn sync_to_device(&self) -> Result<()> {
        self.sync_prefix_to_device(self.mapping.len())
    }

    pub fn sync_prefix_to_device(&self, bytes: usize) -> Result<()> {
        if bytes > self.mapping.len() {
            return Err(XdnaError::InvalidKernel("sync exceeds shared BO"));
        }
        self.bo.sync_to_device(bytes)
    }

    pub fn sync_from_device(&self) -> Result<()> {
        self.bo.device.sync_bo(
            self.bo.handle,
            sys::SYNC_DIRECT_FROM_DEVICE,
            0,
            self.mapping.len() as u64,
        )
    }

    pub fn binding(&self) -> (u32, u64, usize) {
        (self.bo.handle, self.address, self.mapping.len())
    }

    pub fn export_dmabuf_fd(&self) -> Result<OwnedFd> {
        self.bo
            .device
            .prime_handle_to_fd(self.bo.handle, sys::DRM_CLOEXEC | sys::DRM_RDWR)
    }
}

struct Context {
    handle: Option<u32>,
    completed: DrmSyncobj,
    device: Arc<XdnaDevice>,
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Some(handle) = self.handle {
            let _ = self.device.destroy_hwctx(handle);
        }
    }
}

/// The amdxdna device heap stays mapped across kernel changes on a DRM client.
pub struct GemmHeap {
    mapping: Mutex<MmapRegion>,
    address: u64,
    bo: Bo,
}

impl GemmHeap {
    pub fn new(device: &Arc<XdnaDevice>) -> Result<Self> {
        let bo = Bo::new(device, HEAP_BYTES, sys::AMDXDNA_BO_DEV_HEAP)?;
        let info = bo.info()?;
        let mapping = device.mmap_heap(info.map_offset, HEAP_BYTES)?;
        Ok(Self {
            mapping: Mutex::new(mapping),
            address: info.xdna_addr,
            bo,
        })
    }

    fn mapping(&self) -> Result<std::sync::MutexGuard<'_, MmapRegion>> {
        self.mapping
            .lock()
            .map_err(|_| XdnaError::InvalidKernel("device heap lock poisoned"))
    }

    fn load(&self, data: &[u8]) -> Result<(Bo, u64, usize)> {
        self.load_with_capacity(data, data.len())
    }

    fn load_with_capacity(&self, data: &[u8], capacity: usize) -> Result<(Bo, u64, usize)> {
        let bo = Bo::new(&self.bo.device, capacity, sys::AMDXDNA_BO_DEV)?;
        let address = bo.info()?.xdna_addr;
        let offset = address
            .checked_sub(self.address)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(XdnaError::InvalidKernel("device BO outside of heap"))?;
        let end = offset
            .checked_add(capacity)
            .ok_or(XdnaError::InvalidKernel("device BO extent overflow"))?;
        let mut mapping = self.mapping()?;
        let extent = mapping
            .as_mut_slice()
            .get_mut(offset..end)
            .ok_or(XdnaError::InvalidKernel("device BO exceeds heap"))?;
        extent[..data.len()].copy_from_slice(data);
        drop(mapping);
        bo.sync_to_device(data.len())?;
        Ok((bo, address, offset))
    }
}

pub const MAX_QUEUE_SLOTS: usize = 2;

struct CommandSlot {
    command_map: MmapRegion,
    command: Bo,
    instructions: Instructions,
}

/// One configured AIE2P GEMM program. Retains its command BO, PDI and
/// instruction BO across dispatches (with 2 slots for async/depth-2 queuing).
pub struct GemmKernel {
    timing: Option<DispatchTiming>,
    context: Option<Context>,
    slots: [CommandSlot; MAX_QUEUE_SLOTS],
    rmsnorm: Option<Instructions>,
    swiglu: Option<Instructions>,
    _pdi: Bo,
    heap: Arc<GemmHeap>,
    geometry: Geometry,
}

#[derive(Default)]
pub struct DispatchTiming {
    pub dma_patch: Duration,
    pub instruction_sync: Duration,
}

struct Instructions {
    bo: Bo,
    address: u64,
    bytes: u32,
    operations: u32,
    offset: usize,
    patches: Vec<AddressPatch>,
}

impl Instructions {
    fn load(heap: &GemmHeap, data: &[u8], bindings: usize, max_blocks: usize) -> Result<Self> {
        let patches = address_patches(data, bindings).ok_or(XdnaError::InvalidKernel(
            "unrecognized AIE2P DMA transaction",
        ))?;
        let capacity = TXN_HEADER_BYTES + (data.len() - TXN_HEADER_BYTES) * max_blocks;
        let (bo, address, offset) = heap.load_with_capacity(data, capacity)?;
        Ok(Self {
            bo,
            address,
            bytes: data.len() as u32,
            operations: u32::from_le_bytes(data[8..12].try_into().unwrap()),
            offset,
            patches,
        })
    }
}

#[derive(Clone, Copy)]
enum Dispatch<'a> {
    Projection(Option<(&'a RuntimeGemmShape, usize)>),
    DualProjection(&'a DualGemmShape, usize),
    RmsNorm,
    SwiGlu,
}

enum Geometry {
    Fixed(usize, usize),
    Runtime(RuntimeDma),
}

impl GemmKernel {
    /// Number of 64-token activation tiles sharing one streamed weight tile.
    pub fn token_tiles_per_block(&self) -> usize {
        match &self.geometry {
            Geometry::Runtime(dma) => dma.token_tiles_per_block(),
            Geometry::Fixed(..) => 1,
        }
    }

    pub fn is_dual_broadcast(&self) -> bool {
        matches!(&self.geometry, Geometry::Runtime(dma) if dma.split_broadcast() == 2)
    }

    pub fn new(
        device: &Arc<XdnaDevice>,
        k: usize,
        columns: u32,
        pdi: &[u8],
        instructions: &[u8],
    ) -> Result<Self> {
        Self::for_shape(device, k, Q4_XDNA2_TILE_N, columns, pdi, instructions)
    }

    pub fn for_shape(
        device: &Arc<XdnaDevice>,
        k: usize,
        n: usize,
        columns: u32,
        pdi: &[u8],
        instructions: &[u8],
    ) -> Result<Self> {
        Self::with_heap(
            Arc::new(GemmHeap::new(device)?),
            k,
            n,
            columns,
            pdi,
            instructions,
        )
    }

    pub fn with_heap(
        heap: Arc<GemmHeap>,
        k: usize,
        n: usize,
        columns: u32,
        pdi: &[u8],
        instructions: &[u8],
    ) -> Result<Self> {
        if k == 0
            || !k.is_multiple_of(Q4_XDNA2_TILE_K)
            || n == 0
            || !n.is_multiple_of(Q4_XDNA2_TILE_N)
        {
            return Err(XdnaError::InvalidKernel("invalid fixed GEMM dimensions"));
        }
        Self::configure(
            heap,
            Geometry::Fixed(k, n),
            columns,
            pdi,
            instructions,
            None,
            None,
        )
    }

    pub fn with_runtime_heap(
        heap: Arc<GemmHeap>,
        columns: u32,
        pdi: &[u8],
        instructions: &[u8],
        rms_instructions: Option<&[u8]>,
        swiglu_instructions: Option<&[u8]>,
    ) -> Result<Self> {
        let dma = RuntimeDma::new(instructions)?;
        Self::configure(
            heap,
            Geometry::Runtime(dma),
            columns,
            pdi,
            instructions,
            rms_instructions,
            swiglu_instructions,
        )
    }

    pub fn with_array_heap(
        heap: Arc<GemmHeap>,
        partition_columns: u32,
        array_columns: u32,
        pdi: &[u8],
        instructions: &[u8],
    ) -> Result<Self> {
        Self::with_array_heap_for_format(
            heap,
            partition_columns,
            array_columns,
            pdi,
            instructions,
            ActivationFormat::Q8_1,
        )
    }

    pub fn with_array_heap_for_format(
        heap: Arc<GemmHeap>,
        partition_columns: u32,
        array_columns: u32,
        pdi: &[u8],
        instructions: &[u8],
        format: ActivationFormat,
    ) -> Result<Self> {
        if array_columns > partition_columns {
            return Err(XdnaError::InvalidKernel("array exceeds its NPU partition"));
        }
        let dma = RuntimeDma::array(instructions, array_columns, format)?;
        Self::configure(
            heap,
            Geometry::Runtime(dma),
            partition_columns,
            pdi,
            instructions,
            None,
            None,
        )
    }

    /// Load a unified 4x8 four-strip PDI and its Q4-geometry DMA template.
    /// The PDI interprets the second reserved control word as a weight mode.
    pub fn with_unified_array_heap(
        heap: Arc<GemmHeap>,
        pdi: &[u8],
        instructions: &[u8],
    ) -> Result<Self> {
        Self::with_specialized_array_heap(heap, pdi, instructions, ArrayWeights::Unified)
    }

    pub fn with_specialized_array_heap(
        heap: Arc<GemmHeap>,
        pdi: &[u8],
        instructions: &[u8],
        weights: ArrayWeights,
    ) -> Result<Self> {
        Self::with_specialized_array_heap_for_format(
            heap,
            pdi,
            instructions,
            ActivationFormat::Bfp16,
            weights,
        )
    }

    pub fn with_specialized_array_heap_for_format(
        heap: Arc<GemmHeap>,
        pdi: &[u8],
        instructions: &[u8],
        format: ActivationFormat,
        weights: ArrayWeights,
    ) -> Result<Self> {
        Self::with_specialized_array_heap_split(heap, pdi, instructions, format, weights, 1)
    }

    pub fn with_specialized_array_heap_split(
        heap: Arc<GemmHeap>,
        pdi: &[u8],
        instructions: &[u8],
        format: ActivationFormat,
        weights: ArrayWeights,
        split_broadcast: u32,
    ) -> Result<Self> {
        let dma =
            RuntimeDma::array_for_weights_split(instructions, 8, format, weights, split_broadcast)?;
        Self::configure(
            heap,
            Geometry::Runtime(dma),
            8,
            pdi,
            instructions,
            None,
            None,
        )
    }

    fn configure(
        heap: Arc<GemmHeap>,
        geometry: Geometry,
        columns: u32,
        pdi: &[u8],
        instructions: &[u8],
        rms_instructions: Option<&[u8]>,
        swiglu_instructions: Option<&[u8]>,
    ) -> Result<Self> {
        if columns == 0
            || pdi.is_empty()
            || instructions.is_empty()
            || !instructions.len().is_multiple_of(4)
            || pdi
                .len()
                .saturating_add(instructions.len())
                .saturating_add(rms_instructions.map_or(0, <[u8]>::len))
                .saturating_add(swiglu_instructions.map_or(0, <[u8]>::len))
                > HEAP_BYTES / 2
        {
            return Err(XdnaError::InvalidKernel("invalid GEMM artifact size"));
        }
        let (pdi_bo, _, _) = heap.load(pdi)?;
        let (max_blocks, main_bindings) = match &geometry {
            Geometry::Runtime(dma) => (MAX_RUNTIME_GEMM_BLOCKS, dma.binding_count()),
            Geometry::Fixed(..) => (1, 3),
        };
        let instructions0 = Instructions::load(&heap, instructions, main_bindings, max_blocks)?;
        let instructions1 = Instructions::load(&heap, instructions, main_bindings, max_blocks)?;
        let rmsnorm = rms_instructions
            .map(|data| Instructions::load(&heap, data, 3, 1))
            .transpose()?;
        let swiglu = swiglu_instructions
            .map(|data| Instructions::load(&heap, data, 5, 1))
            .transpose()?;
        let device = &heap.bo.device;
        let metadata = device.query_aie_metadata()?;
        let rows = u32::from(metadata.core_rows);
        if rows == 0 || columns > u32::from(metadata.cols) {
            return Err(XdnaError::InvalidKernel(
                "partition does not fit on this NPU",
            ));
        }
        let qos = sys::amdxdna_qos_info::default();
        let mut create = sys::amdxdna_drm_create_hwctx {
            qos_p: &qos as *const _ as u64,
            umq_bo: u32::MAX,
            log_buf_bo: u32::MAX,
            max_opc: 2048,
            num_tiles: columns * rows,
            ..Default::default()
        };
        device.create_hwctx(&mut create)?;
        let context = Context {
            handle: Some(create.handle),
            completed: DrmSyncobj::from_owned_handle(device.as_raw_fd(), create.syncobj_handle),
            device: Arc::clone(device),
        };

        // amdxdna_hwctx_param_config_cu: one CU, function 0 (MLIR_AIE).
        let cu = [1u32, 0, pdi_bo.handle, 0];
        device.config_hwctx(&mut sys::amdxdna_drm_config_hwctx {
            handle: create.handle,
            param_val: cu.as_ptr() as u64,
            param_val_size: std::mem::size_of_val(&cu) as u32,
            ..Default::default()
        })?;
        let command0 = Bo::new(device, 4096, sys::AMDXDNA_BO_CMD)?;
        let command_map0 = command0.map(4096)?;
        let command1 = Bo::new(device, 4096, sys::AMDXDNA_BO_CMD)?;
        let command_map1 = command1.map(4096)?;

        Ok(Self {
            timing: None,
            context: Some(context),
            slots: [
                CommandSlot {
                    command_map: command_map0,
                    command: command0,
                    instructions: instructions0,
                },
                CommandSlot {
                    command_map: command_map1,
                    command: command1,
                    instructions: instructions1,
                },
            ],
            rmsnorm,
            swiglu,
            _pdi: pdi_bo,
            heap,
            geometry,
        })
    }

    pub fn profile_dispatches(&mut self, enabled: bool) {
        self.timing = enabled.then(DispatchTiming::default);
    }

    pub fn take_dispatch_timing(&mut self) -> Option<DispatchTiming> {
        self.timing.as_mut().map(std::mem::take)
    }

    /// Dispatch one 64-token block, using BO handles and their
    /// device address ranges. The caller keeps all bindings resident, and must
    /// synchronize their producers before dispatch and their consumers after it.
    ///
    /// # Safety
    /// The bindings must belong to this DRM client, start at the supplied
    /// addresses and be valid for at least their stated lengths until return.
    pub unsafe fn dispatch(
        &mut self,
        a: (u32, u64, usize),
        w: (u32, u64, usize),
        c: (u32, u64, usize),
    ) -> Result<()> {
        let Geometry::Fixed(k, n) = self.geometry else {
            return Err(XdnaError::InvalidKernel("runtime GEMM shape is missing"));
        };
        let k_tiles = k / Q4_XDNA2_TILE_K;
        let weight_bytes = (n / Q4_XDNA2_TILE_N)
            .checked_mul(k_tiles)
            .and_then(|tiles| tiles.checked_mul(Q4_XDNA2_TILE_BYTES));
        let output_bytes = n.checked_mul(Q4_XDNA2_TILE_M * std::mem::size_of::<f32>());
        if k_tiles
            .checked_mul(Q4_XDNA2_ACTIVATION_TILE_BYTES)
            .is_none_or(|bytes| a.2 < bytes)
            || weight_bytes.is_none_or(|bytes| w.2 < bytes)
            || output_bytes.is_none_or(|bytes| c.2 < bytes)
        {
            return Err(XdnaError::InvalidKernel("GEMM binding is too short"));
        }
        unsafe { self.submit(&[a, w, c], Dispatch::Projection(None)) }
    }

    /// Dispatch one block on a runtime-shaped kernel. The activation BO
    /// begins with the shape record, padded to one activation tile.
    ///
    /// # Safety
    /// All bindings must remain valid as for `dispatch`. The activation header
    /// must agree with `shape` and must be visible to the device.
    pub unsafe fn dispatch_runtime(
        &mut self,
        shape: &RuntimeGemmShape,
        a: (u32, u64, usize),
        w: (u32, u64, usize),
        c: (u32, u64, usize),
    ) -> Result<()> {
        unsafe { self.dispatch_runtime_batch(shape, 1, a, w, c) }
    }

    /// Dispatch consecutive 64-token blocks with one KMQ command.
    ///
    /// # Safety
    /// Each group begins with a shape header and starts on a
    /// [`RuntimeGemmShape::activation_group_stride`] boundary. `blocks` counts 64-token tiles.
    /// All bindings must remain valid and synchronized as for `dispatch`.
    pub unsafe fn dispatch_runtime_batch(
        &mut self,
        shape: &RuntimeGemmShape,
        blocks: usize,
        a: Binding,
        w: Binding,
        c: Binding,
    ) -> Result<()> {
        unsafe { self.dispatch_runtime_batch_with_overlap(shape, blocks, a, w, c, || {}) }
    }

    /// Run host work after submission and before the wait, with one command in flight.
    ///
    /// # Safety
    /// The usual runtime batch binding rules apply. `host_work` must not access
    /// any memory used by the command or unwind before the queue is retired.
    pub unsafe fn dispatch_runtime_batch_with_overlap(
        &mut self,
        shape: &RuntimeGemmShape,
        blocks: usize,
        a: Binding,
        w: Binding,
        c: Binding,
        host_work: impl FnOnce(),
    ) -> Result<()> {
        let Geometry::Runtime(dma) = &self.geometry else {
            return Err(XdnaError::InvalidKernel("runtime GEMM is not configured"));
        };
        if !dma.supports(shape)
            || !(1..=MAX_RUNTIME_GEMM_BLOCKS).contains(&blocks)
            || shape
                .required_activation_bytes(blocks, dma.token_tiles_per_block())
                .is_none_or(|bytes| a.2 < bytes)
            || w.2 < shape.weight_bytes
            || shape
                .output_bytes
                .checked_mul(blocks)
                .is_none_or(|bytes| c.2 < bytes)
        {
            return Err(XdnaError::InvalidKernel("invalid runtime GEMM bindings"));
        }
        unsafe {
            self.submit_with_overlap(
                &[a, w, c],
                Dispatch::Projection(Some((shape, blocks))),
                host_work,
            )
        }
    }

    /// Normalize and quantize 64 rows with the same configured PDI.
    ///
    /// # Safety
    /// The bindings are live on this DRM client. Scratch begins with a
    /// K-element record containing epsilon bits, followed by the packed output.
    pub unsafe fn dispatch_rmsnorm(
        &mut self,
        raw: (u32, u64, usize),
        gamma: (u32, u64, usize),
        scratch: (u32, u64, usize),
    ) -> Result<()> {
        let row_bytes = Q4_XDNA2_RMS_WIDTH * std::mem::size_of::<f32>();
        let packed_bytes = Q4_XDNA2_RMS_WIDTH / Q4_XDNA2_TILE_K * Q4_XDNA2_ACTIVATION_TILE_BYTES;
        if self.rmsnorm.is_none()
            || raw.2 < Q4_XDNA2_TILE_M * row_bytes
            || gamma.2 < row_bytes
            || scratch.2 < row_bytes + packed_bytes
        {
            return Err(XdnaError::InvalidKernel("invalid RMSNorm bindings"));
        }
        unsafe { self.submit(&[raw, gamma, scratch], Dispatch::RmsNorm) }
    }

    /// Submit one 64-token SwiGLU block with three distinct weight bindings.
    ///
    /// # Safety
    /// All bindings must remain live for the device until the command completes.
    pub unsafe fn dispatch_swiglu(
        &mut self,
        activation: Binding,
        gate: Binding,
        output: Binding,
        up: Binding,
        down: Binding,
    ) -> Result<()> {
        let a_bytes = Q4_XDNA2_SWIGLU_WIDTH / Q4_XDNA2_TILE_K * Q4_XDNA2_ACTIVATION_TILE_BYTES;
        let w_bytes = Q4_XDNA2_SWIGLU_WIDTH / Q4_XDNA2_TILE_K
            * (Q4_XDNA2_SWIGLU_HIDDEN / Q4_XDNA2_TILE_N)
            * Q4_XDNA2_TILE_BYTES;
        let c_bytes = Q4_XDNA2_TILE_M * Q4_XDNA2_SWIGLU_WIDTH * std::mem::size_of::<f32>();
        if activation.2 < a_bytes
            || gate.2 < w_bytes
            || up.2 < w_bytes
            || down.2 < w_bytes
            || output.2 < c_bytes
        {
            return Err(XdnaError::InvalidKernel("invalid SwiGLU bindings"));
        }
        unsafe { self.submit(&[activation, gate, output, up, down], Dispatch::SwiGlu) }
    }

    /// Dispatch one Dual-`4×4` batch (Modes 1, 2, or 3) synchronously with host overlap.
    ///
    /// # Safety
    /// All 5 bindings `[scratch, w_l, c_l, w_r, c_r]` must remain valid until return.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_dual_batch_with_overlap(
        &mut self,
        shape: &DualGemmShape,
        blocks: usize,
        a: Binding,
        w_l: Binding,
        c_l: Binding,
        w_r: Binding,
        c_r: Binding,
        host_work: impl FnOnce(),
    ) -> Result<()> {
        let Geometry::Runtime(dma) = &self.geometry else {
            return Err(XdnaError::InvalidKernel("runtime GEMM is not configured"));
        };
        if !dma.supports_dual(shape)
            || !(1..=MAX_RUNTIME_GEMM_BLOCKS).contains(&blocks)
            || shape
                .required_activation_bytes(blocks, dma.token_tiles_per_block())
                .is_none_or(|bytes| a.2 < bytes)
            || w_l.2 < shape.weight_bytes_left
            || w_r.2 < shape.weight_bytes_right
            || c_l.2
                < shape.output_stride_bytes_left * blocks.saturating_sub(1)
                    + shape.left_output_row_bytes()
            || c_r.2
                < shape.output_stride_bytes_right * blocks.saturating_sub(1)
                    + (shape.ns_right as usize * 256 * 4)
        {
            return Err(XdnaError::InvalidKernel("invalid Dual-4x4 GEMM bindings"));
        }
        unsafe {
            self.submit_with_overlap(
                &[a, w_l, c_l, w_r, c_r],
                Dispatch::DualProjection(shape, blocks),
                host_work,
            )
        }
    }

    /// Enqueue one Dual-`4×4` batch into command `slot` (`0..MAX_QUEUE_SLOTS`) without waiting.
    ///
    /// # Safety
    /// All 5 bindings `[scratch, w_l, c_l, w_r, c_r]` must remain valid until `wait_slot` returns.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn submit_dual_batch_slot(
        &mut self,
        slot: usize,
        shape: &DualGemmShape,
        blocks: usize,
        a: Binding,
        w_l: Binding,
        c_l: Binding,
        w_r: Binding,
        c_r: Binding,
    ) -> Result<u64> {
        if slot >= MAX_QUEUE_SLOTS {
            return Err(XdnaError::InvalidKernel("invalid NPU command slot"));
        }
        let Geometry::Runtime(dma) = &self.geometry else {
            return Err(XdnaError::InvalidKernel("runtime GEMM is not configured"));
        };
        if !dma.supports_dual(shape)
            || !(1..=MAX_RUNTIME_GEMM_BLOCKS).contains(&blocks)
            || shape
                .required_activation_bytes(blocks, dma.token_tiles_per_block())
                .is_none_or(|bytes| a.2 < bytes)
            || w_l.2 < shape.weight_bytes_left
            || w_r.2 < shape.weight_bytes_right
            || c_l.2
                < shape.output_stride_bytes_left * blocks.saturating_sub(1)
                    + shape.left_output_row_bytes()
            || c_r.2
                < shape.output_stride_bytes_right * blocks.saturating_sub(1)
                    + (shape.ns_right as usize * 256 * 4)
        {
            return Err(XdnaError::InvalidKernel("invalid Dual-4x4 GEMM bindings"));
        }
        unsafe {
            self.enqueue_slot(
                slot,
                &[a, w_l, c_l, w_r, c_r],
                Dispatch::DualProjection(shape, blocks),
            )
        }
    }

    /// Enqueue one runtime batch into command `slot` (`0..MAX_QUEUE_SLOTS`) without waiting.
    /// Caller must later call [`Self::wait_slot`] with the returned timeline sequence number.
    ///
    /// # Safety
    /// All bindings must remain live and unmodified by CPU/GPU until `wait_slot` returns.
    pub unsafe fn submit_runtime_batch_slot(
        &mut self,
        slot: usize,
        shape: &RuntimeGemmShape,
        blocks: usize,
        a: Binding,
        w: Binding,
        c: Binding,
    ) -> Result<u64> {
        if slot >= MAX_QUEUE_SLOTS {
            return Err(XdnaError::InvalidKernel("invalid NPU command slot"));
        }
        let Geometry::Runtime(dma) = &self.geometry else {
            return Err(XdnaError::InvalidKernel("runtime GEMM is not configured"));
        };
        if !dma.supports(shape)
            || !(1..=MAX_RUNTIME_GEMM_BLOCKS).contains(&blocks)
            || shape
                .required_activation_bytes(blocks, dma.token_tiles_per_block())
                .is_none_or(|bytes| a.2 < bytes)
            || w.2 < shape.weight_bytes
            || shape
                .output_bytes
                .checked_mul(blocks)
                .is_none_or(|bytes| c.2 < bytes)
        {
            return Err(XdnaError::InvalidKernel("invalid runtime GEMM bindings"));
        }
        unsafe {
            self.enqueue_slot(
                slot,
                &[a, w, c],
                Dispatch::Projection(Some((shape, blocks))),
            )
        }
    }

    /// Wait for a previously submitted command slot to complete and verify `ERT_COMPLETED`.
    pub fn wait_slot(&mut self, slot: usize, seq: u64) -> Result<()> {
        if slot >= MAX_QUEUE_SLOTS {
            return Err(XdnaError::InvalidKernel("invalid NPU command slot"));
        }
        let hwctx = self
            .context
            .as_ref()
            .and_then(|c| c.handle)
            .ok_or(XdnaError::InvalidKernel("hardware context is closed"))?;
        let wait_res = self
            .context
            .as_ref()
            .unwrap()
            .completed
            .timeline_wait(seq, WAIT_TIMEOUT_NS);
        if let Err(err) = wait_res {
            let context = self.context.as_mut().unwrap();
            if let Err(source) = context.device.destroy_hwctx(hwctx) {
                return Err(XdnaError::Unquiesced {
                    source: Box::new(source),
                });
            }
            context.handle = None;
            return Err(err);
        }
        let state = unsafe {
            self.slots[slot]
                .command_map
                .as_ptr()
                .cast::<u32>()
                .read_volatile()
        } & ERT_STATE_MASK;
        if state != ERT_COMPLETED {
            return Err(XdnaError::CommandState(state));
        }
        Ok(())
    }

    unsafe fn submit(&mut self, bindings: &[Binding], dispatch: Dispatch<'_>) -> Result<()> {
        unsafe { self.submit_with_overlap(bindings, dispatch, || {}) }
    }

    unsafe fn submit_with_overlap(
        &mut self,
        bindings: &[Binding],
        dispatch: Dispatch<'_>,
        host_work: impl FnOnce(),
    ) -> Result<()> {
        let seq = unsafe { self.enqueue_slot(0, bindings, dispatch)? };
        host_work();
        self.wait_slot(0, seq)
    }

    unsafe fn enqueue_slot(
        &mut self,
        slot: usize,
        bindings: &[Binding],
        dispatch: Dispatch<'_>,
    ) -> Result<u64> {
        let context = self
            .context
            .as_ref()
            .ok_or(XdnaError::InvalidKernel("hardware context is closed"))?;
        let instructions = match dispatch {
            Dispatch::Projection(_) | Dispatch::DualProjection(..) => {
                Some(&self.slots[slot].instructions)
            }
            Dispatch::RmsNorm => self.rmsnorm.as_ref(),
            Dispatch::SwiGlu => self.swiglu.as_ref(),
        }
        .ok_or(XdnaError::InvalidKernel("kernel entry is not configured"))?;
        let token_tiles = self.token_tiles_per_block();
        let (groups, strides) = match dispatch {
            Dispatch::Projection(Some((shape, blocks))) => (
                blocks.div_ceil(token_tiles),
                [
                    shape.activation_group_stride(token_tiles),
                    0,
                    shape.output_bytes * token_tiles,
                    0,
                    0,
                ],
            ),
            Dispatch::DualProjection(shape, blocks) => (
                blocks.div_ceil(token_tiles),
                [
                    shape.activation_group_stride(token_tiles),
                    0,
                    shape.output_stride_bytes_left * token_tiles,
                    0,
                    shape.output_stride_bytes_right * token_tiles,
                ],
            ),
            _ => (1, [0; 5]),
        };
        let record_bytes = instructions.bytes as usize - TXN_HEADER_BYTES;
        let txn_bytes = TXN_HEADER_BYTES + record_bytes * groups;
        let patch_start = self.timing.as_ref().map(|_| Instant::now());
        let mut heap_map = self.heap.mapping()?;
        let scratch =
            &mut heap_map.as_mut_slice()[instructions.offset..instructions.offset + txn_bytes];
        match (&self.geometry, dispatch) {
            (Geometry::Runtime(dma), Dispatch::Projection(Some((shape, blocks)))) => {
                dma.patch(scratch, shape, token_tiles.min(blocks), 0);
                scratch[8..12]
                    .copy_from_slice(&(instructions.operations * groups as u32).to_le_bytes());
                scratch[12..16].copy_from_slice(&(txn_bytes as u32).to_le_bytes());
                for group in 1..groups {
                    scratch.copy_within(
                        TXN_HEADER_BYTES..instructions.bytes as usize,
                        TXN_HEADER_BYTES + group * record_bytes,
                    );
                }
                if groups > 1 && blocks % token_tiles != 0 {
                    dma.patch(
                        scratch,
                        shape,
                        blocks % token_tiles,
                        (groups - 1) * record_bytes,
                    );
                }
            }
            (Geometry::Runtime(dma), Dispatch::DualProjection(shape, blocks)) => {
                dma.patch_dual(scratch, shape, token_tiles.min(blocks), 0);
                scratch[8..12]
                    .copy_from_slice(&(instructions.operations * groups as u32).to_le_bytes());
                scratch[12..16].copy_from_slice(&(txn_bytes as u32).to_le_bytes());
                for group in 1..groups {
                    scratch.copy_within(
                        TXN_HEADER_BYTES..instructions.bytes as usize,
                        TXN_HEADER_BYTES + group * record_bytes,
                    );
                }
                if groups > 1 && blocks % token_tiles != 0 {
                    dma.patch_dual(
                        scratch,
                        shape,
                        blocks % token_tiles,
                        (groups - 1) * record_bytes,
                    );
                }
            }
            _ => {}
        }
        for patch in &instructions.patches {
            let (_, base, bytes) = bindings[patch.binding];
            let offset = match (&self.geometry, dispatch) {
                (Geometry::Runtime(dma), Dispatch::Projection(Some((shape, _)))) => {
                    dma.binding_offset(shape, patch.binding, patch.addend)
                }
                (Geometry::Runtime(dma), Dispatch::DualProjection(shape, _)) => {
                    dma.binding_offset_dual(shape, patch.binding, patch.addend)
                }
                _ => patch.addend,
            };
            for group in 0..groups {
                let addend = offset
                    .checked_add((group * strides.get(patch.binding).copied().unwrap_or(0)) as u64)
                    .filter(|&addend| addend < bytes as u64)
                    .ok_or(XdnaError::InvalidKernel("DMA address exceeds its binding"))?;
                let address = base
                    .checked_add(addend)
                    .and_then(|addr| addr.checked_add(DDR_APERTURE_OFFSET))
                    .ok_or(XdnaError::InvalidKernel("DMA address overflow"))?;
                let offset = patch.offset + group * record_bytes;
                scratch[offset..offset + 8].copy_from_slice(&address.to_le_bytes());
            }
        }
        drop(heap_map);
        if let Some((timing, start)) = self.timing.as_mut().zip(patch_start) {
            timing.dma_patch += start.elapsed();
        }
        let sync_start = self.timing.as_ref().map(|_| Instant::now());
        instructions.bo.sync_to_device(txn_bytes)?;
        if let Some((timing, start)) = self.timing.as_mut().zip(sync_start) {
            timing.instruction_sync += start.elapsed();
        }
        let payload = [
            1u32,
            instructions.address as u32,
            (instructions.address >> 32) as u32,
            txn_bytes as u32,
            0,
            3,
            0,
        ];
        const ERT_CU: u32 = 3;
        let header =
            (ERT_CU << 28) | (ERT_START_NPU << 23) | ((payload.len() as u32) << 12) | ERT_NEW;
        let cmd_handle = self.slots[slot].command.handle;
        let inst_handle = instructions.bo.handle;
        let packet = self.slots[slot].command_map.as_mut_slice();
        for (bytes, word) in packet
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(std::iter::once(header).chain(payload))
        {
            bytes.copy_from_slice(&word.to_le_bytes());
        }

        let mut handles = [0u32; 6];
        handles[0] = inst_handle;
        let mut handle_count = 1;
        for &(handle, _, _) in bindings {
            if !handles[..handle_count].contains(&handle) {
                handles[handle_count] = handle;
                handle_count += 1;
            }
        }
        let mut submit = sys::amdxdna_drm_exec_cmd {
            hwctx: context
                .handle
                .ok_or(XdnaError::InvalidKernel("hardware context is closed"))?,
            cmd_handles: u64::from(cmd_handle),
            args: handles.as_ptr() as u64,
            cmd_count: 1,
            arg_count: handle_count as u32,
            ..Default::default()
        };
        context.device.exec_cmd(&mut submit)
    }
}
