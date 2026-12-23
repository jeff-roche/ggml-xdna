//! WP-22 G22A simultaneous GPU + NPU contention, PPT power, and clock-scaling microbench.

use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use ash::vk;
use half::f16;
use q4_xdna2_abi::{
    ActivationFormat, Bfp16Xdna2Tile, Q4Xdna2Bfp16Block, Q4Xdna2GemmControl, Q4Xdna2SuperBlock,
    Q4Xdna2Tile, BFP16_XDNA2_TILE_BYTES, Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION,
    Q4_XDNA2_ACTIVATION_FP_VERSION, Q4_XDNA2_TILE_BYTES, Q4_XDNA2_TILE_M, Q4_XDNA2_TILE_N,
    Q4_XDNA2_V3_TILE_BYTES, Q4_XDNA2_V3_TILE_K,
};
use rayon::prelude::*;
use xdna_driver::gemm::{ArrayWeights, GemmHeap};
use xdna_driver::{GemmKernel, RuntimeGemmShape, SharedBo, XdnaDevice};

use crate::VkContext;

const GEMM_SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gemm_concurrent.spv"));

fn find_ppt_path() -> Option<std::path::PathBuf> {
    for entry in std::fs::read_dir("/sys/class/hwmon").ok()?.flatten() {
        let dir = entry.path();
        if std::fs::read_to_string(dir.join("name"))
            .map(|s| s.trim() == "amdgpu")
            .unwrap_or(false)
        {
            for cand in ["power1_average", "power1_input"] {
                let p = dir.join(cand);
                if p.exists() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn read_gpu_sclk_mhz() -> Option<u32> {
    for entry in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
        let p = entry.path().join("device/pp_dpm_sclk");
        if let Ok(txt) = std::fs::read_to_string(&p) {
            for line in txt.lines() {
                if line.contains('*') {
                    for tok in line.split_whitespace() {
                        if let Some(mhz) = tok.strip_suffix("Mhz") {
                            if let Ok(v) = mhz.parse::<u32>() {
                                return Some(v);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

struct TelemetrySample {
    avg_ppt_w: f64,
    avg_sclk_mhz: f64,
    avg_mpnpu_mhz: f64,
    avg_hclk_mhz: f64,
}

fn sample_while<F, R>(xdna: &Arc<XdnaDevice>, f: F) -> (R, TelemetrySample)
where
    F: FnOnce() -> R,
{
    let stop = Arc::new(AtomicBool::new(false));
    let stop_t = Arc::clone(&stop);
    let xdna_t = Arc::clone(xdna);
    let ppt_path = find_ppt_path();
    let sampler = std::thread::spawn(move || {
        let mut ppts = Vec::new();
        let mut sclks = Vec::new();
        let mut mpnpus = Vec::new();
        let mut hclks = Vec::new();
        while !stop_t.load(Ordering::Relaxed) {
            if let Some(ref p) = ppt_path {
                if let Ok(s) = std::fs::read_to_string(p) {
                    if let Ok(uw) = s.trim().parse::<u64>() {
                        ppts.push(uw as f64 / 1e6);
                    }
                }
            }
            if let Some(mhz) = read_gpu_sclk_mhz() {
                sclks.push(mhz as f64);
            }
            if let Ok(clk) = xdna_t.query_clocks() {
                mpnpus.push(clk.mp_npu_clock.freq_mhz as f64);
                hclks.push(clk.h_clock.freq_mhz as f64);
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let avg = |v: &[f64]| {
            if v.is_empty() {
                0.0
            } else {
                v.iter().sum::<f64>() / v.len() as f64
            }
        };
        TelemetrySample {
            avg_ppt_w: avg(&ppts),
            avg_sclk_mhz: avg(&sclks),
            avg_mpnpu_mhz: avg(&mpnpus),
            avg_hclk_mhz: avg(&hclks),
        }
    });
    let res = f();
    stop.store(true, Ordering::Relaxed);
    let tel = sampler.join().unwrap();
    (res, tel)
}

struct VkGemmRunner {
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    dsl: vk::DescriptorSetLayout,
    pl: vk::PipelineLayout,
    pipe: vk::Pipeline,
    shader: vk::ShaderModule,
    dp: vk::DescriptorPool,
    ds: vk::DescriptorSet,
    buf_a: vk::Buffer,
    mem_a: vk::DeviceMemory,
    buf_b: vk::Buffer,
    mem_b: vk::DeviceMemory,
    buf_c: vk::Buffer,
    mem_c: vk::DeviceMemory,
    ptr_c: *const f32,
    max_m: usize,
    max_k: usize,
    max_n: usize,
}

unsafe impl Send for VkGemmRunner {}

impl VkGemmRunner {
    fn new(vk_ctx: &VkContext, max_m: usize, max_k: usize, max_n: usize) -> Result<Self, String> {
        let dev = vk_ctx.device.clone();
        let alloc_buf = |bytes: u64| -> Result<(vk::Buffer, vk::DeviceMemory, *mut f32), String> {
            let bci = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buf = unsafe { dev.create_buffer(&bci, None) }
                .map_err(|e| format!("create_buffer: {e}"))?;
            let req = unsafe { dev.get_buffer_memory_requirements(buf) };
            let mai = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(vk_ctx.host_visible_mem_type);
            let mem = unsafe { dev.allocate_memory(&mai, None) }
                .map_err(|e| format!("alloc_mem: {e}"))?;
            unsafe { dev.bind_buffer_memory(buf, mem, 0) }.map_err(|e| format!("bind_mem: {e}"))?;
            let ptr = unsafe { dev.map_memory(mem, 0, bytes, vk::MemoryMapFlags::empty()) }
                .map_err(|e| format!("map_mem: {e}"))? as *mut f32;
            Ok((buf, mem, ptr))
        };

        let (buf_a, mem_a, ptr_a) = alloc_buf((max_m * max_k * 4) as u64)?;
        let (buf_b, mem_b, ptr_b) = alloc_buf((max_n * max_k * 4) as u64)?;
        let (buf_c, mem_c, ptr_c) = alloc_buf((max_m * max_n * 4) as u64)?;

        unsafe {
            let sa = std::slice::from_raw_parts_mut(ptr_a, max_m * max_k);
            let sb = std::slice::from_raw_parts_mut(ptr_b, max_n * max_k);
            sa.par_iter_mut().enumerate().for_each(|(i, v)| {
                *v = (((i.wrapping_mul(2654435761) >> 16) & 0xff) as f32 - 128.0) * 0.005;
            });
            sb.par_iter_mut().enumerate().for_each(|(i, v)| {
                *v = (((i.wrapping_mul(2246822519) >> 16) & 0xff) as f32 - 128.0) * 0.005;
            });
        }

        let words: Vec<u32> = GEMM_SHADER_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let shader = unsafe {
            dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
        }
        .map_err(|e| format!("shader: {e}"))?;

        let bindings = [0u32, 1, 2].map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let dsl = unsafe {
            dev.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("dsl: {e}"))?;

        let pc_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(12)];
        let dsls = [dsl];
        let pl = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&dsls)
                    .push_constant_ranges(&pc_range),
                None,
            )
        }
        .map_err(|e| format!("pl: {e}"))?;

        let entry = CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(&entry);
        let pipe = unsafe {
            dev.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(pl)],
                None,
            )
        }
        .map_err(|(_, e)| format!("pipe: {e}"))?[0];

        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(3)];
        let dp = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("dp: {e}"))?;
        let ds = unsafe {
            dev.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(dp)
                    .set_layouts(&dsls),
            )
        }
        .map_err(|e| format!("ds: {e}"))?[0];

        let bi_a = [vk::DescriptorBufferInfo::default()
            .buffer(buf_a)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let bi_b = [vk::DescriptorBufferInfo::default()
            .buffer(buf_b)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let bi_c = [vk::DescriptorBufferInfo::default()
            .buffer(buf_c)
            .offset(0)
            .range(vk::WHOLE_SIZE)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&bi_a),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&bi_b),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&bi_c),
        ];
        unsafe { dev.update_descriptor_sets(&writes, &[]) };

        Ok(Self {
            device: dev,
            queue: vk_ctx.queue,
            cmd_pool: vk_ctx.cmd_pool,
            dsl,
            pl,
            pipe,
            shader,
            dp,
            ds,
            buf_a,
            mem_a,
            buf_b,
            mem_b,
            buf_c,
            mem_c,
            ptr_c,
            max_m,
            max_k,
            max_n,
        })
    }

    fn dispatch(&self, m: usize, k: usize, n: usize) -> Result<f64, String> {
        let cmd = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("alloc cmd: {e}"))?[0];

        let pc = [m as u32, n as u32, k as u32];
        let pc_bytes: [u8; 12] = unsafe { std::mem::transmute(pc) };
        let t0 = Instant::now();
        unsafe {
            self.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default()
                        .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("begin: {e}"))?;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pl,
                0,
                &[self.ds],
                &[],
            );
            self.device.cmd_push_constants(
                cmd,
                self.pl,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &pc_bytes,
            );
            self.device
                .cmd_dispatch(cmd, (n as u32).div_ceil(32), (m as u32).div_ceil(32), 1);
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end: {e}"))?;

            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("fence: {e}"))?;
            let cmds = [cmd];
            let submits = [vk::SubmitInfo::default().command_buffers(&cmds)];
            self.device
                .queue_submit(self.queue, &submits, fence)
                .map_err(|e| format!("submit: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("wait: {e}"))?;
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &cmds);
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn verify_finite(&self, m: usize, n: usize) -> bool {
        let s = unsafe { std::slice::from_raw_parts(self.ptr_c, m * n) };
        s.iter().step_by(64).all(|v| v.is_finite()) && s[0].is_finite()
    }
}

impl Drop for VkGemmRunner {
    fn drop(&mut self) {
        let _ = (self.max_m, self.max_k, self.max_n);
        unsafe {
            self.device.destroy_pipeline(self.pipe, None);
            self.device.destroy_pipeline_layout(self.pl, None);
            self.device.destroy_shader_module(self.shader, None);
            self.device.destroy_descriptor_pool(self.dp, None);
            self.device.destroy_descriptor_set_layout(self.dsl, None);
            for (b, m) in [
                (self.buf_a, self.mem_a),
                (self.buf_b, self.mem_b),
                (self.buf_c, self.mem_c),
            ] {
                self.device.unmap_memory(m);
                self.device.destroy_buffer(b, None);
                self.device.free_memory(m, None);
            }
        }
    }
}

pub fn run_concurrent_bench(catalog_dir: &Path) -> Result<(), String> {
    let manifest_bytes = std::fs::read(catalog_dir.join("catalog.json"))
        .map_err(|e| format!("read catalog.json: {e}"))?;
    let catalog: serde_json::Value =
        serde_json::from_slice(&manifest_bytes).map_err(|e| format!("parse catalog.json: {e}"))?;
    let act_ver = catalog["activation_tile_version"]
        .as_u64()
        .ok_or("missing activation_tile_version")? as u32;
    let format = match act_ver {
        Q4_XDNA2_ACTIVATION_FP_VERSION => ActivationFormat::Bfp16,
        Q4_XDNA2_ACTIVATION_FP_ROW_SLICE_VERSION => ActivationFormat::Bfp16RowSlice,
        other => return Err(format!("unsupported activation_tile_version {other}")),
    };
    let rt = &catalog["runtime_gemm"];
    let weight_mode = match rt["weight_mode"].as_str() {
        None => ArrayWeights::Q4,
        Some("q4v3") => ArrayWeights::Q4V3,
        Some("bfp16") => ArrayWeights::Bfp16,
        Some(other) => return Err(format!("unsupported weight_mode {other}")),
    };
    let pdi = std::fs::read(catalog_dir.join(rt["pdi"].as_str().ok_or("missing pdi")?))
        .map_err(|e| format!("read pdi: {e}"))?;
    let insts = std::fs::read(catalog_dir.join(rt["insts"].as_str().ok_or("missing insts")?))
        .map_err(|e| format!("read insts: {e}"))?;

    let xdna = Arc::new(XdnaDevice::open_default().map_err(|e| format!("open xdna: {e}"))?);
    let vk_ctx = VkContext::new()?;
    let heap = Arc::new(GemmHeap::new(&xdna).map_err(|e| format!("GemmHeap: {e}"))?);
    let mut kernel = match weight_mode {
        ArrayWeights::Q4 => {
            GemmKernel::with_array_heap_for_format(heap, 8, 8, &pdi, &insts, format)
        }
        ArrayWeights::Bfp16 | ArrayWeights::Q4V3 => {
            GemmKernel::with_specialized_array_heap_for_format(
                heap,
                &pdi,
                &insts,
                format,
                weight_mode,
            )
        }
        _ => unreachable!(),
    }
    .map_err(|e| format!("GemmKernel init: {e}"))?;
    let token_tiles = kernel.token_tiles_per_block();

    let m = 512usize;
    let max_k = 5120usize;
    let max_n = 17408usize;
    let blocks = m / Q4_XDNA2_TILE_M;

    let make_shape = |k: usize, n: usize| match weight_mode {
        ArrayWeights::Bfp16 => {
            RuntimeGemmShape::for_bfp16_weights_with_format(k, n, format).unwrap()
        }
        ArrayWeights::Q4V3 => RuntimeGemmShape::for_q4v3_weights_with_format(k, n, format).unwrap(),
        ArrayWeights::Q4 => RuntimeGemmShape::for_format(k, n, 8, format).unwrap(),
        _ => unreachable!(),
    };

    let max_shape = make_shape(max_k, max_n);
    let max_a = max_shape
        .required_activation_bytes(blocks, token_tiles)
        .unwrap();
    let mut a_bo = SharedBo::new(&xdna, max_a).map_err(|e| format!("a_bo: {e}"))?;
    let mut w_bo =
        SharedBo::new(&xdna, max_shape.weight_bytes()).map_err(|e| format!("w_bo: {e}"))?;
    let c_bo = SharedBo::new(&xdna, m * max_n * 4).map_err(|e| format!("c_bo: {e}"))?;

    // Populate non-zero finite weights & activations for NPU.
    a_bo.as_bytes_mut().fill(0x11);
    match weight_mode {
        ArrayWeights::Bfp16 => {
            let tiles = unsafe {
                std::slice::from_raw_parts_mut(
                    w_bo.as_bytes_mut().as_mut_ptr().cast::<Bfp16Xdna2Tile>(),
                    (max_k / 64) * (max_n / 64),
                )
            };
            for t in tiles.iter_mut() {
                for b in t.blocks.iter_mut() {
                    *b = Q4Xdna2Bfp16Block::pack(&[0.05f32; 8]).unwrap();
                }
            }
        }
        ArrayWeights::Q4V3 => {
            let sbs = unsafe {
                std::slice::from_raw_parts_mut(
                    w_bo.as_bytes_mut().as_mut_ptr().cast::<Q4Xdna2SuperBlock>(),
                    (max_k / Q4_XDNA2_V3_TILE_K) * (max_n / Q4_XDNA2_TILE_N),
                )
            };
            let d = f16::from_f32(0.005).to_bits();
            for sb in sbs.iter_mut() {
                *sb = Q4Xdna2SuperBlock::zeroed();
                for r in 0..64 {
                    sb.set_row_params(r, d, d, &[10; 8], &[5; 8]);
                }
                sb.qweights.fill(0x55);
            }
        }
        ArrayWeights::Q4 => {
            let tiles = unsafe {
                std::slice::from_raw_parts_mut(
                    w_bo.as_bytes_mut().as_mut_ptr().cast::<Q4Xdna2Tile>(),
                    (max_k / 64) * (max_n / 64),
                )
            };
            let d = f16::from_f32(0.005).to_bits();
            for t in tiles.iter_mut() {
                *t = Q4Xdna2Tile::zeroed();
                for r in 0..64 {
                    t.set_q4_0_scale(r, 0, d);
                    t.set_q4_0_scale(r, 1, d);
                }
                t.qweights.fill(0x55);
            }
        }
        _ => unreachable!(),
    }
    w_bo.sync_to_device().map_err(|e| format!("w sync: {e}"))?;

    let gpu = VkGemmRunner::new(&vk_ctx, m, max_k, max_n)?;
    println!(
        "[G22A] Concurrent GPU + NPU Contention Microbench (catalog={}, weights={weight_mode:?}, M={m})",
        catalog_dir.display()
    );

    let iters = 20usize;
    for &(k, n) in &[(5120usize, 5120usize), (5120usize, 17408usize)] {
        let shape = make_shape(k, n);
        let req_a = shape
            .required_activation_bytes(blocks, token_tiles)
            .unwrap();
        let group_stride = shape.activation_group_stride(token_tiles);
        for (g, local) in (0..blocks).step_by(token_tiles).enumerate() {
            let tiles = (blocks - local).min(token_tiles);
            let mut ctrl = shape.control();
            ctrl.reserved[0] = (tiles - 1) as u32;
            unsafe {
                a_bo.as_bytes_mut()[g * group_stride..]
                    .as_mut_ptr()
                    .cast::<Q4Xdna2GemmControl>()
                    .write(ctrl);
            }
        }
        a_bo.sync_prefix_to_device(req_a)
            .map_err(|e| format!("a sync: {e}"))?;

        let w_bytes = match weight_mode {
            ArrayWeights::Bfp16 => (k / 64) * (n / 64) * BFP16_XDNA2_TILE_BYTES,
            ArrayWeights::Q4V3 => (k / 64) * (n / 64) * Q4_XDNA2_V3_TILE_BYTES,
            ArrayWeights::Q4 => (k / 64) * (n / 64) * Q4_XDNA2_TILE_BYTES,
            _ => unreachable!(),
        };
        let a_bind = (a_bo.binding().0, a_bo.binding().1, req_a);
        let w_bind = (w_bo.binding().0, w_bo.binding().1, w_bytes);
        let c_bind = (c_bo.binding().0, c_bo.binding().1, m * n * 4);

        // Warmup
        let _ = gpu.dispatch(m, k, n)?;
        unsafe { kernel.dispatch_runtime_batch(&shape, blocks, a_bind, w_bind, c_bind) }
            .map_err(|e| format!("npu warmup: {e}"))?;

        // 1. Isolated GPU
        let (gpu_ms, gpu_tel) = sample_while(&xdna, || {
            let mut s = 0.0;
            for _ in 0..iters {
                s += gpu.dispatch(m, k, n).unwrap();
            }
            s / iters as f64
        });

        // 2. Isolated NPU
        let (npu_ms, npu_tel) = sample_while(&xdna, || {
            let t0 = Instant::now();
            for _ in 0..iters {
                unsafe {
                    kernel
                        .dispatch_runtime_batch(&shape, blocks, a_bind, w_bind, c_bind)
                        .unwrap();
                }
            }
            t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
        });

        // 3. Concurrent GPU || NPU (synchronized start on every iteration)
        let ((conc_ms, conc_gpu_ms, conc_npu_ms), conc_tel) = sample_while(&xdna, || {
            let start_bar = Barrier::new(2);
            let end_bar = Barrier::new(2);
            std::thread::scope(|s| {
                let npu_handle = s.spawn(|| {
                    let mut sum = 0.0;
                    for _ in 0..iters {
                        start_bar.wait();
                        let t0 = Instant::now();
                        unsafe {
                            kernel
                                .dispatch_runtime_batch(&shape, blocks, a_bind, w_bind, c_bind)
                                .unwrap();
                        }
                        sum += t0.elapsed().as_secs_f64() * 1000.0;
                        end_bar.wait();
                    }
                    sum / iters as f64
                });
                let mut wall_sum = 0.0;
                let mut g_sum = 0.0;
                for _ in 0..iters {
                    start_bar.wait();
                    let t0 = Instant::now();
                    g_sum += gpu.dispatch(m, k, n).unwrap();
                    end_bar.wait();
                    wall_sum += t0.elapsed().as_secs_f64() * 1000.0;
                }
                let n_avg = npu_handle.join().unwrap();
                (wall_sum / iters as f64, g_sum / iters as f64, n_avg)
            })
        });

        // Verify both outputs are finite
        c_bo.sync_from_device()
            .map_err(|e| format!("c sync: {e}"))?;
        let c_out =
            unsafe { std::slice::from_raw_parts(c_bo.as_bytes().as_ptr().cast::<f32>(), m * n) };
        if !c_out.iter().step_by(64).all(|v| v.is_finite()) || !gpu.verify_finite(m, n) {
            return Err(format!("nonfinite output on {k}x{n}"));
        }

        let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
        let gpu_tops = flops / (gpu_ms / 1000.0 * 1e12);
        let npu_tops = flops / (npu_ms / 1000.0 * 1e12);
        let conc_tops = (2.0 * flops) / (conc_ms / 1000.0 * 1e12);
        let speedup_vs_max = conc_tops / gpu_tops.max(npu_tops);
        let overlap_eff = (gpu_ms + npu_ms) / conc_ms;
        let npu_slowdown = (conc_npu_ms / npu_ms - 1.0) * 100.0;
        let gpu_slowdown = (conc_gpu_ms / gpu_ms - 1.0) * 100.0;

        println!("\n=== Shape {k}x{n} M={m} ({iters} warm iters) ===");
        println!(
            "  Isolated GPU  : {gpu_ms:7.3} ms ({gpu_tops:5.2} TOPS) | PPT={:.1}W sclk={:.0} MHz",
            gpu_tel.avg_ppt_w, gpu_tel.avg_sclk_mhz
        );
        println!("  Isolated NPU  : {npu_ms:7.3} ms ({npu_tops:5.2} TOPS) | PPT={:.1}W MP-NPU={:.0} MHz H-Clk={:.0} MHz", npu_tel.avg_ppt_w, npu_tel.avg_mpnpu_mhz, npu_tel.avg_hclk_mhz);
        println!("  Concurrent    : {conc_ms:7.3} ms ({conc_tops:5.2} TOPS combined) | GPU={conc_gpu_ms:.3}ms ({gpu_slowdown:+.1}%) NPU={conc_npu_ms:.3}ms ({npu_slowdown:+.1}%)");
        println!(
            "  Clocks & PPT  : PPT={:.1}W sclk={:.0} MHz MP-NPU={:.0} MHz H-Clk={:.0} MHz",
            conc_tel.avg_ppt_w,
            conc_tel.avg_sclk_mhz,
            conc_tel.avg_mpnpu_mhz,
            conc_tel.avg_hclk_mhz
        );
        println!("  G22A Metrics  : combined/max(GPU,NPU) = {speedup_vs_max:.3}x | overlap (T_g+T_n)/T_c = {overlap_eff:.3}x");
    }
    Ok(())
}
