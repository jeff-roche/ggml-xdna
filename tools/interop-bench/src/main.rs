mod concurrent;
mod probe;
mod telemetry;

use std::ffi::{CStr, CString};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::Arc;
use std::time::Instant;

use ash::khr;
use ash::vk;
use xdna_driver::{
    BoWindowManager, DrmSyncobj, PowerMode, SlabKey, XdnaDevice, DEFAULT_MAX_BO_BYTES,
};

const FILL_SHADER_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fill_pattern.spv"));
const PATTERN_SEED: u32 = 0xA5A5_5A5A;
const CHECK_U32_COUNT: u32 = 1024 * 1024; // 4 MiB checked element-by-element

struct VkSlab {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    dmabuf_fd: OwnedFd,
    size: u64,
}

struct VkContext {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    ext_mem_fd: khr::external_memory_fd::Device,
    ext_sem_fd: khr::external_semaphore_fd::Device,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    host_visible_mem_type: u32,
}

impl VkContext {
    fn new() -> Result<Self, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("ash::Entry::load: {e}"))?;

        let app_name = CString::new("interop-bench").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 0, 1, 0))
            .api_version(vk::API_VERSION_1_2);

        let create_info = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(|e| format!("vkCreateInstance: {e}"))?;

        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("vkEnumeratePhysicalDevices: {e}"))?;

        let mut chosen = None;
        for pd in physical_devices {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            let qf_props = unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let compute_qf = qf_props
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE));
            if let Some(qf) = compute_qf {
                let is_amd = props.vendor_id == 0x1002;
                if is_amd || chosen.is_none() {
                    chosen = Some((pd, qf as u32, name));
                    if is_amd {
                        break;
                    }
                }
            }
        }

        let (physical_device, queue_family_index, dev_name) =
            chosen.ok_or_else(|| "no Vulkan compute device found".to_string())?;
        println!("[Vulkan] Selected device: {dev_name} (queue_family={queue_family_index})");

        let queue_priorities = [1.0f32];
        let queue_create_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&queue_priorities);

        let dev_exts = [
            khr::external_memory_fd::NAME.as_ptr(),
            ash::ext::external_memory_dma_buf::NAME.as_ptr(),
            khr::external_semaphore_fd::NAME.as_ptr(),
        ];

        let dev_create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_create_info))
            .enabled_extension_names(&dev_exts);

        let device = unsafe { instance.create_device(physical_device, &dev_create_info, None) }
            .map_err(|e| format!("vkCreateDevice: {e}"))?;

        let ext_mem_fd = khr::external_memory_fd::Device::new(&instance, &device);
        let ext_sem_fd = khr::external_semaphore_fd::Device::new(&instance, &device);
        let queue = unsafe { device.get_device_queue(queue_family_index, 0) };

        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(|e| format!("vkCreateCommandPool: {e}"))?;

        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let desired =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let host_visible_mem_type = (0..mem_props.memory_type_count)
            .find(|&i| {
                mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(desired)
            })
            .ok_or_else(|| "no HOST_VISIBLE | HOST_COHERENT Vulkan memory type".to_string())?;

        Ok(Self {
            _entry: entry,
            instance,
            device,
            ext_mem_fd,
            ext_sem_fd,
            physical_device,
            queue,
            cmd_pool,
            host_visible_mem_type,
        })
    }

    fn alloc_dmabuf_slab(&self, size: u64) -> Result<VkSlab, String> {
        let mut ext_buf_info = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);

        let buf_info = vk::BufferCreateInfo::default()
            .push_next(&mut ext_buf_info)
            .size(size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = unsafe { self.device.create_buffer(&buf_info, None) }
            .map_err(|e| format!("vkCreateBuffer({size}): {e}"))?;

        let mem_reqs = unsafe { self.device.get_buffer_memory_requirements(buffer) };

        let mem_props = unsafe {
            self.instance
                .get_physical_device_memory_properties(self.physical_device)
        };
        let desired =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mem_type_idx = (0..mem_props.memory_type_count)
            .find(|&i| {
                (mem_reqs.memory_type_bits & (1 << i)) != 0
                    && mem_props.memory_types[i as usize]
                        .property_flags
                        .contains(desired)
            })
            .unwrap_or(self.host_visible_mem_type);

        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated_alloc = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);

        let alloc_info = vk::MemoryAllocateInfo::default()
            .push_next(&mut export_alloc)
            .push_next(&mut dedicated_alloc)
            .allocation_size(mem_reqs.size)
            .memory_type_index(mem_type_idx);

        let memory = unsafe { self.device.allocate_memory(&alloc_info, None) }
            .map_err(|e| format!("vkAllocateMemory({size}): {e}"))?;

        unsafe { self.device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("vkBindBufferMemory: {e}"))?;

        let fd_info = vk::MemoryGetFdInfoKHR::default()
            .memory(memory)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let raw_fd = unsafe { self.ext_mem_fd.get_memory_fd(&fd_info) }
            .map_err(|e| format!("vkGetMemoryFdKHR: {e}"))?;
        let dmabuf_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

        Ok(VkSlab {
            buffer,
            memory,
            dmabuf_fd,
            size,
        })
    }

    fn free_slab(&self, slab: VkSlab) {
        drop(slab.dmabuf_fd);
        unsafe {
            self.device.destroy_buffer(slab.buffer, None);
            self.device.free_memory(slab.memory, None);
        }
    }

    /// Writes `data[i] = i ^ seed` for `i in 0..count` via Vulkan compute shader.
    fn run_fill_shader(&self, buffer: vk::Buffer, count: u32, seed: u32) -> Result<(), String> {
        let spv_words: Vec<u32> = FILL_SHADER_SPV
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let module_info = vk::ShaderModuleCreateInfo::default().code(&spv_words);
        let shader_module = unsafe { self.device.create_shader_module(&module_info, None) }
            .map_err(|e| format!("vkCreateShaderModule: {e}"))?;

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE);
        let dsl_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));
        let dsl = unsafe { self.device.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| format!("vkCreateDescriptorSetLayout: {e}"))?;

        let pc_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(8);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&dsl))
            .push_constant_ranges(std::slice::from_ref(&pc_range));
        let pipeline_layout = unsafe { self.device.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| format!("vkCreatePipelineLayout: {e}"))?;

        let entry_name = CString::new("main").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(&entry_name);
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout);
        let pipeline = unsafe {
            self.device
                .create_compute_pipelines(vk::PipelineCache::null(), &[cp_info], None)
        }
        .map_err(|(_, e)| format!("vkCreateComputePipelines: {e}"))?[0];

        let pool_size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1);
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(std::slice::from_ref(&pool_size));
        let desc_pool = unsafe { self.device.create_descriptor_pool(&dp_info, None) }
            .map_err(|e| format!("vkCreateDescriptorPool: {e}"))?;

        let ds_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(std::slice::from_ref(&dsl));
        let desc_set = unsafe { self.device.allocate_descriptor_sets(&ds_alloc) }
            .map_err(|e| format!("vkAllocateDescriptorSets: {e}"))?[0];

        let buf_desc = vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range((count as u64) * 4);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&buf_desc));
        unsafe { self.device.update_descriptor_sets(&[write], &[]) };

        let cb_alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&cb_alloc) }
            .map_err(|e| format!("vkAllocateCommandBuffers: {e}"))?[0];

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| format!("vkBeginCommandBuffer: {e}"))?;
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipeline_layout,
                0,
                &[desc_set],
                &[],
            );
            let push_bytes: [u8; 8] = [
                count.to_le_bytes()[0],
                count.to_le_bytes()[1],
                count.to_le_bytes()[2],
                count.to_le_bytes()[3],
                seed.to_le_bytes()[0],
                seed.to_le_bytes()[1],
                seed.to_le_bytes()[2],
                seed.to_le_bytes()[3],
            ];
            self.device.cmd_push_constants(
                cmd,
                pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push_bytes,
            );
            let groups = count.div_ceil(256);
            self.device.cmd_dispatch(cmd, groups, 1, 1);

            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::MEMORY_READ);
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("vkEndCommandBuffer: {e}"))?;
        }

        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| format!("vkCreateFence: {e}"))?;
        unsafe {
            self.device
                .queue_submit(self.queue, &[submit], fence)
                .map_err(|e| format!("vkQueueSubmit: {e}"))?;
            self.device
                .wait_for_fences(&[fence], true, u64::MAX)
                .map_err(|e| format!("vkWaitForFences: {e}"))?;

            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &[cmd]);
            self.device.destroy_descriptor_pool(desc_pool, None);
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_pipeline_layout(pipeline_layout, None);
            self.device.destroy_descriptor_set_layout(dsl, None);
            self.device.destroy_shader_module(shader_module, None);
        }

        Ok(())
    }

    /// Benchmarks Vulkan -> amdxdna (drm_syncobj) -> Vulkan fence handoff latency.
    fn bench_syncobj_handoff(&self, xdna: &XdnaDevice, iters: usize) -> Result<f64, String> {
        let mut export_sem_info = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut export_sem_info);
        let vk_to_xdna_sem = unsafe { self.device.create_semaphore(&sem_info, None) }
            .map_err(|e| format!("vkCreateSemaphore(export): {e}"))?;
        let xdna_to_vk_sem = unsafe {
            self.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .map_err(|e| format!("vkCreateSemaphore(import): {e}"))?;

        let fence = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .map_err(|e| format!("vkCreateFence: {e}"))?;

        let xdna_wait_obj = DrmSyncobj::create(xdna.as_raw_fd(), false)
            .map_err(|e| format!("DrmSyncobj::create(wait): {e}"))?;
        let xdna_sig_obj = DrmSyncobj::create(xdna.as_raw_fd(), false)
            .map_err(|e| format!("DrmSyncobj::create(sig): {e}"))?;

        let warmup = 5;
        let mut samples_ms = Vec::with_capacity(iters);

        for iter in 0..(warmup + iters) {
            let t0 = Instant::now();

            // 1. Vulkan signals vk_to_xdna_sem
            let submit_sig =
                vk::SubmitInfo::default().signal_semaphores(std::slice::from_ref(&vk_to_xdna_sem));
            unsafe {
                self.device
                    .queue_submit(self.queue, &[submit_sig], vk::Fence::null())
                    .map_err(|e| format!("vkQueueSubmit(signal): {e}"))?;
            }

            // 2. Export sync_file FD from Vulkan semaphore -> import into amdxdna drm_syncobj -> wait
            let get_fd_info = vk::SemaphoreGetFdInfoKHR::default()
                .semaphore(vk_to_xdna_sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            let sync_fd_raw = unsafe { self.ext_sem_fd.get_semaphore_fd(&get_fd_info) }
                .map_err(|e| format!("vkGetSemaphoreFdKHR: {e}"))?;
            let sync_fd = unsafe { OwnedFd::from_raw_fd(sync_fd_raw) };

            xdna_wait_obj
                .import_sync_file(sync_fd.as_raw_fd())
                .map_err(|e| format!("xdna_wait_obj.import_sync_file: {e}"))?;
            xdna_wait_obj
                .wait(5_000_000_000)
                .map_err(|e| format!("xdna_wait_obj.wait: {e}"))?;
            drop(sync_fd);

            // 3. amdxdna signals its drm_syncobj -> export sync_file FD -> Vulkan waits on it
            xdna_sig_obj
                .reset()
                .map_err(|e| format!("xdna_sig_obj.reset: {e}"))?;
            xdna_sig_obj
                .signal()
                .map_err(|e| format!("xdna_sig_obj.signal: {e}"))?;
            let back_fd = xdna_sig_obj
                .export_fd(true)
                .map_err(|e| format!("xdna_sig_obj.export_fd(sync_file): {e}"))?;

            // vkImportSemaphoreFdKHR takes ownership of back_fd on success.
            let raw_back_fd = std::os::fd::IntoRawFd::into_raw_fd(back_fd);
            let import_info = vk::ImportSemaphoreFdInfoKHR::default()
                .semaphore(xdna_to_vk_sem)
                .flags(vk::SemaphoreImportFlags::TEMPORARY)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
                .fd(raw_back_fd);
            unsafe {
                self.ext_sem_fd
                    .import_semaphore_fd(&import_info)
                    .map_err(|e| {
                        libc::close(raw_back_fd);
                        format!("vkImportSemaphoreFdKHR: {e}")
                    })?;
            }

            let wait_stage = [vk::PipelineStageFlags::TOP_OF_PIPE];
            let submit_wait = vk::SubmitInfo::default()
                .wait_semaphores(std::slice::from_ref(&xdna_to_vk_sem))
                .wait_dst_stage_mask(&wait_stage);
            unsafe {
                self.device
                    .reset_fences(&[fence])
                    .map_err(|e| format!("vkResetFences: {e}"))?;
                self.device
                    .queue_submit(self.queue, &[submit_wait], fence)
                    .map_err(|e| format!("vkQueueSubmit(wait): {e}"))?;
                self.device
                    .wait_for_fences(&[fence], true, u64::MAX)
                    .map_err(|e| format!("vkWaitForFences: {e}"))?;
            }

            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            if iter >= warmup {
                samples_ms.push(dt_ms);
            }
        }

        unsafe {
            self.device.destroy_fence(fence, None);
            self.device.destroy_semaphore(vk_to_xdna_sem, None);
            self.device.destroy_semaphore(xdna_to_vk_sem, None);
        }

        samples_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let avg = samples_ms.iter().sum::<f64>() / (samples_ms.len() as f64);
        let p50 = samples_ms[samples_ms.len() / 2];
        let p99 = samples_ms[(samples_ms.len() * 99) / 100];
        println!(
            "[Syncobj] Vulkan -> amdxdna -> Vulkan ({iters} iters): avg={avg:.4} ms, p50={p50:.4} ms, p99={p99:.4} ms"
        );
        Ok(avg)
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.cmd_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

fn verify_zero_copy(vk_ctx: &VkContext, xdna: &XdnaDevice, slab_size: u64) -> Result<(), String> {
    println!("\n=== 1. Zero-Copy Vulkan Compute -> amdxdna PRIME Import Verification ===");
    let slab = vk_ctx.alloc_dmabuf_slab(slab_size)?;
    vk_ctx.run_fill_shader(slab.buffer, CHECK_U32_COUNT, PATTERN_SEED)?;

    let handle = xdna
        .prime_fd_to_handle(slab.dmabuf_fd.as_raw_fd())
        .map_err(|e| format!("prime_fd_to_handle: {e}"))?;
    println!("[amdxdna] Imported 1 GiB Vulkan dma-buf -> gem_handle={handle}");
    verify_slab_pattern(xdna, handle, PATTERN_SEED)?;
    xdna.gem_close(handle)
        .map_err(|e| format!("gem_close: {e}"))?;
    vk_ctx.free_slab(slab);
    println!("[Verify] PASS: {CHECK_U32_COUNT} u32 elements matched exactly!");
    Ok(())
}

fn verify_slab_pattern(xdna: &XdnaDevice, handle: u32, seed: u32) -> Result<(), String> {
    let map_offset = xdna
        .get_bo_info(handle)
        .map_err(|e| format!("get_bo_info: {e}"))?
        .map_offset;
    let check_bytes = (CHECK_U32_COUNT as usize) * 4;
    if map_offset == 0 || map_offset == u64::MAX {
        return Err(format!(
            "amdxdna BO {handle} has no usable mmap offset (dma-buf import not verified)"
        ));
    }
    let region = xdna
        .mmap_bo(map_offset, check_bytes)
        .map_err(|e| format!("xdna.mmap_bo: {e}"))?;

    let words = unsafe {
        std::slice::from_raw_parts(region.as_ptr() as *const u32, CHECK_U32_COUNT as usize)
    };
    for (i, &val) in words.iter().enumerate() {
        let expected = (i as u32) ^ seed;
        if val != expected {
            return Err(format!(
                "data integrity mismatch at u32 index {i}: got {val:#010x}, expected {expected:#010x}"
            ));
        }
    }

    Ok(())
}

fn bench_prime_roundtrip(
    vk_ctx: &VkContext,
    xdna: &Arc<XdnaDevice>,
    slab_size: u64,
    num_slabs: usize,
) -> Result<f64, String> {
    let mut slabs = Vec::with_capacity(num_slabs);
    let exceeds_window = num_slabs as u64 * slab_size > DEFAULT_MAX_BO_BYTES;
    for i in 0..num_slabs {
        let slab = vk_ctx.alloc_dmabuf_slab(slab_size)?;
        if exceeds_window {
            vk_ctx.run_fill_shader(slab.buffer, CHECK_U32_COUNT, PATTERN_SEED ^ i as u32)?;
        }
        slabs.push(slab);
    }

    let keys: Vec<SlabKey> = slabs
        .iter()
        .enumerate()
        .map(|(i, s)| SlabKey::from_fd(s.dmabuf_fd.as_raw_fd(), i as u64))
        .collect::<xdna_driver::Result<_>>()
        .map_err(|e| format!("SlabKey::from_fd: {e}"))?;

    // Warmup 1 pass
    {
        let mut mgr = BoWindowManager::new(Arc::clone(xdna), DEFAULT_MAX_BO_BYTES);
        for (s, &k) in slabs.iter().zip(keys.iter()) {
            mgr.acquire(k, s.dmabuf_fd.as_raw_fd(), s.size)
                .map_err(|e| format!("warmup acquire: {e}"))?;
        }
        mgr.clear().map_err(|e| format!("warmup clear: {e}"))?;
    }

    let rounds = if num_slabs >= 20 { 3 } else { 10 };
    let mut mgr = BoWindowManager::new(Arc::clone(xdna), DEFAULT_MAX_BO_BYTES);
    let mut peak_mapped_bytes = 0;
    let mut window_evictions = 0;

    let t0 = Instant::now();
    for _ in 0..rounds {
        let evictions_before_round = mgr.stats().evictions;
        for (s, &k) in slabs.iter().zip(keys.iter()) {
            mgr.acquire(k, s.dmabuf_fd.as_raw_fd(), s.size)
                .map_err(|e| format!("acquire: {e}"))?;
            peak_mapped_bytes = peak_mapped_bytes.max(mgr.stats().mapped_bytes);
            assert!(
                peak_mapped_bytes <= DEFAULT_MAX_BO_BYTES,
                "exceeded 18 GiB BO ceiling!"
            );
        }
        window_evictions += mgr.stats().evictions - evictions_before_round;
        mgr.clear().map_err(|e| format!("clear: {e}"))?;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let total_ops = (rounds * num_slabs) as f64;
    let ms_per_slab = elapsed_ms / total_ops;
    let stats = mgr.stats();

    println!(
        "[PRIME] {num_slabs:2} x {} MiB slabs ({rounds} rounds): avg={ms_per_slab:.4} ms/slab (imports={}, LRU evictions={window_evictions}, peak mapped={} MiB)",
        slab_size / (1024 * 1024),
        stats.imports,
        peak_mapped_bytes / (1024 * 1024),
    );

    if exceeds_window {
        let slabs_in_window = DEFAULT_MAX_BO_BYTES / slab_size;
        assert_eq!(
            window_evictions,
            (num_slabs as u64 - slabs_in_window) * rounds as u64
        );

        for (i, (s, &k)) in slabs.iter().zip(keys.iter()).enumerate() {
            let bo = mgr
                .acquire(k, s.dmabuf_fd.as_raw_fd(), s.size)
                .map_err(|e| format!("reimport slab {i}: {e}"))?;
            verify_slab_pattern(xdna, bo.handle, PATTERN_SEED ^ i as u32)
                .map_err(|e| format!("verify reimported slab {i}: {e}"))?;
        }
        mgr.clear().map_err(|e| format!("clear: {e}"))?;
        println!("[Verify] PASS: {CHECK_U32_COUNT} u32 elements per slab across all {num_slabs} reimported slabs");
    }

    for s in slabs {
        vk_ctx.free_slab(s);
    }

    Ok(ms_per_slab)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("--probe-array") {
        let Some(dir) = args.get(2) else {
            eprintln!("Usage: interop-bench --probe-array <catalog-dir>");
            std::process::exit(2);
        };
        if let Err(err) = probe::run_array_probe(std::path::Path::new(dir)) {
            eprintln!("Array probe failed: {err}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).map(String::as_str) == Some("--concurrent-bench") {
        let Some(dir) = args.get(2) else {
            eprintln!("Usage: interop-bench --concurrent-bench <catalog-dir>");
            std::process::exit(2);
        };
        if let Err(err) = concurrent::run_concurrent_bench(std::path::Path::new(dir)) {
            eprintln!("[G22A] FAIL: {err}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).map(String::as_str) == Some("--stress-depth2") {
        let Some(dir) = args.get(2) else {
            eprintln!("Usage: interop-bench --stress-depth2 <catalog-dir> [bursts]");
            std::process::exit(2);
        };
        let bursts = args
            .get(3)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(500);
        if let Err(err) = probe::run_depth2_stress(std::path::Path::new(dir), bursts) {
            eprintln!("[G21B] FAIL: {err}");
            std::process::exit(1);
        }
        return;
    }
    if args.get(1).map(String::as_str) == Some("--set-power-mode") {
        let mode = match (args.len(), args.get(2).map(String::as_str)) {
            (3, Some("default")) => PowerMode::Default,
            (3, Some("performance")) => PowerMode::Performance,
            (3, Some("turbo")) => PowerMode::Turbo,
            _ => {
                eprintln!("Usage: interop-bench --set-power-mode <default|performance|turbo>");
                std::process::exit(2);
            }
        };
        if let Err(err) = XdnaDevice::open_default().and_then(|device| device.set_power_mode(mode))
        {
            eprintln!("Failed to set NPU power mode: {err}");
            std::process::exit(1);
        }
        println!("NPU power mode set to {}", args[2]);
        return;
    }
    if args.get(1).map(|s| s.as_str()) == Some("--telemetry") {
        let large_model = match args.get(3).map(String::as_str) {
            None => false,
            Some("--large") if args.len() == 4 => true,
            _ => {
                eprintln!("Usage: interop-bench --telemetry [MODEL [--large]]");
                std::process::exit(2);
            }
        };
        let home = std::env::var("HOME").unwrap_or_default();
        let model = args.get(2).cloned().unwrap_or_else(|| {
            format!("{home}/.cache/ggml-xdna/models/gemma-4-E2B-it-Q4_K_M.gguf")
        });
        telemetry::run_telemetry_sweep(
            "./build/llama.cpp/bin/llama-bench",
            "./build/llama.cpp/bin/libggml-xdna.so",
            &model,
            large_model,
        )
        .expect("telemetry sweep failed");
        return;
    }

    let xdna = Arc::new(XdnaDevice::open_default().expect("failed to open /dev/accel/accel0"));

    println!("=== XDNA 2 Device Discovery ===");
    match xdna.query_aie_metadata() {
        Ok(meta) => println!(
            "[amdxdna] AIE v{}.{}, cols={}, rows={} (core={}, mem={}, shim={})",
            meta.version_major,
            meta.version_minor,
            meta.cols,
            meta.rows,
            meta.core_rows,
            meta.mem_rows,
            meta.shim_rows
        ),
        Err(e) => println!("[amdxdna] query_aie_metadata: {e}"),
    }
    if let Ok(fw) = xdna.query_firmware_version() {
        println!(
            "[amdxdna] Firmware: {}.{}.{}.{}",
            fw.major, fw.minor, fw.patch, fw.build
        );
    }
    if let Ok(res) = xdna.query_resource_info() {
        println!(
            "[amdxdna] ResourceInfo: max_clk={} MHz, max_tops={}, max_tasks={}",
            res.npu_clk_max, res.npu_tops_max, res.npu_task_max
        );
    }

    let vk_ctx = VkContext::new().expect("failed to initialize Vulkan context");
    let slab_size: u64 = 1024 * 1024 * 1024; // 1 GiB

    verify_zero_copy(&vk_ctx, &xdna, slab_size).expect("zero-copy verification failed");

    println!("\n=== 2. PRIME_FD_TO_HANDLE + GEM_CLOSE Latency Sweep (1, 8, 20 x 1 GiB slabs) ===");
    let lat_1 = bench_prime_roundtrip(&vk_ctx, &xdna, slab_size, 1).expect("1-slab bench failed");
    let lat_8 = bench_prime_roundtrip(&vk_ctx, &xdna, slab_size, 8).expect("8-slab bench failed");
    let lat_20 =
        bench_prime_roundtrip(&vk_ctx, &xdna, slab_size, 20).expect("20-slab bench failed");

    println!("\n=== 3. drm_syncobj Vulkan -> amdxdna -> Vulkan Fence Handoff ===");
    let sync_avg = vk_ctx
        .bench_syncobj_handoff(&xdna, 100)
        .expect("syncobj handoff bench failed");

    println!("\n=== WP-01 Summary ===");
    println!("  PRIME 1-slab avg : {lat_1:.4} ms (target < 1.0 ms)");
    println!("  PRIME 8-slab avg : {lat_8:.4} ms (target < 1.0 ms)");
    println!("  PRIME 20-slab avg: {lat_20:.4} ms (target < 1.0 ms, LRU 18 GiB window verified)");
    println!("  Syncobj handoff  : {sync_avg:.4} ms (target < 0.5 ms)");
}
