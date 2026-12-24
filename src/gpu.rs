//! Vulkan compute backend using a lean copy-on-write 32-bit generation-stamped
//! patch table (2.5 KiB/lane), a single persistent dispatch loop per batch, and
//! double-buffered submission.

use std::ffi::CStr;

use ash::vk;

use crate::clhash::{VERUS_KEY_BLOCKS, VERUS_KEY_SIZE_BYTES};
use crate::haraka::{Block128, SAES_TABLE};
use crate::verushash::{JobScratch, PreparedJob};

const _: () = assert!(cfg!(target_endian = "little"));

const SHADER: &[u8] = include_bytes!("../shaders/verushash.spv");
const KEY_BYTES: u64 = VERUS_KEY_SIZE_BYTES as u64;
const PATCH_SLOTS: u64 = 128;
const PATCH_TAG_BYTES: u64 = PATCH_SLOTS * 4;   // 512 B/lane
const PATCH_VAL_BYTES: u64 = PATCH_SLOTS * 16;  // 2048 B/lane
const MAX_FOUND: usize = 256;
const RESULTS_HEADER: u64 = 16 + 8 * MAX_FOUND as u64;
const PUSH_WORDS: usize = 19;
const PUSH_BYTES: u32 = (PUSH_WORDS * 4) as u32;
pub const MAX_GEN: u32 = 0x007f_ffff;
const SLOTS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clmul {
    Mul = 0,
    Shift = 1,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuConfig {
    pub device: Option<usize>,
    pub lanes: u32,
    pub clmul: Clmul,
    pub workgroup: u32,
    pub cache_squares: bool,
    pub fast_rem: bool,
}

impl Default for GpuConfig {
    fn default() -> Self {
        Self {
            device: None,
            lanes: 163840,
            clmul: Clmul::Mul,
            workgroup: 256,
            cache_squares: false,
            fast_rem: true,
        }
    }
}

pub struct GpuBatch {
    pub hashes: u64,
    pub candidates: Vec<u64>,
    pub overflowed: bool,
}

struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    ptr: *mut u8,
}

struct Slot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    results: Buffer,
    desc_set: vk::DescriptorSet,
    in_flight: bool,
    hashes: u64,
}

pub struct GpuMiner {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; 2],
    desc_pool: vk::DescriptorPool,
    cmd_pool: vk::CommandPool,
    slots: [Slot; SLOTS],
    next_slot: usize,
    tables: Buffer,
    job_key: Buffer,
    patch_tag: Buffer,
    patch_val: Buffer,
    staging: Buffer,
    name: String,
    lanes: u32,
    workgroup: u32,
    push: [u32; PUSH_WORDS],
    r#gen: u32,
    v2_3: bool,
    ready: bool,
    need_transfer_barrier: bool,
    stats: String,
}

fn err<T: std::fmt::Display>(what: &'static str) -> impl Fn(T) -> String {
    move |e| format!("{what}: {e}")
}

#[inline]
fn as_bytes(words: &[u32; PUSH_WORDS]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), PUSH_BYTES as usize) }
}

unsafe fn create_instance() -> Result<(ash::Entry, ash::Instance), String> { unsafe {
    let entry = ash::Entry::load().map_err(err("cannot load the Vulkan loader"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    let instance = entry
        .create_instance(&info, None)
        .map_err(err("vkCreateInstance"))?;
    Ok((entry, instance))
}}

unsafe fn device_name(instance: &ash::Instance, pd: vk::PhysicalDevice) -> (String, vk::PhysicalDeviceType) { unsafe {
    let p = instance.get_physical_device_properties(pd);
    let name = CStr::from_ptr(p.device_name.as_ptr()).to_string_lossy();
    (name.into_owned(), p.device_type)
}}

pub fn devices() -> Result<Vec<String>, String> {
    unsafe {
        let (_entry, instance) = create_instance()?;
        let list = instance
            .enumerate_physical_devices()
            .map_err(err("vkEnumeratePhysicalDevices"))?
            .into_iter()
            .map(|pd| {
                let (name, kind) = device_name(&instance, pd);
                let kind = match kind {
                    vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
                    vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
                    vk::PhysicalDeviceType::CPU => "software",
                    _ => "other",
                };
                format!("{name} ({kind})")
            })
            .collect();
        instance.destroy_instance(None);
        Ok(list)
    }
}

fn aes_tables() -> Vec<u8> {
    SAES_TABLE.iter().flatten().flat_map(|w| w.to_le_bytes()).collect()
}

unsafe fn read_pipeline_stats(
    instance: &ash::Instance,
    device: &ash::Device,
    pipe: vk::Pipeline,
) -> String { unsafe {
    let ext = ash::khr::pipeline_executable_properties::Device::new(instance, device);
    let info = vk::PipelineInfoKHR::default().pipeline(pipe);
    let Ok(execs) = ext.get_pipeline_executable_properties(&info) else { return String::new(); };
    let mut parts = Vec::new();
    for i in 0..execs.len() {
        let sinfo = vk::PipelineExecutableInfoKHR::default()
            .pipeline(pipe)
            .executable_index(i as u32);
        let Ok(stats) = ext.get_pipeline_executable_statistics(&sinfo) else { continue; };
        for st in stats {
            let name = CStr::from_ptr(st.name.as_ptr()).to_string_lossy();
            let val = match st.format {
                vk::PipelineExecutableStatisticFormatKHR::UINT64 => format!("{}", st.value.u64),
                vk::PipelineExecutableStatisticFormatKHR::INT64 => format!("{}", st.value.i64),
                vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => format!("{:.2}", st.value.f64),
                vk::PipelineExecutableStatisticFormatKHR::BOOL32 => format!("{}", st.value.b32 != 0),
                _ => continue,
            };
            parts.push(format!("{name}={val}"));
        }
    }
    parts.join(" ")
}}

impl GpuMiner {
    pub fn new(cfg: GpuConfig) -> Result<Self, String> { unsafe { Self::create(cfg) } }

    unsafe fn create(cfg: GpuConfig) -> Result<Self, String> { unsafe {
        let (entry, instance) = create_instance()?;
        let all = instance
            .enumerate_physical_devices()
            .map_err(err("vkEnumeratePhysicalDevices"))?;
        let pd = match cfg.device {
            Some(i) => *all.get(i).ok_or_else(|| format!("no GPU with index {i}"))?,
            None => *all
                .iter()
                .min_by_key(|&&pd| match device_name(&instance, pd).1 {
                    vk::PhysicalDeviceType::DISCRETE_GPU => 0,
                    vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                    _ => 2,
                })
                .ok_or("no Vulkan device found")?,
        };
        let props = instance.get_physical_device_properties(pd);
        let name = CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        let limits = props.limits;

        let workgroup = cfg.workgroup;
        if workgroup == 0 || workgroup > limits.max_compute_work_group_invocations {
            return Err(format!("unsupported workgroup size {workgroup}"));
        }
        let use_skey = workgroup >= 128 && limits.max_compute_shared_memory_size >= 16384;

        let max_by_ssbo = (limits.max_storage_buffer_range as u64 / PATCH_VAL_BYTES) as u32;
        let max_by_wg = limits.max_compute_work_group_count[0].saturating_mul(workgroup);
        let max_lanes = max_by_ssbo.min(max_by_wg);
        let lanes = (cfg.lanes.min(max_lanes).max(workgroup) / workgroup) * workgroup;

        let families = instance.get_physical_device_queue_family_properties(pd);
        let family = families
            .iter()
            .enumerate()
            .filter(|(_, f)| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .min_by_key(|(_, f)| f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|(i, _)| i as u32)
            .ok_or("device has no compute queue")?;

        let has_exec_props = instance
            .enumerate_device_extension_properties(pd)
            .map(|exts| {
                exts.iter().any(|e| {
                    CStr::from_ptr(e.extension_name.as_ptr())
                        == ash::khr::pipeline_executable_properties::NAME
                })
            })
            .unwrap_or(false);
        let mut exec_feat = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
            .pipeline_executable_info(true);
        let ext_names = [ash::khr::pipeline_executable_properties::NAME.as_ptr()];
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let mut dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        if has_exec_props {
            dinfo = dinfo.enabled_extension_names(&ext_names).push_next(&mut exec_feat);
        }
        let device = instance.create_device(pd, &dinfo, None).map_err(err("vkCreateDevice"))?;
        let queue = device.get_device_queue(family, 0);
        let mem = instance.get_physical_device_memory_properties(pd);

        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ssbo = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let tables = buffer(&device, &mem, 4096, ssbo, local, local)?;
        let job_key = buffer(&device, &mem, KEY_BYTES, ssbo, local, local)?;
        let patch_tag = buffer(&device, &mem, lanes as u64 * PATCH_TAG_BYTES, ssbo, local, local)?;
        let patch_val = buffer(&device, &mem, lanes as u64 * PATCH_VAL_BYTES, ssbo, local, local)?;
        let staging = buffer(&device, &mem, KEY_BYTES, vk::BufferUsageFlags::TRANSFER_SRC, host, host)?;

        let bindings: Vec<_> = (0..5)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = device
            .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
            .map_err(err("vkCreateDescriptorSetLayout"))?;
        let set_layouts = [set_layout];
        let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(PUSH_BYTES)];
        let layout = device
            .create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges),
                None,
            )
            .map_err(err("vkCreatePipelineLayout"))?;

        let code = ash::util::read_spv(&mut std::io::Cursor::new(SHADER)).map_err(err("bad SPIR-V"))?;
        let module = device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None)
            .map_err(err("vkCreateShaderModule"))?;
        let entries: Vec<_> = (0..6u32)
            .map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(i * 4).size(4))
            .collect();
        let pflags = if has_exec_props { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() };
        let mut pipelines = [vk::Pipeline::null(); 2];
        for (v2_3, out) in pipelines.iter_mut().enumerate() {
            let data: Vec<u8> = [
                v2_3 as u32,
                cfg.clmul as u32,
                workgroup,
                cfg.cache_squares as u32,
                cfg.fast_rem as u32,
                use_skey as u32,
            ]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
            let spec = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .specialization_info(&spec);
            let info = vk::ComputePipelineCreateInfo::default().flags(pflags).stage(stage).layout(layout);
            *out = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(_, e)| format!("the driver could not compile the kernel: {e}"))?[0];
        }
        device.destroy_shader_module(module, None);

        let stats = if has_exec_props {
            read_pipeline_stats(&instance, &device, pipelines[1])
        } else {
            format!("maxShared={} maxWG={} maxSSBO={}MiB", limits.max_compute_shared_memory_size, limits.max_compute_work_group_invocations, limits.max_storage_buffer_range >> 20)
        };

        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(5 * SLOTS as u32)];
        let desc_pool = device
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(SLOTS as u32).pool_sizes(&sizes), None)
            .map_err(err("vkCreateDescriptorPool"))?;
        let layouts_dup = [set_layout; SLOTS];
        let desc_sets = device
            .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(desc_pool).set_layouts(&layouts_dup))
            .map_err(err("vkAllocateDescriptorSets"))?;

        let cmd_pool = device
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .map_err(err("vkCreateCommandPool"))?;
        let cmds = device
            .allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(cmd_pool).command_buffer_count(SLOTS as u32))
            .map_err(err("vkAllocateCommandBuffers"))?;

        let results_bytes = RESULTS_HEADER + lanes as u64 * 8;
        let mut slot_vec = Vec::with_capacity(SLOTS);
        for i in 0..SLOTS {
            let results = buffer(
                &device, &mem, results_bytes, vk::BufferUsageFlags::STORAGE_BUFFER,
                host, host | vk::MemoryPropertyFlags::HOST_CACHED,
            )?;
            let desc_set = desc_sets[i];
            for (b_idx, b) in [&tables, &job_key, &patch_tag, &patch_val, &results].iter().enumerate() {
                let info = [vk::DescriptorBufferInfo::default().buffer(b.handle).range(vk::WHOLE_SIZE)];
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(desc_set)
                    .dst_binding(b_idx as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&info);
                device.update_descriptor_sets(&[write], &[]);
            }
            let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(err("vkCreateFence"))?;
            slot_vec.push(Slot { cmd: cmds[i], fence, results, desc_set, in_flight: false, hashes: 0 });
        }
        let slots: [Slot; SLOTS] = slot_vec.try_into().ok().unwrap();

        let mut gpu = Self {
            _entry: entry, instance, device, queue, set_layout, layout, pipelines, desc_pool, cmd_pool,
            slots, next_slot: 0, tables, job_key, patch_tag, patch_val, staging, name, lanes, workgroup,
            push: [0; PUSH_WORDS], r#gen: 1, v2_3: false, ready: false, need_transfer_barrier: true, stats,
        };
        gpu.upload_tables_and_clear_tags()?;
        Ok(gpu)
    }}

    pub fn name(&self) -> &str { &self.name }
    pub fn lanes(&self) -> u32 { self.lanes }
    pub fn stats(&self) -> &str { &self.stats }

    unsafe fn wait_slot(&mut self, idx: usize) -> Result<Option<GpuBatch>, String> { unsafe {
        let slot = &mut self.slots[idx];
        if !slot.in_flight { return Ok(None); }
        let d = &self.device;
        d.wait_for_fences(&[slot.fence], true, u64::MAX).map_err(err("GPU stopped responding (try fewer --gpu-lanes)"))?;
        d.reset_fences(&[slot.fence]).map_err(err("vkResetFences"))?;
        slot.in_flight = false;
        let count = std::ptr::read_volatile(slot.results.ptr.cast::<u32>()) as usize;
        let found = slot.results.ptr.add(16).cast::<u64>();
        let candidates = (0..count.min(MAX_FOUND)).map(|i| found.add(i).read()).collect();
        Ok(Some(GpuBatch { hashes: slot.hashes, candidates, overflowed: count > MAX_FOUND }))
    }}

    pub fn flush(&mut self) -> Result<Vec<GpuBatch>, String> {
        let mut out = Vec::with_capacity(SLOTS);
        for off in 0..SLOTS {
            let idx = (self.next_slot + off) % SLOTS;
            if let Some(b) = unsafe { self.wait_slot(idx)? } { out.push(b); }
        }
        Ok(out)
    }

    unsafe fn barrier_on(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        from: (vk::PipelineStageFlags, vk::AccessFlags),
        to: (vk::PipelineStageFlags, vk::AccessFlags),
    ) { unsafe {
        let b = [vk::MemoryBarrier::default().src_access_mask(from.1).dst_access_mask(to.1)];
        device.cmd_pipeline_barrier(cmd, from.0, to.0, vk::DependencyFlags::empty(), &b, &[], &[]);
    }}

    unsafe fn submit_sync(&mut self, record: impl FnOnce(&ash::Device, vk::CommandBuffer, &Self)) -> Result<(), String> { unsafe {
        let _ = self.flush()?;
        let slot_idx = self.next_slot;
        let cmd = self.slots[slot_idx].cmd;
        let fence = self.slots[slot_idx].fence;
        let d = &self.device;
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(err("vkBeginCommandBuffer"))?;
        record(d, cmd, self);
        d.end_command_buffer(cmd).map_err(err("vkEndCommandBuffer"))?;
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        d.queue_submit(self.queue, &submit, fence).map_err(err("vkQueueSubmit"))?;
        d.wait_for_fences(&[fence], true, u64::MAX).map_err(err("GPU stopped responding (try fewer --gpu-lanes)"))?;
        d.reset_fences(&[fence]).map_err(err("vkResetFences"))
    }}

    unsafe fn upload_tables_and_clear_tags(&mut self) -> Result<(), String> { unsafe {
        let t = aes_tables();
        std::ptr::copy_nonoverlapping(t.as_ptr(), self.staging.ptr, t.len());
        self.submit_sync(|d, cmd, g| {
            let region = [vk::BufferCopy::default().size(4096)];
            d.cmd_copy_buffer(cmd, g.staging.handle, g.tables.handle, &region);
            d.cmd_fill_buffer(cmd, g.patch_tag.handle, 0, vk::WHOLE_SIZE, 0);
        })?;
        self.r#gen = 1;
        self.need_transfer_barrier = true;
        Ok(())
    }}

    pub fn set_job(&mut self, job: &PreparedJob, prefix: &[u8; 7]) -> Result<bool, String> {
        let (midstate, key, v2_3, rejected) = job.parts();
        self.ready = false;
        if rejected { return Ok(false); }
        for (i, w) in midstate.chunks_exact(4).enumerate() {
            self.push[i] = u32::from_le_bytes(w.try_into().unwrap());
        }
        self.push[8] = u32::from_le_bytes(prefix[0..4].try_into().unwrap());
        self.push[9] = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], 0]);
        self.v2_3 = v2_3;

        const _: () = assert!(std::mem::size_of::<[Block128; VERUS_KEY_BLOCKS]>() == VERUS_KEY_SIZE_BYTES);
        unsafe {
            std::ptr::copy_nonoverlapping(key.as_ptr().cast::<u8>(), self.staging.ptr, KEY_BYTES as usize);
            self.submit_sync(|d, cmd, g| {
                let one = [vk::BufferCopy::default().size(KEY_BYTES)];
                d.cmd_copy_buffer(cmd, g.staging.handle, g.job_key.handle, &one);
            })?;
        }
        self.need_transfer_barrier = true;
        self.ready = true;
        Ok(true)
    }

    pub fn mine_pipelined(&mut self, nonce_base: u64, iters: u32, target_top64: u64) -> Result<Option<GpuBatch>, String> {
        unsafe { self.submit_async(nonce_base, iters, target_top64, false) }
    }

    pub fn mine(&mut self, nonce_base: u64, iters: u32, target_top64: u64) -> Result<GpuBatch, String> {
        unsafe {
            let _ = self.submit_async(nonce_base, iters, target_top64, false)?;
            let idx = (self.next_slot + SLOTS - 1) % SLOTS;
            Ok(self.wait_slot(idx)?.unwrap_or(GpuBatch { hashes: 0, candidates: Vec::new(), overflowed: false }))
        }
    }

    unsafe fn submit_async(&mut self, nonce_base: u64, iters: u32, target: u64, verify: bool) -> Result<Option<GpuBatch>, String> { unsafe {
        if !self.ready || iters == 0 { return Ok(None); }
        debug_assert!(iters <= MAX_GEN);
        let slot_idx = self.next_slot;
        self.next_slot = (self.next_slot + 1) % SLOTS;
        let completed = self.wait_slot(slot_idx)?;

        let clear_tags = self.r#gen.saturating_add(iters) > MAX_GEN;
        let run_gen = if clear_tags { self.r#gen = 1 + iters; 1 } else { let g = self.r#gen; self.r#gen += iters; g };

        let mut push = self.push;
        push[12] = nonce_base as u32;
        push[13] = (nonce_base >> 32) as u32;
        push[14] = target as u32;
        push[15] = (target >> 32) as u32;
        push[16] = verify as u32;
        push[17] = run_gen;
        push[18] = iters;

        let slot = &mut self.slots[slot_idx];
        std::ptr::write_bytes(slot.results.ptr, 0, 16);

        let d = &self.device;
        let cmd = slot.cmd;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let rw = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;

        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(err("vkBeginCommandBuffer"))?;
        if clear_tags {
            Self::barrier_on(d, cmd, (compute, vk::AccessFlags::SHADER_WRITE), (transfer, vk::AccessFlags::TRANSFER_WRITE));
            d.cmd_fill_buffer(cmd, self.patch_tag.handle, 0, vk::WHOLE_SIZE, 0);
            Self::barrier_on(d, cmd, (transfer, vk::AccessFlags::TRANSFER_WRITE), (compute, rw));
        } else if self.need_transfer_barrier {
            Self::barrier_on(d, cmd, (transfer, vk::AccessFlags::TRANSFER_WRITE), (compute, rw));
        } else {
            Self::barrier_on(d, cmd, (compute, vk::AccessFlags::SHADER_WRITE), (compute, rw));
        }
        self.need_transfer_barrier = false;

        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipelines[self.v2_3 as usize]);
        d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[slot.desc_set], &[]);
        d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, as_bytes(&push));
        d.cmd_dispatch(cmd, self.lanes / self.workgroup, 1, 1);

        Self::barrier_on(d, cmd, (compute, vk::AccessFlags::SHADER_WRITE), (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ));
        d.end_command_buffer(cmd).map_err(err("vkEndCommandBuffer"))?;

        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        d.queue_submit(self.queue, &submit, slot.fence).map_err(err("vkQueueSubmit"))?;
        slot.in_flight = true;
        slot.hashes = iters as u64 * self.lanes as u64;
        Ok(completed)
    }}

    pub fn self_test(&mut self, v2_3: bool, rounds: u32) -> Result<u64, String> {
        let mut template = [0u8; 1487];
        for (i, b) in template.iter_mut().enumerate() { *b = ((i * 29 + 5) & 0xff) as u8; }
        let version: u32 = if v2_3 { 9 } else { 4 };
        template[143..147].copy_from_slice(&version.to_le_bytes());
        template[148] = 0;
        let job = PreparedJob::new(&template);
        let mut scratch = JobScratch::from_job(&job);
        let prefix = [1u8, 2, 3, 4, 5, 6, 7];
        self.set_job(&job, &prefix)?;

        let lanes = self.lanes as u64;
        let target = u64::MAX / lanes * 32;
        let mut checked = 0;
        for round in 0..rounds as u64 {
            let iters = if round % 2 == 1 { 2u32 } else { 1u32 };
            let base = 0xffff_fff0u64 + round * (lanes + 0x0123_4567_89);
            let slot_idx = self.next_slot;
            unsafe { let _ = self.submit_async(base, iters, target, true)?; }
            let batch = unsafe { self.wait_slot(slot_idx)?.unwrap() };
            let tops = unsafe { self.slots[slot_idx].results.ptr.add(RESULTS_HEADER as usize).cast::<u64>() };
            let dbg_base = base.wrapping_add((iters as u64 - 1) * lanes);
            let mut expected = Vec::new();
            for iter in 0..iters as u64 {
                let iter_base = base.wrapping_add(iter * lanes);
                for lane in 0..lanes {
                    let nonce = iter_base.wrapping_add(lane);
                    let mut tail = [0u8; 15];
                    tail[..7].copy_from_slice(&prefix);
                    tail[7..].copy_from_slice(&nonce.to_le_bytes());
                    let h = job.hash_tail15(&tail, &mut scratch);
                    let cpu = u64::from_le_bytes(h[24..].try_into().unwrap());
                    if iter_base == dbg_base {
                        let gpu = unsafe { tops.add(lane as usize).read() };
                        if cpu != gpu {
                            return Err(format!("GPU hash differs from CPU (round {round}, iter {iter}, lane {lane}): {gpu:016x} != {cpu:016x}"));
                        }
                    }
                    if cpu <= target { expected.push(nonce); }
                }
            }
            let mut got = batch.candidates;
            got.sort_unstable();
            expected.sort_unstable();
            if !batch.overflowed && got != expected {
                return Err("GPU candidate list differs from CPU".into());
            }
            checked += iters as u64 * lanes;
        }
        Ok(checked)
    }
}

unsafe fn buffer(
    device: &ash::Device,
    mem: &vk::PhysicalDeviceMemoryProperties,
    size: u64,
    usage: vk::BufferUsageFlags,
    required: vk::MemoryPropertyFlags,
    preferred: vk::MemoryPropertyFlags,
) -> Result<Buffer, String> { unsafe {
    let handle = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).map_err(err("vkCreateBuffer"))?;
    let req = device.get_buffer_memory_requirements(handle);
    let find = |flags| (0..mem.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0 && mem.memory_types[i as usize].property_flags.contains(flags));
    let kind = find(preferred).or_else(|| find(required)).ok_or("no suitable GPU memory type")?;
    let memory = device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind), None)
        .map_err(|e| format!("cannot allocate {} MiB of GPU memory: {e}", size >> 20))?;
    device.bind_buffer_memory(handle, memory, 0).map_err(err("vkBindBufferMemory"))?;
    let ptr = if required.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
        device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(err("vkMapMemory"))?.cast()
    } else { std::ptr::null_mut() };
    Ok(Buffer { handle, memory, size, ptr })
}}

impl Drop for GpuMiner {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            for s in &self.slots {
                d.destroy_fence(s.fence, None);
                d.destroy_buffer(s.results.handle, None);
                d.free_memory(s.results.memory, None);
            }
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_descriptor_pool(self.desc_pool, None);
            for p in self.pipelines { d.destroy_pipeline(p, None); }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            for b in [&self.tables, &self.job_key, &self.patch_tag, &self.patch_val, &self.staging] {
                debug_assert!(b.size > 0);
                d.destroy_buffer(b.handle, None);
                d.free_memory(b.memory, None);
            }
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}