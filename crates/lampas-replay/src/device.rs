use std::ffi::c_void;

use ash::vk;
use lampas_frame::Capture;
use lampas_model::vulkan::{DeviceQueue, FeatureBlock};

use crate::error::Error;

const HEADER_BYTES: usize = 16;
const HEADER_WORDS: usize = HEADER_BYTES / 8;
const GUARD_WORDS: usize = 8;
pub(crate) const CORE_TYPE: u32 = vk::StructureType::PHYSICAL_DEVICE_FEATURES_2.as_raw() as u32;
const CORE_WORDS: usize = size_of::<vk::PhysicalDeviceFeatures>() / 4;
const PROPERTIES_2_EXTENSION: &str = "VK_KHR_get_physical_device_properties2";

#[derive(Clone)]
pub struct DevicePlan {
    pub device_index: usize,
    pub profile: Profile,
    pub queues: Vec<lampas_model::vulkan::QueueInfo>,
    pub target_physical_name: Option<String>,
}

#[derive(Clone)]
pub struct Profile {
    instance_api_version: u32,
    device_api_version: u32,
    device_flags: u32,
    enabled_extensions: Vec<String>,
    instance_extensions: Vec<String>,
    core: Vec<u32>,
    blocks: Vec<FeatureBlock>,
    queues: Vec<DeviceQueue>,
}

impl DevicePlan {
    pub fn of(capture: &Capture, device_index: usize) -> Result<Self, Error> {
        Ok(Self {
            device_index,
            profile: Profile::of(capture, device_index)?,
            queues: capture
                .queues
                .values()
                .filter(|info| info.device as usize == device_index)
                .copied()
                .collect(),
            target_physical_name: capture
                .devices
                .get(device_index)
                .and_then(|device| {
                    capture
                        .physical_devices
                        .get(device.physical_device as usize)
                })
                .map(|physical| physical.name.clone()),
        })
    }
}

impl Profile {
    pub fn of(capture: &Capture, device_index: usize) -> Result<Self, Error> {
        let device = capture.devices.get(device_index).ok_or(Error::NoDevice)?;
        let instance = capture.instance.as_ref();
        let (core, blocks) = split_core(&device.enabled_features);
        let mut profile = Self {
            instance_api_version: instance
                .map(|instance| instance.api_version)
                .unwrap_or(device.api_version),
            device_api_version: device.api_version,
            device_flags: device.flags,
            enabled_extensions: device.enabled_extensions.clone(),
            instance_extensions: instance
                .map(|instance| instance.enabled_extensions.clone())
                .unwrap_or_default(),
            core,
            blocks,
            queues: device.queue_families.clone(),
        };
        profile.normalize();
        Ok(profile)
    }

    fn normalize(&mut self) {
        const VULKAN12: u32 =
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES.as_raw() as u32;
        macro_rules! word {
            ($member:ident) => {
                (std::mem::offset_of!(vk::PhysicalDeviceVulkan12Features<'static>, $member)
                    - HEADER_BYTES)
                    / 4
            };
        }
        let spans: [(u32, usize, usize); 13] = [
            (
                vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT.as_raw()
                    as u32,
                word!(buffer_device_address),
                word!(vulkan_memory_model),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES.as_raw() as u32,
                word!(storage_buffer8_bit_access),
                word!(shader_buffer_int64_atomics),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES.as_raw() as u32,
                word!(shader_buffer_int64_atomics),
                word!(shader_float16),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES.as_raw() as u32,
                word!(shader_float16),
                word!(shader_input_attachment_array_dynamic_indexing),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES.as_raw() as u32,
                word!(shader_input_attachment_array_dynamic_indexing),
                word!(sampler_filter_minmax),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES.as_raw() as u32,
                word!(scalar_block_layout),
                word!(imageless_framebuffer),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES.as_raw() as u32,
                word!(imageless_framebuffer),
                word!(uniform_buffer_standard_layout),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES.as_raw()
                    as u32,
                word!(uniform_buffer_standard_layout),
                word!(shader_subgroup_extended_types),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES.as_raw()
                    as u32,
                word!(separate_depth_stencil_layouts),
                word!(host_query_reset),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES.as_raw() as u32,
                word!(host_query_reset),
                word!(timeline_semaphore),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES.as_raw() as u32,
                word!(timeline_semaphore),
                word!(buffer_device_address),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_KHR.as_raw()
                    as u32,
                word!(buffer_device_address),
                word!(vulkan_memory_model),
            ),
            (
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES.as_raw() as u32,
                word!(vulkan_memory_model),
                word!(shader_output_viewport_index),
            ),
        ];
        let existing = self
            .blocks
            .iter()
            .position(|block| block.structure_type == VULKAN12);
        let mut promotions: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        let mut removals: Vec<usize> = Vec::new();
        for (index, block) in self.blocks.iter().enumerate() {
            if Some(index) == existing {
                continue;
            }
            let Some((_, start, end)) = spans
                .iter()
                .find(|(kind, _, _)| *kind == block.structure_type)
            else {
                continue;
            };
            let width = end - start;
            let mut values = vec![0u32; width];
            for (word, value) in block.values.iter().enumerate().take(width) {
                values[word] = *value;
            }
            promotions.push((*start, width, values));
            removals.push(index);
        }
        if promotions.is_empty() {
            return;
        }
        let vulkan12_index = match existing {
            Some(index) => index,
            None if self.device_api_version >= vk::API_VERSION_1_2 => {
                self.blocks.push(FeatureBlock::of(
                    VULKAN12,
                    "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES",
                    Vec::new(),
                ));
                self.blocks.len() - 1
            }
            None => return,
        };
        let block = &mut self.blocks[vulkan12_index];
        for (start, width, values) in &promotions {
            let needed = start + width;
            block.values.resize(block.values.len().max(needed), 0);
            for (word, value) in values.iter().enumerate() {
                if *value != 0 {
                    block.values[start + word] = *value;
                }
            }
        }
        for index in removals.into_iter().rev() {
            self.blocks.remove(index);
        }
    }

    pub fn shared(capture: &Capture) -> Result<Self, Error> {
        let mut profile = Self::of(capture, 0)?;
        let mut device_api_version = profile.device_api_version;
        for device in capture.devices.iter().skip(1) {
            device_api_version = device_api_version.max(device.api_version);
        }
        if capture.instance.is_none() {
            profile.instance_api_version = profile.instance_api_version.max(device_api_version);
        }
        Ok(profile)
    }

    pub fn require_buffer_device_address(&mut self) {
        self.adopt_buffer_device_address();
        self.normalize();
    }

    fn adopt_buffer_device_address(&mut self) {
        const VULKAN12: u32 =
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES.as_raw() as u32;
        const KHR_BDA: u32 =
            vk::StructureType::PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_KHR.as_raw() as u32;
        const OFFSET: usize = (std::mem::offset_of!(
            vk::PhysicalDeviceVulkan12Features<'static>,
            buffer_device_address
        ) - HEADER_BYTES)
            / 4;
        if let Some(block) = self
            .blocks
            .iter_mut()
            .find(|block| block.structure_type == VULKAN12)
        {
            block.values.resize(block.values.len().max(OFFSET + 1), 0);
            block.values[OFFSET] = 1;
            return;
        }
        if let Some(block) = self
            .blocks
            .iter_mut()
            .find(|block| block.structure_type == KHR_BDA)
        {
            if block.values.is_empty() {
                block.values.push(1);
            } else {
                block.values[0] = 1;
            }
            return;
        }
        if self.device_api_version >= vk::API_VERSION_1_2 {
            let mut values = vec![0u32; OFFSET + 1];
            values[OFFSET] = 1;
            self.blocks.push(FeatureBlock::of(
                VULKAN12,
                "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES",
                values,
            ));
            return;
        }
        self.blocks.push(FeatureBlock::of(
            KHR_BDA,
            "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES",
            vec![1],
        ));
        if !self
            .enabled_extensions
            .iter()
            .any(|name| name == "VK_KHR_buffer_device_address")
        {
            self.enabled_extensions
                .push("VK_KHR_buffer_device_address".to_owned());
        }
    }

    pub fn require_timeline_semaphore(&mut self) {
        self.adopt_timeline_semaphore();
        self.normalize();
    }

    fn adopt_timeline_semaphore(&mut self) {
        const VULKAN12: u32 =
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES.as_raw() as u32;
        const KHR_TIMELINE: u32 =
            vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES.as_raw() as u32;
        let offset = (std::mem::offset_of!(vk::PhysicalDeviceVulkan12Features, timeline_semaphore)
            - HEADER_BYTES)
            / 4;
        if let Some(block) = self
            .blocks
            .iter_mut()
            .find(|block| block.structure_type == VULKAN12)
        {
            block.values.resize(block.values.len().max(offset + 1), 0);
            block.values[offset] = 1;
            return;
        }
        if let Some(block) = self
            .blocks
            .iter_mut()
            .find(|block| block.structure_type == KHR_TIMELINE)
        {
            if block.values.is_empty() {
                block.values.push(1);
            } else {
                block.values[0] = 1;
            }
            return;
        }
        if self.device_api_version >= vk::API_VERSION_1_2 {
            let mut values = vec![0u32; offset + 1];
            values[offset] = 1;
            self.blocks.push(FeatureBlock::of(
                VULKAN12,
                "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES",
                values,
            ));
            return;
        }
        self.blocks.push(FeatureBlock::of(
            KHR_TIMELINE,
            "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES",
            vec![1],
        ));
        if !self
            .enabled_extensions
            .iter()
            .any(|name| name == "VK_KHR_timeline_semaphore")
        {
            self.enabled_extensions
                .push("VK_KHR_timeline_semaphore".to_owned());
        }
    }

    pub fn instance_api_version(&self) -> u32 {
        self.instance_api_version
    }

    pub fn device_api_version(&self) -> u32 {
        self.device_api_version
    }

    pub fn device_flags(&self) -> u32 {
        self.device_flags
    }

    pub fn queues(&self) -> &[DeviceQueue] {
        &self.queues
    }

    pub fn extensions(&self, available: &[String]) -> Result<Vec<String>, Error> {
        require_extensions(&self.enabled_extensions, available)
            .map_err(Error::MissingDeviceExtension)
    }

    pub fn instance_extensions(&self, available: &[String]) -> Result<Vec<String>, Error> {
        require_extensions(&self.instance_extensions, available)
            .map_err(Error::MissingInstanceExtension)
    }

    pub fn missing_features(
        &self,
        entry: &ash::Entry,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
    ) -> Result<Vec<String>, Error> {
        let query = self.feature_query();
        if let FeatureQuery::Core = query {
            let supported = unsafe { instance.get_physical_device_features(physical) };
            return Ok(compare_core(&self.core, &supported));
        }
        let mut blocks = Vec::with_capacity(self.blocks.len() + 1);
        blocks.push(FeatureBlock::of(
            CORE_TYPE,
            "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2",
            self.core.clone(),
        ));
        blocks.extend(self.blocks.iter().cloned());
        let mut chain = FeatureChain::build(&blocks);
        let head = chain.features2_head();
        if let FeatureQuery::Extension = query {
            let loader = ash::khr::get_physical_device_properties2::Instance::new(entry, instance);
            unsafe { loader.get_physical_device_features2(physical, &mut *head) };
        } else {
            unsafe { instance.get_physical_device_features2(physical, &mut *head) };
        }
        Ok(chain.unsupported(&blocks))
    }

    pub fn chain(&self) -> FeatureChain {
        FeatureChain::build(&self.blocks)
    }

    pub fn core_features(&self) -> CoreFeatures {
        let mut features = vk::PhysicalDeviceFeatures::default();
        let target = std::ptr::from_mut(&mut features).cast::<u32>();
        let count = size_of::<vk::PhysicalDeviceFeatures>() / 4;
        let words = self.core.len().min(count);
        unsafe {
            std::ptr::copy_nonoverlapping(self.core.as_ptr(), target, words);
        }
        CoreFeatures { features }
    }

    pub fn memory_requirements2(&self) -> bool {
        self.device_api_version >= vk::API_VERSION_1_1
            || self
                .enabled_extensions
                .iter()
                .any(|name| name == "VK_KHR_get_memory_requirements2")
    }

    pub fn render_pass2(&self) -> bool {
        self.device_api_version >= vk::API_VERSION_1_2
            || self
                .enabled_extensions
                .iter()
                .any(|name| name == "VK_KHR_create_renderpass2")
    }

    pub fn separate_depth_stencil_layouts(&self) -> bool {
        let field = |type_mask: u32| {
            self.blocks
                .iter()
                .find(|block| block.structure_type == type_mask)
        };
        let split = vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES
            .as_raw() as u32;
        let vulkan_1_2 = vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES.as_raw() as u32;
        let offset = (std::mem::offset_of!(
            vk::PhysicalDeviceVulkan12Features,
            separate_depth_stencil_layouts
        ) - HEADER_BYTES)
            / 4;
        if let Some(block) = field(split) {
            return block.values.first().copied().unwrap_or(0) != 0;
        }
        field(vulkan_1_2)
            .and_then(|block| block.values.get(offset).copied())
            .unwrap_or(0)
            != 0
    }

    fn feature_query(&self) -> FeatureQuery {
        if self.instance_api_version >= vk::API_VERSION_1_1 {
            return FeatureQuery::Core11;
        }
        if self
            .instance_extensions
            .iter()
            .any(|name| name == PROPERTIES_2_EXTENSION)
        {
            return FeatureQuery::Extension;
        }
        FeatureQuery::Core
    }
}

enum FeatureQuery {
    Core,
    Extension,
    Core11,
}

fn require_extensions(captured: &[String], available: &[String]) -> Result<Vec<String>, String> {
    let mut enabled = Vec::with_capacity(captured.len());
    for extension in captured {
        if !available.iter().any(|candidate| candidate == extension) {
            return Err(extension.clone());
        }
        enabled.push(extension.clone());
    }
    Ok(enabled)
}

fn split_core(blocks: &[FeatureBlock]) -> (Vec<u32>, Vec<FeatureBlock>) {
    let mut core = Vec::new();
    let mut rest = Vec::with_capacity(blocks.len());
    for block in blocks {
        if block.structure_type == CORE_TYPE && core.is_empty() {
            core = block.values.clone();
        } else {
            rest.push(block.clone());
        }
    }
    core.resize(CORE_WORDS, 0);
    (core, rest)
}

fn compare_core(captured: &[u32], supported: &vk::PhysicalDeviceFeatures) -> Vec<String> {
    let base = std::ptr::from_ref(supported).cast::<u32>();
    let count = size_of::<vk::PhysicalDeviceFeatures>() / 4;
    let words = unsafe { std::slice::from_raw_parts(base, count) };
    let mut missing = Vec::new();
    for (index, value) in captured.iter().enumerate().take(count) {
        if *value != 0 && words.get(index).copied().unwrap_or(0) == 0 {
            missing.push(format!("PHYSICAL_DEVICE_FEATURES_2[{index}]"));
        }
    }
    missing
}

pub struct CoreFeatures {
    features: vk::PhysicalDeviceFeatures,
}

impl CoreFeatures {
    pub fn as_ptr(&self) -> *const vk::PhysicalDeviceFeatures {
        std::ptr::from_ref(&self.features)
    }
}

pub struct FeatureChain {
    storage: Vec<u64>,
    offsets: Vec<usize>,
    counts: Vec<usize>,
}

impl FeatureChain {
    pub fn build(blocks: &[FeatureBlock]) -> Self {
        let mut total = 0usize;
        let mut offsets = Vec::with_capacity(blocks.len());
        let mut counts = Vec::with_capacity(blocks.len());
        for block in blocks {
            offsets.push(total * 8);
            counts.push(block.values.len());
            total += HEADER_WORDS + block.values.len().div_ceil(2) + GUARD_WORDS;
        }
        let mut storage = vec![0u64; total.max(1)];
        for (index, block) in blocks.iter().enumerate() {
            let base = offsets[index];
            let next = match offsets.get(index + 1) {
                Some(offset) => unsafe { storage.as_ptr().cast::<u8>().add(*offset).cast() },
                None => std::ptr::null(),
            };
            let node = unsafe { storage.as_mut_ptr().cast::<u8>().add(base) };
            unsafe {
                node.cast::<u32>().write(block.structure_type);
                node.add(8).cast::<*const c_void>().write(next);
                std::ptr::copy_nonoverlapping(
                    block.values.as_ptr().cast::<u8>(),
                    node.add(HEADER_BYTES),
                    block.values.len() * 4,
                );
            }
        }
        Self {
            storage,
            offsets,
            counts,
        }
    }

    pub fn head(&mut self) -> *const c_void {
        if self.offsets.is_empty() {
            return std::ptr::null();
        }
        self.storage.as_mut_ptr().cast()
    }

    pub fn features2_head(&mut self) -> *mut vk::PhysicalDeviceFeatures2<'_> {
        self.storage.as_mut_ptr().cast()
    }

    pub fn unsupported(&self, blocks: &[FeatureBlock]) -> Vec<String> {
        let mut missing = Vec::new();
        for (index, block) in blocks.iter().enumerate() {
            let supported = self.values(index);
            for field in block.enabled() {
                if supported.get(field).copied().unwrap_or(0) == 0 {
                    missing.push(format!("{}[{field}]", block.name));
                }
            }
        }
        missing
    }

    fn values(&self, index: usize) -> &[u32] {
        let base = unsafe {
            self.storage
                .as_ptr()
                .cast::<u8>()
                .add(self.offsets[index] + HEADER_BYTES)
                .cast::<u32>()
        };
        unsafe { std::slice::from_raw_parts(base, self.counts[index]) }
    }
}
