use std::ffi::c_void;

use ash::vk;
use lampas_frame::Capture;
use lampas_model::vulkan::{DeviceInfo, FeatureBlock};

use crate::error::Error;

const HEADER_BYTES: usize = 16;
const HEADER_WORDS: usize = HEADER_BYTES / 8;
const GUARD_WORDS: usize = 8;
pub const REPLAY_API_VERSION: u32 = vk::API_VERSION_1_3;
const SYNCHRONIZATION_2_TYPE: u32 =
    vk::StructureType::PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES.as_raw() as u32;
const VULKAN_1_3_TYPE: u32 = vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES.as_raw() as u32;
const VULKAN_1_3_SYNCHRONIZATION_2_FIELD: usize =
    (std::mem::offset_of!(vk::PhysicalDeviceVulkan13Features, synchronization2) - HEADER_BYTES) / 4;
const VULKAN_1_3_DYNAMIC_RENDERING_FIELD: usize =
    (std::mem::offset_of!(vk::PhysicalDeviceVulkan13Features, dynamic_rendering) - HEADER_BYTES)
        / 4;
const SEPARATE_DEPTH_STENCIL_LAYOUTS_TYPE: u32 =
    vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES.as_raw() as u32;
const VULKAN_1_2_TYPE: u32 = vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES.as_raw() as u32;
const VULKAN_1_2_SEPARATE_DEPTH_STENCIL_LAYOUTS_FIELD: usize = (std::mem::offset_of!(
    vk::PhysicalDeviceVulkan12Features,
    separate_depth_stencil_layouts
) - HEADER_BYTES)
    / 4;
pub(crate) const CORE_TYPE: u32 = vk::StructureType::PHYSICAL_DEVICE_FEATURES_2.as_raw() as u32;
const CORE_SAMPLE_RATE_SHADING_FIELD: usize =
    std::mem::offset_of!(vk::PhysicalDeviceFeatures, sample_rate_shading) / 4;

pub struct Profile {
    pub api_version: u32,
    pub captured_api_version: u32,
    pub enabled_extensions: Vec<String>,
    pub instance_extensions: Vec<String>,
    pub blocks: Vec<FeatureBlock>,
}

impl Profile {
    pub fn of(capture: &Capture) -> Result<Self, Error> {
        let device = capture.devices.first().ok_or(Error::NoDevice)?;
        let captured_api_version = capture
            .instance
            .as_ref()
            .map(|instance| instance.api_version)
            .unwrap_or(REPLAY_API_VERSION);
        let multisampled = capture.objects.iter().any(|entry| match &entry.object {
            lampas_model::vulkan::Object::Image(image) => {
                image.samples != vk::SampleCountFlags::TYPE_1.as_raw()
            }
            _ => false,
        });
        Ok(Self {
            api_version: captured_api_version.max(REPLAY_API_VERSION),
            captured_api_version,
            enabled_extensions: device.enabled_extensions.clone(),
            instance_extensions: capture
                .instance
                .as_ref()
                .map(|instance| instance.enabled_extensions.clone())
                .unwrap_or_default(),
            blocks: harness(core_first(device), multisampled),
        })
    }

    pub fn extensions(&self, available: &[String]) -> (Vec<String>, Vec<String>) {
        let mut enabled = Vec::new();
        let mut missing = Vec::new();
        for extension in &self.enabled_extensions {
            if available.iter().any(|candidate| candidate == extension) {
                enabled.push(extension.clone());
            } else {
                missing.push(extension.clone());
            }
        }
        (enabled, missing)
    }

    pub fn instance_extensions(&self, available: &[String]) -> (Vec<String>, Vec<String>) {
        let mut enabled = Vec::new();
        let mut missing = Vec::new();
        for extension in &self.instance_extensions {
            if available.iter().any(|candidate| candidate == extension) {
                enabled.push(extension.clone());
            } else {
                missing.push(extension.clone());
            }
        }
        (enabled, missing)
    }

    pub fn missing_features(
        &self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
    ) -> Result<Vec<String>, Error> {
        let mut query = FeatureChain::build(&self.blocks);
        let head = query.head();
        unsafe { instance.get_physical_device_features2(physical, &mut *head) };
        Ok(query.unsupported(&self.blocks))
    }

    pub fn chain(&self) -> FeatureChain {
        FeatureChain::build(&self.blocks)
    }

    pub fn separate_depth_stencil_layouts(&self) -> bool {
        if let Some(block) = self
            .blocks
            .iter()
            .find(|block| block.structure_type == SEPARATE_DEPTH_STENCIL_LAYOUTS_TYPE)
        {
            return block.values.first().copied().unwrap_or(0) != 0;
        }
        self.blocks
            .iter()
            .find(|block| block.structure_type == VULKAN_1_2_TYPE)
            .and_then(|block| {
                block
                    .values
                    .get(VULKAN_1_2_SEPARATE_DEPTH_STENCIL_LAYOUTS_FIELD)
                    .copied()
            })
            .unwrap_or(0)
            != 0
    }
}

fn core_first(device: &DeviceInfo) -> Vec<FeatureBlock> {
    let core = vk::StructureType::PHYSICAL_DEVICE_FEATURES_2.as_raw() as u32;
    let mut blocks = device.enabled_features.clone();
    match blocks.iter().position(|block| block.structure_type == core) {
        Some(0) => blocks,
        Some(index) => {
            let mut reordered = Vec::with_capacity(blocks.len());
            reordered.push(blocks.remove(index));
            reordered.append(&mut blocks);
            reordered
        }
        None => {
            let mut reordered = vec![FeatureBlock::of(
                core,
                "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2",
                vec![0; size_of::<vk::PhysicalDeviceFeatures>() / 4],
            )];
            reordered.append(&mut blocks);
            reordered
        }
    }
}

fn harness(mut blocks: Vec<FeatureBlock>, multisampled: bool) -> Vec<FeatureBlock> {
    if multisampled {
        if !blocks.iter().any(|block| block.structure_type == CORE_TYPE) {
            blocks.insert(
                0,
                FeatureBlock::of(
                    CORE_TYPE,
                    "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2",
                    vec![0; size_of::<vk::PhysicalDeviceFeatures>() / 4],
                ),
            );
        }
        if let Some(core) = blocks
            .iter_mut()
            .find(|block| block.structure_type == CORE_TYPE)
            && let Some(value) = core.values.get_mut(CORE_SAMPLE_RATE_SHADING_FIELD)
        {
            *value = vk::TRUE;
        }
    }
    let synchronization_2 = blocks
        .iter_mut()
        .find(|block| block.structure_type == SYNCHRONIZATION_2_TYPE);
    if let Some(block) = synchronization_2
        && let Some(value) = block.values.first_mut()
    {
        *value = vk::TRUE;
    }
    let has_synchronization_2 = blocks
        .iter()
        .any(|block| block.structure_type == SYNCHRONIZATION_2_TYPE);
    let has_aggregate = blocks
        .iter()
        .any(|block| block.structure_type == VULKAN_1_3_TYPE);
    if !has_aggregate && (multisampled || !has_synchronization_2) {
        let mut values =
            vec![0; (size_of::<vk::PhysicalDeviceVulkan13Features>() - HEADER_BYTES) / 4];
        if let Some(value) = values.get_mut(VULKAN_1_3_SYNCHRONIZATION_2_FIELD) {
            *value = vk::TRUE;
        }
        if multisampled && let Some(value) = values.get_mut(VULKAN_1_3_DYNAMIC_RENDERING_FIELD) {
            *value = vk::TRUE;
        }
        blocks.push(FeatureBlock::of(
            VULKAN_1_3_TYPE,
            "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES",
            values,
        ));
        return blocks;
    }
    let aggregate = blocks
        .iter_mut()
        .find(|block| block.structure_type == VULKAN_1_3_TYPE);
    if let Some(block) = aggregate {
        if let Some(value) = block.values.get_mut(VULKAN_1_3_SYNCHRONIZATION_2_FIELD) {
            *value = vk::TRUE;
        }
        if multisampled
            && let Some(value) = block.values.get_mut(VULKAN_1_3_DYNAMIC_RENDERING_FIELD)
        {
            *value = vk::TRUE;
        }
    }
    blocks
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
        let mut storage = vec![0u64; total];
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

    pub fn head(&mut self) -> *mut vk::PhysicalDeviceFeatures2<'_> {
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

    pub fn enabled(&self, structure_type: u32, field: usize, blocks: &[FeatureBlock]) -> bool {
        for (index, block) in blocks.iter().enumerate() {
            if block.structure_type != structure_type {
                continue;
            }
            return self.values(index).get(field).copied().unwrap_or(0) != 0;
        }
        false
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
