use ash::vk;

use crate::format::{SamplePacking, depth_kind, dispatch_groups};

pub const EXTRACT_COLOR_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/extract_color.spv"));
pub const EXTRACT_DEPTH_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/extract_depth.spv"));
pub const EXTRACT_STENCIL_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/extract_stencil.spv"));
pub const RESTORE_COLOR_FRAG_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/restore_color_frag.spv"));
pub const RESTORE_DEPTH_VERT_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/restore_depth_vert.spv"));
pub const RESTORE_DEPTH_FRAG_SPIRV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/restore_depth_frag.spv"));

#[derive(Debug)]
pub enum GpuError {
    Vulkan {
        operation: &'static str,
        result: vk::Result,
    },
    LayoutOverflow {
        operation: &'static str,
    },
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuError::Vulkan { operation, result } => {
                write!(formatter, "{} failed: {}", operation, result)
            }
            GpuError::LayoutOverflow { operation } => {
                write!(formatter, "{} exceeds the supported size bound", operation)
            }
        }
    }
}

impl std::error::Error for GpuError {}

pub(crate) fn fail(operation: &'static str, result: vk::Result) -> GpuError {
    GpuError::Vulkan { operation, result }
}

pub(crate) fn create_module(
    device: &ash::Device,
    bytes: &[u8],
) -> Result<vk::ShaderModule, GpuError> {
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect();
    let info = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { device.create_shader_module(&info, None) }
        .map_err(|result| fail("vkCreateShaderModule", result))
}

pub(crate) fn compute_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    spirv: &[u8],
) -> Result<vk::Pipeline, GpuError> {
    let module = create_module(device, spirv)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let created = unsafe {
        device.create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&info),
            None,
        )
    };
    unsafe { device.destroy_shader_module(module, None) };
    match created {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, result)) => Err(fail("vkCreateComputePipelines", result)),
    }
}

pub struct Extractor {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    color_pipeline: vk::Pipeline,
    depth_pipeline: vk::Pipeline,
    stencil_pipeline: vk::Pipeline,
}

impl Extractor {
    pub fn create(device: &ash::Device) -> Result<Self, GpuError> {
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { device.create_descriptor_set_layout(&set_layout_info, None) }
            .map_err(|result| fail("vkCreateDescriptorSetLayout", result))?;
        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(32);
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&set_layout))
            .push_constant_ranges(std::slice::from_ref(&push));
        let layout = match unsafe { device.create_pipeline_layout(&layout_info, None) } {
            Ok(layout) => layout,
            Err(result) => {
                unsafe { device.destroy_descriptor_set_layout(set_layout, None) };
                return Err(fail("vkCreatePipelineLayout", result));
            }
        };
        let color_pipeline = compute_pipeline(device, layout, EXTRACT_COLOR_SPIRV);
        let depth_pipeline = compute_pipeline(device, layout, EXTRACT_DEPTH_SPIRV);
        let stencil_pipeline = compute_pipeline(device, layout, EXTRACT_STENCIL_SPIRV);
        match (color_pipeline, depth_pipeline, stencil_pipeline) {
            (Ok(color_pipeline), Ok(depth_pipeline), Ok(stencil_pipeline)) => Ok(Self {
                set_layout,
                layout,
                color_pipeline,
                depth_pipeline,
                stencil_pipeline,
            }),
            (color, depth, stencil) => {
                if let Ok(pipeline) = color {
                    unsafe { device.destroy_pipeline(pipeline, None) };
                }
                if let Ok(pipeline) = depth {
                    unsafe { device.destroy_pipeline(pipeline, None) };
                }
                if let Ok(pipeline) = stencil {
                    unsafe { device.destroy_pipeline(pipeline, None) };
                }
                unsafe {
                    device.destroy_pipeline_layout(layout, None);
                    device.destroy_descriptor_set_layout(set_layout, None);
                }
                let result = color
                    .err()
                    .or_else(|| depth.err())
                    .or_else(|| stencil.err())
                    .expect("lampas extractor keeps the failing pipeline creation");
                Err(result)
            }
        }
    }

    pub fn destroy(&self, device: &ash::Device) {
        unsafe {
            device.destroy_pipeline(self.color_pipeline, None);
            device.destroy_pipeline(self.depth_pipeline, None);
            device.destroy_pipeline(self.stencil_pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }

    pub fn set_layout(&self) -> vk::DescriptorSetLayout {
        self.set_layout
    }

    pub fn record(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        descriptor: vk::DescriptorSet,
        packing: SamplePacking,
        origin: [u32; 2],
        width: u32,
        height: u32,
        sample: u32,
        output_offset_bytes: u64,
    ) -> Result<(), GpuError> {
        let texels = u32::try_from(u64::from(width) * u64::from(height)).map_err(|_| {
            GpuError::LayoutOverflow {
                operation: "multisample extraction plane",
            }
        })?;
        let invocations = u32::try_from(packing.invocations(width, height)).map_err(|_| {
            GpuError::LayoutOverflow {
                operation: "multisample extraction dispatch",
            }
        })?;
        let output_lanes =
            u32::try_from(output_offset_bytes / 4).map_err(|_| GpuError::LayoutOverflow {
                operation: "multisample extraction staging offset",
            })?;
        let (pipeline, kind) = match packing {
            SamplePacking::Color { texel_bytes } => (self.color_pipeline, texel_bytes),
            SamplePacking::Stencil8 => (self.stencil_pipeline, 0),
            depth => (self.depth_pipeline, depth_kind(depth)),
        };
        let push: [u32; 8] = [
            width,
            texels,
            origin[0],
            origin[1],
            0,
            sample,
            kind,
            output_lanes,
        ];
        unsafe {
            device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                std::slice::from_ref(&descriptor),
                &[],
            );
            device.cmd_push_constants(
                command_buffer,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck_push(&push),
            );
            device.cmd_dispatch(command_buffer, dispatch_groups(invocations), 1, 1);
        }
        Ok(())
    }
}

fn bytemuck_push(push: &[u32; 8]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), 32) }
}

pub fn extract_descriptor_writes<'a>(
    set: vk::DescriptorSet,
    view: vk::ImageView,
    layout: vk::ImageLayout,
    buffer: vk::Buffer,
    image_info: &'a mut vk::DescriptorImageInfo,
    buffer_info: &'a mut vk::DescriptorBufferInfo,
) -> [vk::WriteDescriptorSet<'a>; 2] {
    *image_info = vk::DescriptorImageInfo::default()
        .image_layout(layout)
        .image_view(view)
        .sampler(vk::Sampler::null());
    *buffer_info = vk::DescriptorBufferInfo::default()
        .buffer(buffer)
        .offset(0)
        .range(vk::WHOLE_SIZE);
    [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(std::slice::from_ref(image_info)),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(buffer_info)),
    ]
}
