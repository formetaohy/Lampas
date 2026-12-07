use std::collections::HashMap;

use ash::vk;

use crate::format::{NO_STENCIL_BIT as NO_STENCIL, SamplePacking, depth_kind};
use crate::gpu::{
    GpuError, RESTORE_COLOR_FRAG_SPIRV, RESTORE_DEPTH_FRAG_SPIRV, RESTORE_DEPTH_VERT_SPIRV,
    create_module, fail,
};

pub struct Restorer {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    color_pipelines: HashMap<(u32, u32), vk::Pipeline>,
    depth_pipelines: HashMap<(u32, u32), vk::Pipeline>,
    stencil_pipelines: HashMap<(u32, u32), vk::Pipeline>,
}

impl Restorer {
    pub fn create(device: &ash::Device) -> Result<Self, GpuError> {
        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)];
        let set_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { device.create_descriptor_set_layout(&set_info, None) }
            .map_err(|result| fail("vkCreateDescriptorSetLayout", result))?;
        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(24);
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
        Ok(Self {
            set_layout,
            layout,
            color_pipelines: HashMap::new(),
            depth_pipelines: HashMap::new(),
            stencil_pipelines: HashMap::new(),
        })
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for (_, pipeline) in self.color_pipelines.drain() {
                device.destroy_pipeline(pipeline, None);
            }
            for (_, pipeline) in self.depth_pipelines.drain() {
                device.destroy_pipeline(pipeline, None);
            }
            for (_, pipeline) in self.stencil_pipelines.drain() {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }

    pub fn set_layout(&self) -> vk::DescriptorSetLayout {
        self.set_layout
    }

    pub fn input_descriptor_write<'a>(
        set: vk::DescriptorSet,
        buffer: vk::Buffer,
        buffer_info: &'a mut vk::DescriptorBufferInfo,
    ) -> vk::WriteDescriptorSet<'a> {
        *buffer_info = vk::DescriptorBufferInfo::default()
            .buffer(buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(buffer_info))
    }

    pub fn color_pipeline(
        &mut self,
        device: &ash::Device,
        view_format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> Result<vk::Pipeline, GpuError> {
        let key = (view_format.as_raw() as u32, samples.as_raw());
        if let Some(pipeline) = self.color_pipelines.get(&key) {
            return Ok(*pipeline);
        }
        let pipeline = color_pipeline(device, self.layout, view_format, samples)?;
        self.color_pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    pub fn depth_pipeline(
        &mut self,
        device: &ash::Device,
        format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> Result<vk::Pipeline, GpuError> {
        let key = (format.as_raw() as u32, samples.as_raw());
        if let Some(pipeline) = self.depth_pipelines.get(&key) {
            return Ok(*pipeline);
        }
        let pipeline = graphics_pipeline(device, self.layout, format, samples, DepthMode::Depth)?;
        self.depth_pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    pub fn stencil_pipeline(
        &mut self,
        device: &ash::Device,
        format: vk::Format,
        samples: vk::SampleCountFlags,
    ) -> Result<vk::Pipeline, GpuError> {
        let key = (format.as_raw() as u32, samples.as_raw());
        if let Some(pipeline) = self.stencil_pipelines.get(&key) {
            return Ok(*pipeline);
        }
        let pipeline = graphics_pipeline(device, self.layout, format, samples, DepthMode::Stencil)?;
        self.stencil_pipelines.insert(key, pipeline);
        Ok(pipeline)
    }

    pub fn record_graphics(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        pipeline: vk::Pipeline,
        descriptor: vk::DescriptorSet,
        width: u32,
        height: u32,
        packing: SamplePacking,
        input_offset_bytes: u64,
        target_sample: u32,
        stencil_bit: u32,
    ) {
        let input_lanes = u32::try_from(input_offset_bytes / 4)
            .expect("lampas multisample restore offset exceeds u32 lanes");
        let kind = match packing {
            SamplePacking::Stencil8 => 0,
            SamplePacking::Color { texel_bytes } => texel_bytes,
            depth @ (SamplePacking::Depth16
            | SamplePacking::Depth24
            | SamplePacking::Depth32Float) => depth_kind(depth),
        };
        let push: [u32; 6] = [width, height, kind, input_lanes, target_sample, stencil_bit];
        unsafe {
            device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.layout,
                0,
                std::slice::from_ref(&descriptor),
                &[],
            );
            device.cmd_push_constants(
                command_buffer,
                self.layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                push_bytes(&push),
            );
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: width as f32,
                height: height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D { width, height },
            };
            device.cmd_set_viewport(command_buffer, 0, std::slice::from_ref(&viewport));
            device.cmd_set_scissor(command_buffer, 0, std::slice::from_ref(&scissor));
            if stencil_bit != NO_STENCIL {
                device.cmd_set_stencil_reference(
                    command_buffer,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    1 << stencil_bit,
                );
                device.cmd_set_stencil_write_mask(
                    command_buffer,
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    1 << stencil_bit,
                );
            }
            device.cmd_draw(command_buffer, 3, 1, 0, 0);
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DepthMode {
    Depth,
    Stencil,
}

fn push_bytes(push: &[u32; 6]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), 24) }
}

fn base_pipeline<'a>(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    fragment_module: vk::ShaderModule,
    vertex_module: vk::ShaderModule,
    samples: vk::SampleCountFlags,
    depth_stencil: &'a vk::PipelineDepthStencilStateCreateInfo<'a>,
    color_blend_attachments: &'a [vk::PipelineColorBlendAttachmentState],
    rendering: &'a mut vk::PipelineRenderingCreateInfo<'a>,
) -> Result<vk::Pipeline, GpuError> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex_module)
            .name(c"main"),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment_module)
            .name(c"main"),
    ];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewports = [vk::Viewport::default()];
    let scissors = [vk::Rect2D::default()];
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(samples)
        .sample_shading_enable(true)
        .min_sample_shading(1.0);
    let color_blend =
        vk::PipelineColorBlendStateCreateInfo::default().attachments(color_blend_attachments);
    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::STENCIL_REFERENCE,
        vk::DynamicState::STENCIL_WRITE_MASK,
    ];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&input_assembly)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization)
        .multisample_state(&multisample)
        .depth_stencil_state(depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(rendering);
    let created = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&info),
            None,
        )
    };
    match created {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, result)) => Err(fail("vkCreateGraphicsPipelines", result)),
    }
}

fn color_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    view_format: vk::Format,
    samples: vk::SampleCountFlags,
) -> Result<vk::Pipeline, GpuError> {
    let vertex_module = create_module(device, RESTORE_DEPTH_VERT_SPIRV)?;
    let fragment_module = create_module(device, RESTORE_COLOR_FRAG_SPIRV)?;
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default();
    let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(
            vk::ColorComponentFlags::R
                | vk::ColorComponentFlags::G
                | vk::ColorComponentFlags::B
                | vk::ColorComponentFlags::A,
        );
    let blend_attachments = [blend_attachment];
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(std::slice::from_ref(&view_format));
    let created = base_pipeline(
        device,
        layout,
        fragment_module,
        vertex_module,
        samples,
        &depth_stencil,
        &blend_attachments,
        &mut rendering,
    );
    unsafe {
        device.destroy_shader_module(vertex_module, None);
        device.destroy_shader_module(fragment_module, None);
    }
    created
}

fn graphics_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    mode: DepthMode,
) -> Result<vk::Pipeline, GpuError> {
    let vertex_module = create_module(device, RESTORE_DEPTH_VERT_SPIRV)?;
    let fragment_module = create_module(device, RESTORE_DEPTH_FRAG_SPIRV)?;
    let stencil_test = mode == DepthMode::Stencil;
    let stencil_op = vk::StencilOpState::default()
        .fail_op(vk::StencilOp::KEEP)
        .pass_op(if stencil_test {
            vk::StencilOp::REPLACE
        } else {
            vk::StencilOp::KEEP
        })
        .depth_fail_op(vk::StencilOp::KEEP)
        .compare_op(vk::CompareOp::ALWAYS)
        .compare_mask(0)
        .write_mask(if stencil_test { 0xFF } else { 0 })
        .reference(0xFF);
    let depth_write = mode == DepthMode::Depth;
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth_write)
        .depth_write_enable(depth_write)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(stencil_test)
        .front(stencil_op)
        .back(stencil_op);
    let color_blend_attachments: [vk::PipelineColorBlendAttachmentState; 0] = [];
    let (depth_format, stencil_format) = match mode {
        DepthMode::Depth => (format, vk::Format::UNDEFINED),
        DepthMode::Stencil => (vk::Format::UNDEFINED, format),
    };
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .depth_attachment_format(depth_format)
        .stencil_attachment_format(stencil_format);
    let created = base_pipeline(
        device,
        layout,
        fragment_module,
        vertex_module,
        samples,
        &depth_stencil,
        &color_blend_attachments,
        &mut rendering,
    );
    unsafe {
        device.destroy_shader_module(vertex_module, None);
        device.destroy_shader_module(fragment_module, None);
    }
    created
}
