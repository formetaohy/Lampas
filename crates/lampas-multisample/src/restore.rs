use std::collections::HashMap;

use ash::vk;

use crate::format::{NO_STENCIL_BIT as NO_STENCIL, SamplePacking, depth_kind};
use crate::gpu::{
    GpuError, RESTORE_COLOR_FRAG_SPIRV, RESTORE_DEPTH_FRAG_SPIRV, RESTORE_DEPTH_VERT_SPIRV,
    create_module, fail,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum PassKind {
    Color,
    Depth,
    Stencil,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct PassKey {
    kind: PassKind,
    format: i32,
    samples: u32,
    load: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct PipelineKey {
    pass: PassKey,
    sample: u32,
}

pub struct Restorer {
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    render_passes: HashMap<PassKey, vk::RenderPass>,
    color_pipelines: HashMap<PipelineKey, vk::Pipeline>,
    depth_pipelines: HashMap<PipelineKey, vk::Pipeline>,
    stencil_pipelines: HashMap<PipelineKey, vk::Pipeline>,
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
            render_passes: HashMap::new(),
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
            for (_, render_pass) in self.render_passes.drain() {
                device.destroy_render_pass(render_pass, None);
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

    pub fn render_pass(
        &mut self,
        device: &ash::Device,
        kind: PassKind,
        format: vk::Format,
        samples: vk::SampleCountFlags,
        load: bool,
    ) -> Result<vk::RenderPass, GpuError> {
        let key = PassKey {
            kind,
            format: format.as_raw(),
            samples: samples.as_raw(),
            load,
        };
        if let Some(render_pass) = self.render_passes.get(&key) {
            return Ok(*render_pass);
        }
        let render_pass = build_render_pass(device, key)?;
        self.render_passes.insert(key, render_pass);
        Ok(render_pass)
    }

    pub fn pipeline(
        &mut self,
        device: &ash::Device,
        kind: PassKind,
        format: vk::Format,
        samples: vk::SampleCountFlags,
        load: bool,
        sample: u32,
    ) -> Result<vk::Pipeline, GpuError> {
        let pass = PassKey {
            kind,
            format: format.as_raw(),
            samples: samples.as_raw(),
            load,
        };
        let key = PipelineKey { pass, sample };
        let cached = match kind {
            PassKind::Color => self.color_pipelines.get(&key).copied(),
            PassKind::Depth => self.depth_pipelines.get(&key).copied(),
            PassKind::Stencil => self.stencil_pipelines.get(&key).copied(),
        };
        if let Some(pipeline) = cached {
            return Ok(pipeline);
        }
        let render_pass = self.render_pass(device, kind, format, samples, load)?;
        let pipeline = build_pipeline(device, self.layout, key, render_pass)?;
        match kind {
            PassKind::Color => self.color_pipelines.insert(key, pipeline),
            PassKind::Depth => self.depth_pipelines.insert(key, pipeline),
            PassKind::Stencil => self.stencil_pipelines.insert(key, pipeline),
        };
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
    ) -> Result<(), GpuError> {
        let input_lanes =
            u32::try_from(input_offset_bytes / 4).map_err(|_| GpuError::LayoutOverflow {
                operation: "multisample restore offset",
            })?;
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
        Ok(())
    }
}

fn push_bytes(push: &[u32; 6]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), 24) }
}

fn build_render_pass(device: &ash::Device, key: PassKey) -> Result<vk::RenderPass, GpuError> {
    let format = vk::Format::from_raw(key.format);
    let load = if key.load {
        vk::AttachmentLoadOp::LOAD
    } else {
        vk::AttachmentLoadOp::CLEAR
    };
    let layout = match key.kind {
        PassKind::Color => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        PassKind::Depth | PassKind::Stencil => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let attachment = match key.kind {
        PassKind::Color => vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::from_raw(key.samples))
            .load_op(load)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(layout)
            .final_layout(layout),
        PassKind::Depth | PassKind::Stencil => vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::from_raw(key.samples))
            .load_op(load)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(load)
            .stencil_store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(layout)
            .final_layout(layout),
    };
    let reference = vk::AttachmentReference::default()
        .attachment(0)
        .layout(layout);
    let colors = [reference];
    let mut subpass =
        vk::SubpassDescription::default().pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS);
    match key.kind {
        PassKind::Color => subpass = subpass.color_attachments(&colors),
        PassKind::Depth | PassKind::Stencil => {
            subpass.p_depth_stencil_attachment = std::ptr::from_ref(&reference);
        }
    }
    let attachments = [attachment];
    let subpasses = [subpass];
    let info = vk::RenderPassCreateInfo::default()
        .attachments(&attachments)
        .subpasses(&subpasses);
    unsafe { device.create_render_pass(&info, None) }
        .map_err(|result| fail("vkCreateRenderPass", result))
}

fn build_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    key: PipelineKey,
    render_pass: vk::RenderPass,
) -> Result<vk::Pipeline, GpuError> {
    let vertex_module = create_module(device, RESTORE_DEPTH_VERT_SPIRV)?;
    let (fragment, created) = match key.pass.kind {
        PassKind::Color => {
            let fragment = match create_module(device, RESTORE_COLOR_FRAG_SPIRV) {
                Ok(module) => module,
                Err(error) => {
                    unsafe { device.destroy_shader_module(vertex_module, None) };
                    return Err(error);
                }
            };
            let created =
                create_pipeline(device, layout, render_pass, key, vertex_module, fragment);
            (fragment, created)
        }
        PassKind::Depth | PassKind::Stencil => {
            let fragment = match create_module(device, RESTORE_DEPTH_FRAG_SPIRV) {
                Ok(module) => module,
                Err(error) => {
                    unsafe { device.destroy_shader_module(vertex_module, None) };
                    return Err(error);
                }
            };
            let created =
                create_pipeline(device, layout, render_pass, key, vertex_module, fragment);
            (fragment, created)
        }
    };
    unsafe {
        device.destroy_shader_module(vertex_module, None);
        device.destroy_shader_module(fragment, None);
    }
    created
}

fn create_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    key: PipelineKey,
    vertex_module: vk::ShaderModule,
    fragment_module: vk::ShaderModule,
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
    let masks = [sample_mask(key.sample)];
    let mut multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::from_raw(key.pass.samples));
    multisample.p_sample_mask = masks.as_ptr();
    let color_write = vk::ColorComponentFlags::R
        | vk::ColorComponentFlags::G
        | vk::ColorComponentFlags::B
        | vk::ColorComponentFlags::A;
    let blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .blend_enable(false)
        .color_write_mask(color_write);
    let blend_attachments = [blend_attachment];
    let color_blend = match key.pass.kind {
        PassKind::Color => {
            vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments)
        }
        PassKind::Depth | PassKind::Stencil => vk::PipelineColorBlendStateCreateInfo::default(),
    };
    let stencil = key.pass.kind == PassKind::Stencil;
    let depth = key.pass.kind == PassKind::Depth;
    let stencil_op = vk::StencilOpState::default()
        .fail_op(vk::StencilOp::KEEP)
        .pass_op(if stencil {
            vk::StencilOp::REPLACE
        } else {
            vk::StencilOp::KEEP
        })
        .depth_fail_op(vk::StencilOp::KEEP)
        .compare_op(vk::CompareOp::ALWAYS)
        .compare_mask(0)
        .write_mask(if stencil { 0xFF } else { 0 })
        .reference(0xFF);
    let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(depth)
        .depth_write_enable(depth)
        .depth_compare_op(vk::CompareOp::ALWAYS)
        .stencil_test_enable(stencil)
        .front(stencil_op)
        .back(stencil_op);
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
        .depth_stencil_state(&depth_stencil)
        .color_blend_state(&color_blend)
        .dynamic_state(&dynamic)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(0);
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

fn sample_mask(sample: u32) -> vk::SampleMask {
    1u32.wrapping_shl(sample)
}
