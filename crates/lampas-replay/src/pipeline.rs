use std::ffi::CString;

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{
    DescriptorSetLayout, GraphicsPipeline, Object, PipelineLayout, StencilOpState,
};

use crate::context::{Context, c_string, raw_stage_flags};
use crate::error::{Error, check};
use crate::object::Scene;

pub fn create_pipelines(
    scene: &mut Scene,
    context: &Context,
    capture: &Capture,
) -> Result<(), Error> {
    for entry in capture.objects.iter() {
        match &entry.object {
            Object::GraphicsPipeline(pipeline) => {
                scene.create_graphics_pipeline(context, entry.id, pipeline)?;
            }
            Object::ComputePipeline(pipeline) => {
                scene.create_compute_pipeline(context, entry.id, pipeline)?;
            }
            _ => {}
        }
    }
    Ok(())
}

impl Scene {
    pub fn create_set_layout(
        &mut self,
        context: &Context,
        id: ObjectId,
        layout: &DescriptorSetLayout,
    ) -> Result<(), Error> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = layout
            .bindings
            .iter()
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding.binding)
                    .descriptor_type(vk::DescriptorType::from_raw(binding.descriptor_type as i32))
                    .descriptor_count(binding.count)
                    .stage_flags(raw_stage_flags(binding.stages))
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let handle = check("vkCreateDescriptorSetLayout", unsafe {
            context.device.create_descriptor_set_layout(&info, None)
        })?;
        self.set_layouts.insert(id, handle);
        Ok(())
    }

    pub fn create_pipeline_layout(
        &mut self,
        context: &Context,
        id: ObjectId,
        layout: &PipelineLayout,
    ) -> Result<(), Error> {
        let set_layouts: Vec<vk::DescriptorSetLayout> = layout
            .set_layouts
            .iter()
            .map(|set| {
                self.set_layouts
                    .get(set)
                    .copied()
                    .ok_or(Error::MissingObject(set.raw()))
            })
            .collect::<Result<_, _>>()?;
        let ranges = if layout.push_constant_size == 0 {
            Vec::new()
        } else {
            vec![
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE)
                    .offset(0)
                    .size(layout.push_constant_size),
            ]
        };
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&ranges);
        let handle = check("vkCreatePipelineLayout", unsafe {
            context.device.create_pipeline_layout(&info, None)
        })?;
        self.pipeline_layouts.insert(id, handle);
        Ok(())
    }

    pub fn create_graphics_pipeline(
        &mut self,
        context: &Context,
        id: ObjectId,
        pipeline: &GraphicsPipeline,
    ) -> Result<(), Error> {
        if pipeline.stages.is_empty() {
            return Err(Error::MissingShaderStages(id));
        }
        let entry_points: Vec<CString> = pipeline
            .stages
            .iter()
            .map(|stage| c_string(&stage.entry_point))
            .collect();
        let stages: Vec<vk::PipelineShaderStageCreateInfo> = pipeline
            .stages
            .iter()
            .zip(entry_points.iter())
            .map(|(stage, entry)| {
                let module = self
                    .shaders
                    .get(&stage.module)
                    .copied()
                    .ok_or(Error::MissingObject(stage.module.raw()))?;
                Ok(vk::PipelineShaderStageCreateInfo::default()
                    .stage(raw_stage_flags(stage.stage))
                    .module(module)
                    .name(entry.as_c_str()))
            })
            .collect::<Result<_, Error>>()?;
        let bindings: Vec<vk::VertexInputBindingDescription> = pipeline
            .vertex_bindings
            .iter()
            .map(|binding| {
                vk::VertexInputBindingDescription::default()
                    .binding(binding.binding)
                    .stride(binding.stride)
                    .input_rate(vk::VertexInputRate::from_raw(binding.input_rate as i32))
            })
            .collect();
        let attributes: Vec<vk::VertexInputAttributeDescription> = pipeline
            .vertex_attributes
            .iter()
            .map(|attribute| {
                vk::VertexInputAttributeDescription::default()
                    .location(attribute.location)
                    .binding(attribute.binding)
                    .format(vk::Format::from_raw(attribute.format as i32))
                    .offset(attribute.offset)
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&bindings)
            .vertex_attribute_descriptions(&attributes);
        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::from_raw(pipeline.topology as i32))
            .primitive_restart_enable(pipeline.primitive_restart);
        let tessellation = (pipeline.patch_control_points > 0).then(|| {
            vk::PipelineTessellationStateCreateInfo::default()
                .patch_control_points(pipeline.patch_control_points)
        });
        let viewports: Vec<vk::Viewport> = if pipeline.viewports.is_empty() {
            vec![vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }]
        } else {
            pipeline
                .viewports
                .iter()
                .map(|viewport| vk::Viewport {
                    x: viewport.x,
                    y: viewport.y,
                    width: viewport.width,
                    height: viewport.height,
                    min_depth: viewport.min_depth,
                    max_depth: viewport.max_depth,
                })
                .collect()
        };
        let scissors: Vec<vk::Rect2D> = if pipeline.scissors.is_empty() {
            vec![vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 1,
                    height: 1,
                },
            }]
        } else {
            pipeline
                .scissors
                .iter()
                .map(|scissor| vk::Rect2D {
                    offset: vk::Offset2D {
                        x: scissor.offset[0],
                        y: scissor.offset[1],
                    },
                    extent: vk::Extent2D {
                        width: scissor.extent[0],
                        height: scissor.extent[1],
                    },
                })
                .collect()
        };
        let viewport = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewports)
            .scissors(&scissors);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(pipeline.depth_clamp)
            .rasterizer_discard_enable(pipeline.rasterizer_discard)
            .polygon_mode(vk::PolygonMode::from_raw(pipeline.polygon_mode as i32))
            .cull_mode(vk::CullModeFlags::from_raw(pipeline.cull_mode))
            .front_face(vk::FrontFace::from_raw(pipeline.front_face as i32))
            .depth_bias_enable(pipeline.depth_bias_enable)
            .depth_bias_constant_factor(pipeline.depth_bias[0])
            .depth_bias_clamp(pipeline.depth_bias[1])
            .depth_bias_slope_factor(pipeline.depth_bias[2])
            .line_width(pipeline.line_width);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::from_raw(pipeline.samples))
            .sample_shading_enable(pipeline.sample_shading)
            .alpha_to_coverage_enable(pipeline.alpha_to_coverage)
            .alpha_to_one_enable(pipeline.alpha_to_one);
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(pipeline.depth_test)
            .depth_write_enable(pipeline.depth_write)
            .depth_compare_op(vk::CompareOp::from_raw(pipeline.depth_compare as i32))
            .depth_bounds_test_enable(pipeline.depth_bounds_test)
            .stencil_test_enable(pipeline.stencil_test)
            .front(stencil_state(&pipeline.stencil_front))
            .back(stencil_state(&pipeline.stencil_back));
        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = pipeline
            .color_attachments
            .iter()
            .map(|attachment| {
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(attachment.blend_enable)
                    .src_color_blend_factor(vk::BlendFactor::from_raw(
                        attachment.source_color as i32,
                    ))
                    .dst_color_blend_factor(vk::BlendFactor::from_raw(
                        attachment.destination_color as i32,
                    ))
                    .color_blend_op(vk::BlendOp::from_raw(attachment.color_op as i32))
                    .src_alpha_blend_factor(vk::BlendFactor::from_raw(
                        attachment.source_alpha as i32,
                    ))
                    .dst_alpha_blend_factor(vk::BlendFactor::from_raw(
                        attachment.destination_alpha as i32,
                    ))
                    .alpha_blend_op(vk::BlendOp::from_raw(attachment.alpha_op as i32))
                    .color_write_mask(vk::ColorComponentFlags::from_raw(attachment.write_mask))
            })
            .collect();
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(pipeline.logic_op_enable)
            .logic_op(vk::LogicOp::from_raw(pipeline.logic_op as i32))
            .attachments(&blend_attachments)
            .blend_constants(pipeline.blend_constants);
        let dynamic_states: Vec<vk::DynamicState> = pipeline
            .dynamic_states
            .iter()
            .map(|state| vk::DynamicState::from_raw(*state as i32))
            .collect();
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let layout = self
            .pipeline_layouts
            .get(&pipeline.layout)
            .copied()
            .ok_or(Error::MissingObject(pipeline.layout.raw()))?;
        let render_pass = match pipeline.render_pass {
            Some(render_pass) => self
                .render_passes
                .get(&render_pass)
                .copied()
                .ok_or(Error::MissingObject(render_pass.raw()))?,
            None => vk::RenderPass::null(),
        };
        let color_formats: Vec<vk::Format> = pipeline
            .rendering_color_formats
            .iter()
            .map(|format| vk::Format::from_raw(*format as i32))
            .collect();
        let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(&color_formats)
            .depth_attachment_format(vk::Format::from_raw(pipeline.rendering_depth_format as i32))
            .stencil_attachment_format(vk::Format::from_raw(
                pipeline.rendering_stencil_format as i32,
            ));
        let mut info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic)
            .layout(layout)
            .render_pass(render_pass)
            .subpass(pipeline.subpass);
        if let Some(tessellation) = tessellation.as_ref() {
            info = info.tessellation_state(tessellation);
        }
        if pipeline.render_pass.is_none() {
            info = info.push_next(&mut rendering_info);
        }
        let pipelines = unsafe {
            context.device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&info),
                None,
            )
        }
        .map_err(|(_, source)| Error::Vulkan {
            call: "vkCreateGraphicsPipelines",
            source,
        })?;
        self.graphics_pipelines.insert(id, pipelines[0]);
        Ok(())
    }

    pub fn create_compute_pipeline(
        &mut self,
        context: &Context,
        id: ObjectId,
        pipeline: &lampas_model::vulkan::ComputePipeline,
    ) -> Result<(), Error> {
        let module = self
            .shaders
            .get(&pipeline.stage.module)
            .copied()
            .ok_or(Error::MissingObject(pipeline.stage.module.raw()))?;
        let layout = self
            .pipeline_layouts
            .get(&pipeline.layout)
            .copied()
            .ok_or(Error::MissingObject(pipeline.layout.raw()))?;
        let entry = c_string(&pipeline.stage.entry_point);
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(raw_stage_flags(pipeline.stage.stage))
            .module(module)
            .name(entry.as_c_str());
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout);
        let pipelines = unsafe {
            context.device.create_compute_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&info),
                None,
            )
        }
        .map_err(|(_, source)| Error::Vulkan {
            call: "vkCreateComputePipelines",
            source,
        })?;
        self.compute_pipelines.insert(id, pipelines[0]);
        Ok(())
    }
}

fn stencil_state(state: &StencilOpState) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(vk::StencilOp::from_raw(state.fail_op as i32))
        .pass_op(vk::StencilOp::from_raw(state.pass_op as i32))
        .depth_fail_op(vk::StencilOp::from_raw(state.depth_fail_op as i32))
        .compare_op(vk::CompareOp::from_raw(state.compare_op as i32))
        .compare_mask(state.compare_mask)
        .write_mask(state.write_mask)
        .reference(state.reference)
}
