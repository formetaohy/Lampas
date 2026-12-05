use std::collections::{BTreeSet, HashMap};

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_image::PixelFormat;
use lampas_model::vulkan::layout::aspect_flag;
use lampas_model::vulkan::{
    Attachment, BufferBarrier, Command, Content, DescriptorBindingContent, DynamicState,
    ImageBarrier, MemoryBarrier, Object, SemaphoreSignal, Submission, SubresourceRange,
};

use crate::context::{Context, image_layout, raw_clear};
use crate::descriptor;
use crate::error::{Error, check};
use crate::object::Scene;

#[derive(Clone, Debug)]
pub struct Options {
    pub compare: bool,
    pub validate: bool,
    pub boundary: Option<Boundary>,
}

#[derive(Clone, Copy, Debug)]
pub struct Boundary {
    pub event: u32,
    pub depth: u32,
    pub resource: Option<ObjectId>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            compare: true,
            validate: false,
            boundary: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Comparison {
    pub identical: bool,
    pub total_bytes: u64,
    pub differing_bytes: u64,
    pub max_difference: u8,
    pub first_difference: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub device: String,
    pub image: ObjectId,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub aspect: lampas_image::ImageAspect,
    pub pixels: Vec<u8>,
    pub comparison: Option<Comparison>,
    pub warnings: Vec<String>,
    pub submissions: usize,
    pub command_buffers: usize,
    pub boundary: Option<u32>,
}

pub fn replay(capture: &Capture, options: &Options) -> Result<Report, Error> {
    trace("create context");
    let context = Context::create(capture, options.validate)?;
    trace("create scene");
    let mut warnings = capture.warnings.clone();
    warnings.extend(context.warnings.iter().cloned());
    let mut scene = Scene::create(&context, capture)?;
    trace("create descriptors");
    descriptor::create_descriptors(&mut scene, &context, capture, &mut warnings)?;
    trace("upload contents");
    let (upload_queue, upload_family) = context.upload_queue(capture)?;
    crate::content::upload(
        &mut scene,
        &context,
        upload_queue,
        upload_family,
        &mut warnings,
    )?;
    let remaining = options
        .boundary
        .map(|boundary| locate(capture, boundary))
        .transpose()?;
    let mut replayer = Replayer {
        scene,
        context,
        warnings,
        bound_layouts: HashMap::new(),
        bind_points: HashMap::new(),
        bound_pipelines: HashMap::new(),
        secondaries: Vec::new(),
        command_buffer_count: 0,
        descriptor_sequence: 0,
        remaining,
    };
    trace("execute");
    replayer.execute(capture)?;
    trace("readback");
    let target = options.boundary.and_then(|boundary| boundary.resource);
    let readback = replayer.readback(capture, options.compare, target)?;
    trace("report");
    let report = Report {
        device: replayer.context.name.clone(),
        image: readback.image,
        width: readback.width,
        height: readback.height,
        format: readback.format,
        aspect: readback.aspect,
        pixels: readback.pixels,
        comparison: readback.comparison,
        warnings: std::mem::take(&mut replayer.warnings),
        submissions: capture.submissions().count(),
        command_buffers: replayer.command_buffer_count,
        boundary: options.boundary.map(|boundary| boundary.event),
    };
    Ok(report)
}

fn locate(capture: &Capture, boundary: Boundary) -> Result<Remaining, Error> {
    let frame = lampas_frame::Frame::build(capture);
    let event = frame
        .events
        .iter()
        .find(|event| event.id.raw() == boundary.event)
        .ok_or(Error::MissingEvent(boundary.event))?;
    Ok(Remaining {
        commands: event.command_end as usize,
    })
}

struct Replayer {
    scene: Scene,
    context: Context,
    warnings: Vec<String>,
    bound_layouts: HashMap<vk::CommandBuffer, vk::PipelineLayout>,
    bind_points: HashMap<vk::CommandBuffer, vk::PipelineBindPoint>,
    bound_pipelines: HashMap<vk::CommandBuffer, ObjectId>,
    secondaries: Vec<(u32, vk::CommandBuffer)>,
    command_buffer_count: usize,
    descriptor_sequence: u64,
    remaining: Option<Remaining>,
}

#[derive(Clone, Copy, Debug)]
struct Remaining {
    commands: usize,
}

#[derive(Clone)]
enum PassState {
    RenderPass {
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        subpass: u32,
        render_pass_id: ObjectId,
        views: Vec<ObjectId>,
    },
    DynamicRendering {
        flags: vk::RenderingFlags,
        view_mask: u32,
        colors: Vec<vk::Format>,
        depth: vk::Format,
        stencil: vk::Format,
        samples: vk::SampleCountFlags,
    },
}

impl Replayer {
    fn record_primary(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        recording: u32,
        family: u32,
    ) -> Result<(), Error> {
        let info = capture
            .recordings
            .get(&recording)
            .copied()
            .ok_or(Error::MissingObject(recording))?;
        if info.level != vk::CommandBufferLevel::PRIMARY.as_raw() as u32 {
            return Err(Error::UnsupportedCommand(
                "primary submission of a secondary",
            ));
        }
        let begin = capture.recording_begin(recording).unwrap_or_default();
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::from_raw(begin.usage));
        check("vkBeginCommandBuffer", unsafe {
            self.context
                .device
                .begin_command_buffer(buffer, &begin_info)
        })?;
        let mut visited = BTreeSet::new();
        let mut passes = Vec::new();
        self.record_recording(
            capture,
            buffer,
            recording,
            &mut visited,
            &mut passes,
            family,
        )?;
        check("vkEndCommandBuffer", unsafe {
            self.context.device.end_command_buffer(buffer)
        })
    }

    fn record_recording(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        recording: u32,
        visited: &mut BTreeSet<u32>,
        passes: &mut Vec<PassState>,
        family: u32,
    ) -> Result<(), Error> {
        if !visited.insert(recording) {
            self.warnings.push(format!(
                "recording {recording} executes itself recursively and was inlined once"
            ));
            return Ok(());
        }
        let commands = capture.commands_arc(recording).unwrap_or_default();
        let mut cut = false;
        for command in commands.iter() {
            if self
                .remaining
                .is_some_and(|remaining| remaining.commands == 0)
            {
                cut = true;
                break;
            }
            self.record_command(capture, buffer, recording, command, visited, passes, family)?;
            if let Some(remaining) = self.remaining.as_mut()
                && remaining.commands > 0
            {
                remaining.commands -= 1;
            }
        }
        if cut
            || self
                .remaining
                .is_some_and(|remaining| remaining.commands == 0)
        {
            self.close_passes(capture, &buffer, passes);
        }
        visited.remove(&recording);
        Ok(())
    }

    fn close_passes(
        &mut self,
        capture: &Capture,
        buffer: &vk::CommandBuffer,
        passes: &mut Vec<PassState>,
    ) {
        while let Some(state) = passes.pop() {
            match state {
                PassState::RenderPass {
                    render_pass_id,
                    views,
                    ..
                } => {
                    unsafe { self.context.device.cmd_end_render_pass(*buffer) };
                    self.finish_render_pass_layouts(capture, render_pass_id, &views);
                }
                PassState::DynamicRendering { .. } => unsafe {
                    self.context.device.cmd_end_rendering(*buffer)
                },
            }
        }
    }

    fn record_secondary(
        &mut self,
        capture: &Capture,
        recording: u32,
        visited: &mut BTreeSet<u32>,
        passes: &[PassState],
        family: u32,
    ) -> Result<vk::CommandBuffer, Error> {
        let pool = self.context.pool(family)?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::SECONDARY)
            .command_buffer_count(1);
        let buffers = check("vkAllocateCommandBuffers", unsafe {
            self.context.device.allocate_command_buffers(&allocate)
        })?;
        let buffer = buffers[0];
        self.secondaries.push((family, buffer));
        self.command_buffer_count += 1;
        let mut colors = Vec::new();
        let mut rendering = vk::CommandBufferInheritanceRenderingInfo::default();
        let mut inheritance = vk::CommandBufferInheritanceInfo::default();
        let mut flags = vk::CommandBufferUsageFlags::empty();
        match passes.last().cloned() {
            Some(PassState::RenderPass {
                render_pass,
                framebuffer,
                subpass,
                ..
            }) => {
                inheritance = inheritance
                    .render_pass(render_pass)
                    .subpass(subpass)
                    .framebuffer(framebuffer);
                flags |= vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
            }
            Some(PassState::DynamicRendering {
                flags: rendering_flags,
                view_mask,
                colors: formats,
                depth,
                stencil,
                samples,
            }) => {
                colors.extend(formats);
                rendering = rendering
                    .flags(
                        rendering_flags
                            & !(vk::RenderingFlags::SUSPENDING
                                | vk::RenderingFlags::RESUMING
                                | vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS),
                    )
                    .view_mask(view_mask)
                    .color_attachment_formats(&colors)
                    .depth_attachment_format(depth)
                    .stencil_attachment_format(stencil)
                    .rasterization_samples(samples);
                inheritance = inheritance.push_next(&mut rendering);
                flags |= vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
            }
            None => {}
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(flags)
            .inheritance_info(&inheritance);
        check("vkBeginCommandBuffer", unsafe {
            self.context.device.begin_command_buffer(buffer, &begin)
        })?;
        let mut child_passes = passes.to_vec();
        self.record_recording(
            capture,
            buffer,
            recording,
            visited,
            &mut child_passes,
            family,
        )?;
        check("vkEndCommandBuffer", unsafe {
            self.context.device.end_command_buffer(buffer)
        })?;
        Ok(buffer)
    }

    fn record_command(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        recording: u32,
        command: &Command,
        visited: &mut BTreeSet<u32>,
        passes: &mut Vec<PassState>,
        family: u32,
    ) -> Result<(), Error> {
        match command {
            Command::BeginRenderPass {
                framebuffer,
                render_pass,
                render_area,
                subpass_contents,
                clear_values,
                attachments,
            } => {
                if !passes.is_empty() {
                    return Err(Error::UnsupportedCommand("nested render pass"));
                }
                let framebuffer_handle = *self
                    .scene
                    .framebuffers
                    .get(framebuffer)
                    .ok_or(Error::MissingObject(framebuffer.raw()))?;
                let render_pass_object = capture
                    .render_pass(*render_pass)
                    .ok_or(Error::MissingObject(render_pass.raw()))?;
                let framebuffer_object = capture.framebuffer(*framebuffer);
                let views: Vec<ObjectId> = match framebuffer_object {
                    Some(_) if !attachments.is_empty() => attachments.clone(),
                    Some(framebuffer) => framebuffer.attachments.clone(),
                    None => attachments.clone(),
                };
                for (index, view) in views.iter().enumerate() {
                    if let Some(attachment) = render_pass_object.attachments.get(index)
                        && let Some((image, range)) = self.view_layout(*view)
                    {
                        self.ensure_image_layout(
                            buffer,
                            image,
                            &range,
                            image_layout(attachment.initial_layout),
                        )?;
                    }
                }
                let area = rect(render_area);
                let clears: Vec<vk::ClearValue> =
                    clear_values.iter().copied().map(raw_clear).collect();
                let render_pass_handle = *self
                    .scene
                    .render_passes
                    .get(render_pass)
                    .ok_or(Error::MissingObject(render_pass.raw()))?;
                let mut info = vk::RenderPassBeginInfo::default()
                    .render_pass(render_pass_handle)
                    .framebuffer(framebuffer_handle)
                    .render_area(area)
                    .clear_values(&clears);
                let attachment_handles: Vec<vk::ImageView> = attachments
                    .iter()
                    .map(|view| {
                        self.scene
                            .views
                            .get(view)
                            .copied()
                            .ok_or(Error::MissingObject(view.raw()))
                    })
                    .collect::<Result<_, _>>()?;
                let imageless = framebuffer_object.is_some_and(|framebuffer| {
                    framebuffer.flags & vk::FramebufferCreateFlags::IMAGELESS.as_raw() != 0
                });
                let mut begin_attachments =
                    vk::RenderPassAttachmentBeginInfo::default().attachments(&attachment_handles);
                if imageless && !attachment_handles.is_empty() {
                    info = info.push_next(&mut begin_attachments);
                }
                unsafe {
                    self.context.device.cmd_begin_render_pass(
                        buffer,
                        &info,
                        vk::SubpassContents::from_raw(*subpass_contents as i32),
                    )
                };
                passes.push(PassState::RenderPass {
                    render_pass: render_pass_handle,
                    framebuffer: framebuffer_handle,
                    subpass: 0,
                    render_pass_id: *render_pass,
                    views,
                });
            }
            Command::NextSubpass { subpass_contents } => {
                unsafe {
                    self.context.device.cmd_next_subpass(
                        buffer,
                        vk::SubpassContents::from_raw(*subpass_contents as i32),
                    )
                };
                if let Some(PassState::RenderPass { subpass, .. }) = passes.last_mut() {
                    *subpass = subpass.saturating_add(1);
                }
            }
            Command::EndRenderPass => {
                unsafe { self.context.device.cmd_end_render_pass(buffer) };
                if let Some(PassState::RenderPass {
                    render_pass_id,
                    views,
                    ..
                }) = passes.pop()
                {
                    self.finish_render_pass_layouts(capture, render_pass_id, &views);
                }
            }
            Command::BeginRendering {
                flags,
                layer_count,
                area,
                view_mask,
                colors,
                depth,
                stencil,
            } => {
                for attachment in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
                    self.ensure_rendering_attachment(buffer, attachment)?;
                }
                let colors: Vec<vk::RenderingAttachmentInfo> = colors
                    .iter()
                    .map(|attachment| self.rendering_attachment(attachment))
                    .collect::<Result<_, _>>()?;
                let depth = depth
                    .as_ref()
                    .map(|attachment| self.rendering_attachment(attachment))
                    .transpose()?;
                let stencil = stencil
                    .as_ref()
                    .map(|attachment| self.rendering_attachment(attachment))
                    .transpose()?;
                let mut info = vk::RenderingInfo::default()
                    .flags(vk::RenderingFlags::from_raw(*flags))
                    .render_area(rect(area))
                    .layer_count(*layer_count)
                    .view_mask(*view_mask)
                    .color_attachments(&colors);
                if let Some(depth) = depth.as_ref() {
                    info = info.depth_attachment(depth);
                }
                if let Some(stencil) = stencil.as_ref() {
                    info = info.stencil_attachment(stencil);
                }
                unsafe { self.context.device.cmd_begin_rendering(buffer, &info) };
                passes.push(self.dynamic_pass_state(*flags, *view_mask, command));
            }
            Command::EndRendering => {
                unsafe { self.context.device.cmd_end_rendering(buffer) };
                if let Some(PassState::DynamicRendering { .. }) = passes.pop() {}
            }
            Command::BindPipeline {
                bind_point,
                pipeline,
            } => {
                let handle = if *bind_point == vk::PipelineBindPoint::GRAPHICS.as_raw() as u32 {
                    *self
                        .scene
                        .graphics_pipelines
                        .get(pipeline)
                        .ok_or(Error::MissingObject(pipeline.raw()))?
                } else if *bind_point == vk::PipelineBindPoint::COMPUTE.as_raw() as u32 {
                    *self
                        .scene
                        .compute_pipelines
                        .get(pipeline)
                        .ok_or(Error::MissingObject(pipeline.raw()))?
                } else {
                    return Err(Error::UnsupportedCommand("pipeline bind point"));
                };
                let layout = self.pipeline_layout_of(capture, *pipeline)?;
                self.bound_layouts.insert(buffer, layout);
                self.bound_pipelines.insert(buffer, *pipeline);
                self.bind_points
                    .insert(buffer, vk::PipelineBindPoint::from_raw(*bind_point as i32));
                unsafe {
                    self.context.device.cmd_bind_pipeline(
                        buffer,
                        vk::PipelineBindPoint::from_raw(*bind_point as i32),
                        handle,
                    )
                };
            }
            Command::BindDescriptorSets {
                bind_point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            } => {
                let layout = *self
                    .scene
                    .pipeline_layouts
                    .get(layout)
                    .ok_or(Error::MissingObject(layout.raw()))?;
                let handles: Vec<vk::DescriptorSet> = sets
                    .iter()
                    .map(|set| self.scene.descriptor_set(*set, self.descriptor_sequence))
                    .collect::<Result<_, _>>()?;
                self.ensure_descriptor_layouts(capture, buffer, sets)?;
                unsafe {
                    self.context.device.cmd_bind_descriptor_sets(
                        buffer,
                        vk::PipelineBindPoint::from_raw(*bind_point as i32),
                        layout,
                        *first_set,
                        &handles,
                        dynamic_offsets,
                    )
                };
            }
            Command::PushDescriptorSet {
                bind_point,
                layout,
                set,
                bindings,
            } => {
                self.ensure_binding_layouts(buffer, bindings)?;
                let point = vk::PipelineBindPoint::from_raw(*bind_point as i32);
                crate::descriptor::push_descriptors(
                    &self.scene,
                    &self.context,
                    capture,
                    buffer,
                    point,
                    *layout,
                    *set,
                    bindings,
                )?;
            }
            Command::BindVertexBuffer {
                binding,
                buffer: vertex,
                offset,
                size,
                stride,
            } => {
                let handle = self.scene.buffer(*vertex)?;
                let sizes = size.map(|value| [value]);
                let strides = stride.map(|value| [value]);
                let size_slice = sizes.as_ref().map(|values| values.as_slice());
                let stride_slice = strides.as_ref().map(|values| values.as_slice());
                unsafe {
                    self.context.device.cmd_bind_vertex_buffers2(
                        buffer,
                        *binding,
                        &[handle],
                        &[*offset],
                        size_slice,
                        stride_slice,
                    )
                };
            }
            Command::BindIndexBuffer {
                buffer: index,
                offset,
                index_type,
                size,
            } => {
                let handle = self.scene.buffer(*index)?;
                match (size, self.context.optional.bind_index_buffer2) {
                    (Some(size), Some(bind)) => unsafe {
                        bind(
                            buffer,
                            handle,
                            *offset,
                            *size,
                            vk::IndexType::from_raw(*index_type as i32),
                        )
                    },
                    _ => unsafe {
                        self.context.device.cmd_bind_index_buffer(
                            buffer,
                            handle,
                            *offset,
                            vk::IndexType::from_raw(*index_type as i32),
                        )
                    },
                };
            }
            Command::PushConstants {
                layout,
                stages,
                offset,
                data,
            } => {
                let Some(handle) = self.scene.pipeline_layouts.get(layout).copied() else {
                    return Err(Error::MissingObject(layout.raw()));
                };
                unsafe {
                    self.context.device.cmd_push_constants(
                        buffer,
                        handle,
                        vk::ShaderStageFlags::from_raw(*stages),
                        *offset,
                        data,
                    )
                };
            }
            Command::SetViewport { first, viewports } => {
                let values: Vec<vk::Viewport> = viewports.iter().map(viewport).collect();
                let counted = self.dynamic_enabled(
                    capture,
                    buffer,
                    vk::DynamicState::VIEWPORT_WITH_COUNT,
                    vk::DynamicState::VIEWPORT_WITH_COUNT_EXT,
                );
                match (counted, self.context.optional.set_viewport_with_count) {
                    (true, Some(set)) => unsafe {
                        set(buffer, values.len() as u32, values.as_ptr())
                    },
                    _ => unsafe {
                        self.context
                            .device
                            .cmd_set_viewport(buffer, *first, &values)
                    },
                };
            }
            Command::SetScissor { first, scissors } => {
                let values: Vec<vk::Rect2D> = scissors.iter().map(scissor).collect();
                let counted = self.dynamic_enabled(
                    capture,
                    buffer,
                    vk::DynamicState::SCISSOR_WITH_COUNT,
                    vk::DynamicState::SCISSOR_WITH_COUNT_EXT,
                );
                match (counted, self.context.optional.set_scissor_with_count) {
                    (true, Some(set)) => unsafe {
                        set(buffer, values.len() as u32, values.as_ptr())
                    },
                    _ => unsafe { self.context.device.cmd_set_scissor(buffer, *first, &values) },
                };
            }
            Command::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => unsafe {
                self.context.device.cmd_draw(
                    buffer,
                    *vertex_count,
                    *instance_count,
                    *first_vertex,
                    *first_instance,
                )
            },
            Command::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => unsafe {
                self.context.device.cmd_draw_indexed(
                    buffer,
                    *index_count,
                    *instance_count,
                    *first_index,
                    *vertex_offset,
                    *first_instance,
                )
            },
            Command::DrawIndirect {
                buffer: args,
                offset,
                draw_count,
                stride,
                indexed,
            } => {
                let handle = self.scene.buffer(*args)?;
                if *indexed {
                    unsafe {
                        self.context.device.cmd_draw_indexed_indirect(
                            buffer,
                            handle,
                            *offset,
                            *draw_count,
                            *stride,
                        )
                    };
                } else {
                    unsafe {
                        self.context.device.cmd_draw_indirect(
                            buffer,
                            handle,
                            *offset,
                            *draw_count,
                            *stride,
                        )
                    };
                }
            }
            Command::DrawIndirectCount {
                buffer: args,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                indexed,
            } => {
                let args = self.scene.buffer(*args)?;
                let count = self.scene.buffer(*count_buffer)?;
                if *indexed {
                    unsafe {
                        self.context.device.cmd_draw_indexed_indirect_count(
                            buffer,
                            args,
                            *offset,
                            count,
                            *count_offset,
                            *max_draw_count,
                            *stride,
                        )
                    };
                } else {
                    unsafe {
                        self.context.device.cmd_draw_indirect_count(
                            buffer,
                            args,
                            *offset,
                            count,
                            *count_offset,
                            *max_draw_count,
                            *stride,
                        )
                    };
                }
            }
            Command::Dispatch { x, y, z } => unsafe {
                self.context.device.cmd_dispatch(buffer, *x, *y, *z)
            },
            Command::DispatchIndirect {
                buffer: args,
                offset,
            } => {
                let handle = self.scene.buffer(*args)?;
                unsafe {
                    self.context
                        .device
                        .cmd_dispatch_indirect(buffer, handle, *offset)
                };
            }
            Command::CopyBuffer {
                source,
                destination,
                regions,
            } => {
                let source = self.scene.buffer(*source)?;
                let destination = self.scene.buffer(*destination)?;
                let regions: Vec<vk::BufferCopy> = regions
                    .iter()
                    .map(|region| {
                        vk::BufferCopy::default()
                            .src_offset(region.source_offset)
                            .dst_offset(region.destination_offset)
                            .size(region.size)
                    })
                    .collect();
                unsafe {
                    self.context
                        .device
                        .cmd_copy_buffer(buffer, source, destination, &regions)
                };
            }
            Command::CopyBufferImage {
                buffer: source,
                image,
                layout,
                to_image,
                regions,
            } => {
                let source = self.scene.buffer(*source)?;
                let image_id = *image;
                let image = self.scene.image(image_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        image_id,
                        &Self::subresource_layout_range(&region.image_subresource),
                        image_layout(*layout),
                    )?;
                }
                let regions: Vec<vk::BufferImageCopy> =
                    regions.iter().map(buffer_image_copy).collect();
                if *to_image {
                    unsafe {
                        self.context.device.cmd_copy_buffer_to_image(
                            buffer,
                            source,
                            image,
                            image_layout(*layout),
                            &regions,
                        )
                    };
                } else {
                    unsafe {
                        self.context.device.cmd_copy_image_to_buffer(
                            buffer,
                            image,
                            image_layout(*layout),
                            source,
                            &regions,
                        )
                    };
                }
            }
            Command::CopyImage {
                source,
                destination,
                source_layout,
                destination_layout,
                regions,
            } => {
                let source_id = *source;
                let destination_id = *destination;
                let source = self.scene.image(source_id)?;
                let destination = self.scene.image(destination_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        source_id,
                        &Self::subresource_layout_range(&region.source_subresource),
                        image_layout(*source_layout),
                    )?;
                    self.ensure_image_layout(
                        buffer,
                        destination_id,
                        &Self::subresource_layout_range(&region.destination_subresource),
                        image_layout(*destination_layout),
                    )?;
                }
                let regions: Vec<vk::ImageCopy> = regions.iter().map(image_copy).collect();
                unsafe {
                    self.context.device.cmd_copy_image(
                        buffer,
                        source,
                        image_layout(*source_layout),
                        destination,
                        image_layout(*destination_layout),
                        &regions,
                    )
                };
            }
            Command::BlitImage {
                source,
                destination,
                source_layout,
                destination_layout,
                filter,
                regions,
            } => {
                let source_id = *source;
                let destination_id = *destination;
                let source = self.scene.image(source_id)?;
                let destination = self.scene.image(destination_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        source_id,
                        &Self::subresource_layout_range(&region.source_subresource),
                        image_layout(*source_layout),
                    )?;
                    self.ensure_image_layout(
                        buffer,
                        destination_id,
                        &Self::subresource_layout_range(&region.destination_subresource),
                        image_layout(*destination_layout),
                    )?;
                }
                let regions: Vec<vk::ImageBlit> = regions.iter().map(image_blit).collect();
                unsafe {
                    self.context.device.cmd_blit_image(
                        buffer,
                        source,
                        image_layout(*source_layout),
                        destination,
                        image_layout(*destination_layout),
                        &regions,
                        vk::Filter::from_raw(*filter as i32),
                    )
                };
            }
            Command::ResolveImage {
                source,
                destination,
                source_layout,
                destination_layout,
                regions,
            } => {
                let source_id = *source;
                let destination_id = *destination;
                let source = self.scene.image(source_id)?;
                let destination = self.scene.image(destination_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        source_id,
                        &Self::subresource_layout_range(&region.source_subresource),
                        image_layout(*source_layout),
                    )?;
                    self.ensure_image_layout(
                        buffer,
                        destination_id,
                        &Self::subresource_layout_range(&region.destination_subresource),
                        image_layout(*destination_layout),
                    )?;
                }
                let regions: Vec<vk::ImageResolve> = regions.iter().map(image_resolve).collect();
                unsafe {
                    self.context.device.cmd_resolve_image(
                        buffer,
                        source,
                        image_layout(*source_layout),
                        destination,
                        image_layout(*destination_layout),
                        &regions,
                    )
                };
            }
            Command::ClearColorImage {
                image,
                layout,
                value,
                ranges,
            } => {
                let handle = self.scene.image(*image)?;
                for range in ranges {
                    self.ensure_image_layout(buffer, *image, range, image_layout(*layout))?;
                }
                let ranges: Vec<vk::ImageSubresourceRange> =
                    ranges.iter().map(subresource_range).collect();
                let clear = raw_clear(*value);
                unsafe {
                    self.context.device.cmd_clear_color_image(
                        buffer,
                        handle,
                        image_layout(*layout),
                        &clear.color,
                        &ranges,
                    )
                };
            }
            Command::ClearDepthStencilImage {
                image,
                layout,
                depth,
                stencil,
                ranges,
            } => {
                let handle = self.scene.image(*image)?;
                for range in ranges {
                    self.ensure_image_layout(buffer, *image, range, image_layout(*layout))?;
                }
                let ranges: Vec<vk::ImageSubresourceRange> =
                    ranges.iter().map(subresource_range).collect();
                let value = vk::ClearDepthStencilValue {
                    depth: *depth,
                    stencil: *stencil,
                };
                unsafe {
                    self.context.device.cmd_clear_depth_stencil_image(
                        buffer,
                        handle,
                        image_layout(*layout),
                        &value,
                        &ranges,
                    )
                };
            }
            Command::FillBuffer {
                buffer: target,
                offset,
                size,
                data,
            } => {
                let handle = self.scene.buffer(*target)?;
                unsafe {
                    self.context
                        .device
                        .cmd_fill_buffer(buffer, handle, *offset, *size, *data)
                };
            }
            Command::UpdateBuffer {
                buffer: target,
                offset,
                data,
            } => {
                let handle = self.scene.buffer(*target)?;
                unsafe {
                    self.context
                        .device
                        .cmd_update_buffer(buffer, handle, *offset, data)
                };
            }
            Command::Barrier {
                dependency_flags,
                memory_barriers,
                buffer_barriers,
                image_barriers,
            } => {
                self.record_barrier(
                    buffer,
                    *dependency_flags,
                    memory_barriers,
                    buffer_barriers,
                    image_barriers,
                )?;
            }
            Command::MarkerBegin { .. } | Command::MarkerEnd | Command::InsertLabel { .. } => {}
            Command::ExecuteCommands { command_buffers } => {
                let mut children = Vec::with_capacity(command_buffers.len());
                for child in command_buffers {
                    if !capture.recordings.contains_key(&child.recording) {
                        self.warnings.push(format!(
                            "recording {} executes sub-recording {} which the capture does not contain",
                            recording, child.recording
                        ));
                        continue;
                    }
                    children.push(self.record_secondary(
                        capture,
                        child.recording,
                        visited,
                        passes,
                        family,
                    )?);
                }
                if !children.is_empty() {
                    unsafe {
                        self.context.device.cmd_execute_commands(buffer, &children);
                    }
                }
            }
            Command::SetDynamic(state) => {
                self.record_dynamic(buffer, state.clone())?;
            }
            Command::ClearAttachments { attachments, rects } => {
                let attachments: Vec<vk::ClearAttachment> = attachments
                    .iter()
                    .map(|attachment| {
                        vk::ClearAttachment::default()
                            .aspect_mask(vk::ImageAspectFlags::from_raw(attachment.aspect))
                            .color_attachment(attachment.color_attachment)
                            .clear_value(raw_clear(attachment.value))
                    })
                    .collect();
                let rects: Vec<vk::ClearRect> = rects
                    .iter()
                    .map(|rect| vk::ClearRect {
                        rect: self::rect(&rect.rect),
                        base_array_layer: rect.base_array_layer,
                        layer_count: rect.layer_count,
                    })
                    .collect();
                unsafe {
                    self.context
                        .device
                        .cmd_clear_attachments(buffer, &attachments, &rects)
                };
            }
            Command::DrawMeshTasks { .. }
            | Command::DrawMeshTasksNv { .. }
            | Command::DrawMeshTasksIndirect { .. }
            | Command::DrawMeshTasksIndirectCount { .. } => {
                return Err(Error::UnsupportedCommand("mesh shader draw"));
            }
            Command::DispatchBase {
                base_x,
                base_y,
                base_z,
                group_count_x,
                group_count_y,
                group_count_z,
            } => unsafe {
                self.context.device.cmd_dispatch_base(
                    buffer,
                    *base_x,
                    *base_y,
                    *base_z,
                    *group_count_x,
                    *group_count_y,
                    *group_count_z,
                )
            },
            Command::TraceRays { .. } => {
                return Err(Error::UnsupportedCommand("ray tracing dispatch"));
            }
            Command::ResetQueryPool { pool, first, count } => {
                let handle = self.scene.query_pool(*pool)?;
                unsafe {
                    self.context
                        .device
                        .cmd_reset_query_pool(buffer, handle, *first, *count)
                };
            }
            Command::BeginQuery {
                pool, query, flags, ..
            } => {
                let handle = self.scene.query_pool(*pool)?;
                unsafe {
                    self.context.device.cmd_begin_query(
                        buffer,
                        handle,
                        *query,
                        vk::QueryControlFlags::from_raw(*flags),
                    )
                };
            }
            Command::EndQuery { pool, query } => {
                let handle = self.scene.query_pool(*pool)?;
                unsafe { self.context.device.cmd_end_query(buffer, handle, *query) };
            }
            Command::WriteTimestamp { stage, pool, query } => {
                let handle = self.scene.query_pool(*pool)?;
                unsafe {
                    self.context.device.cmd_write_timestamp2(
                        buffer,
                        vk::PipelineStageFlags2::from_raw(*stage),
                        handle,
                        *query,
                    )
                };
            }
            Command::CopyQueryPoolResults {
                pool,
                first,
                count,
                destination,
                offset,
                stride,
                flags,
            } => {
                let handle = self.scene.query_pool(*pool)?;
                let target = *self
                    .scene
                    .buffers
                    .get(destination)
                    .ok_or(Error::MissingObject(destination.raw()))?;
                unsafe {
                    self.context.device.cmd_copy_query_pool_results(
                        buffer,
                        handle,
                        *first,
                        *count,
                        target,
                        *offset,
                        *stride,
                        vk::QueryResultFlags::from_raw(*flags),
                    )
                };
            }
            Command::SetEvent { event, stage } => {
                let handle = self.scene.event(*event)?;
                unsafe {
                    self.context.device.cmd_set_event(
                        buffer,
                        handle,
                        vk::PipelineStageFlags::from_raw(*stage as u32),
                    )
                };
            }
            Command::ResetEvent { event, stage } => {
                let handle = self.scene.event(*event)?;
                unsafe {
                    self.context.device.cmd_reset_event(
                        buffer,
                        handle,
                        vk::PipelineStageFlags::from_raw(*stage as u32),
                    )
                };
            }
            Command::WaitEvents {
                events,
                source_stage,
                destination_stage,
                memory_barriers,
                buffer_barriers,
                image_barriers,
            } => {
                let handles: Vec<vk::Event> = events
                    .iter()
                    .map(|event| self.scene.event(*event))
                    .collect::<Result<_, _>>()?;
                let memory: Vec<vk::MemoryBarrier> = memory_barriers
                    .iter()
                    .map(|barrier| {
                        vk::MemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::from_raw(
                                barrier.source_access as u32,
                            ))
                            .dst_access_mask(vk::AccessFlags::from_raw(
                                barrier.destination_access as u32,
                            ))
                    })
                    .collect();
                let mut buffers: Vec<vk::BufferMemoryBarrier> =
                    Vec::with_capacity(buffer_barriers.len());
                for barrier in buffer_barriers {
                    let handle = match barrier.buffer {
                        Some(id) => self.scene.buffer(id)?,
                        None => {
                            return Err(Error::UnsupportedCommand(
                                "wait events barrier without an object",
                            ));
                        }
                    };
                    buffers.push(
                        vk::BufferMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::from_raw(
                                barrier.source_access as u32,
                            ))
                            .dst_access_mask(vk::AccessFlags::from_raw(
                                barrier.destination_access as u32,
                            ))
                            .buffer(handle)
                            .offset(barrier.offset)
                            .size(barrier.size),
                    );
                }
                let mut images: Vec<vk::ImageMemoryBarrier> =
                    Vec::with_capacity(image_barriers.len());
                for barrier in image_barriers {
                    let handle = match barrier.image {
                        Some(id) => self.scene.image(id)?,
                        None => {
                            return Err(Error::UnsupportedCommand(
                                "wait events barrier without an object",
                            ));
                        }
                    };
                    images.push(
                        vk::ImageMemoryBarrier::default()
                            .src_access_mask(vk::AccessFlags::from_raw(
                                barrier.source_access as u32,
                            ))
                            .dst_access_mask(vk::AccessFlags::from_raw(
                                barrier.destination_access as u32,
                            ))
                            .old_layout(image_layout(barrier.old_layout))
                            .new_layout(image_layout(barrier.new_layout))
                            .image(handle)
                            .subresource_range(subresource_range(&barrier.range)),
                    );
                }
                unsafe {
                    self.context.device.cmd_wait_events(
                        buffer,
                        &handles,
                        vk::PipelineStageFlags::from_raw(*source_stage as u32),
                        vk::PipelineStageFlags::from_raw(*destination_stage as u32),
                        &memory,
                        &buffers,
                        &images,
                    )
                };
                for barrier in image_barriers {
                    if let Some(image) = barrier.image {
                        self.scene
                            .layouts
                            .entry(image)
                            .and_modify(|layouts| layouts.set(&barrier.range, barrier.new_layout));
                    }
                }
            }
            Command::ConditionalRenderingBegin {
                buffer: condition,
                offset,
                flags,
            } => {
                let Some(begin) = self.context.optional.begin_conditional_rendering else {
                    return Err(Error::UnsupportedCommand("conditional rendering"));
                };
                let handle = self.scene.buffer(*condition)?;
                let info = vk::ConditionalRenderingBeginInfoEXT::default()
                    .buffer(handle)
                    .offset(*offset)
                    .flags(vk::ConditionalRenderingFlagsEXT::from_raw(*flags));
                unsafe { begin(buffer, &info) };
            }
            Command::ConditionalRenderingEnd => {
                let Some(end) = self.context.optional.end_conditional_rendering else {
                    return Err(Error::UnsupportedCommand("conditional rendering"));
                };
                unsafe { end(buffer) };
            }
        }
        Ok(())
    }

    fn dynamic_pass_state(&self, flags: u32, view_mask: u32, command: &Command) -> PassState {
        let Command::BeginRendering {
            colors,
            depth,
            stencil,
            ..
        } = command
        else {
            unreachable!("dynamic pass state requires a begin rendering command");
        };
        let mut formats = Vec::with_capacity(colors.len());
        let mut samples = vk::SampleCountFlags::TYPE_1;
        for attachment in colors {
            formats.push(
                self.scene
                    .view_formats
                    .get(&attachment.view)
                    .copied()
                    .unwrap_or(vk::Format::UNDEFINED),
            );
            samples = samples.max(self.attachment_samples(attachment));
        }
        let depth_format = depth
            .as_ref()
            .and_then(|attachment| self.scene.view_formats.get(&attachment.view).copied())
            .unwrap_or(vk::Format::UNDEFINED);
        let stencil_format = stencil
            .as_ref()
            .and_then(|attachment| self.scene.view_formats.get(&attachment.view).copied())
            .unwrap_or(vk::Format::UNDEFINED);
        PassState::DynamicRendering {
            flags: vk::RenderingFlags::from_raw(flags),
            view_mask,
            colors: formats,
            depth: depth_format,
            stencil: stencil_format,
            samples,
        }
    }

    fn attachment_samples(&self, attachment: &Attachment) -> vk::SampleCountFlags {
        self.scene
            .view_images
            .get(&attachment.view)
            .and_then(|image| self.scene.image_samples.get(image))
            .copied()
            .unwrap_or(vk::SampleCountFlags::TYPE_1)
    }

    fn dynamic_enabled(
        &self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        state: vk::DynamicState,
        alias: vk::DynamicState,
    ) -> bool {
        let Some(pipeline) = self.bound_pipelines.get(&buffer) else {
            return false;
        };
        let Some(Object::GraphicsPipeline(pipeline)) =
            capture.objects.get(*pipeline).map(|entry| &entry.object)
        else {
            return false;
        };
        let wanted = [state.as_raw() as u32, alias.as_raw() as u32];
        pipeline
            .dynamic_states
            .iter()
            .any(|candidate| wanted.contains(candidate))
    }

    fn record_dynamic(&self, buffer: vk::CommandBuffer, state: DynamicState) -> Result<(), Error> {
        let device = &self.context.device;
        unsafe {
            match state {
                DynamicState::CullMode(value) => {
                    device.cmd_set_cull_mode(buffer, vk::CullModeFlags::from_raw(value))
                }
                DynamicState::FrontFace(value) => {
                    device.cmd_set_front_face(buffer, vk::FrontFace::from_raw(value as i32))
                }
                DynamicState::PrimitiveTopology(value) => device.cmd_set_primitive_topology(
                    buffer,
                    vk::PrimitiveTopology::from_raw(value as i32),
                ),
                DynamicState::PrimitiveRestartEnable(value) => {
                    device.cmd_set_primitive_restart_enable(buffer, value)
                }
                DynamicState::DepthTestEnable(value) => {
                    device.cmd_set_depth_test_enable(buffer, value)
                }
                DynamicState::DepthWriteEnable(value) => {
                    device.cmd_set_depth_write_enable(buffer, value)
                }
                DynamicState::DepthCompareOp(value) => {
                    device.cmd_set_depth_compare_op(buffer, vk::CompareOp::from_raw(value as i32))
                }
                DynamicState::DepthBoundsTestEnable(value) => {
                    device.cmd_set_depth_bounds_test_enable(buffer, value)
                }
                DynamicState::DepthBias {
                    constant,
                    clamp,
                    slope,
                } => device.cmd_set_depth_bias(buffer, constant, clamp, slope),
                DynamicState::DepthBiasEnable(value) => {
                    device.cmd_set_depth_bias_enable(buffer, value)
                }
                DynamicState::StencilTestEnable(value) => {
                    device.cmd_set_stencil_test_enable(buffer, value)
                }
                DynamicState::StencilOp {
                    faces,
                    fail_op,
                    pass_op,
                    depth_fail_op,
                    compare_op,
                } => device.cmd_set_stencil_op(
                    buffer,
                    vk::StencilFaceFlags::from_raw(faces),
                    vk::StencilOp::from_raw(fail_op as i32),
                    vk::StencilOp::from_raw(pass_op as i32),
                    vk::StencilOp::from_raw(depth_fail_op as i32),
                    vk::CompareOp::from_raw(compare_op as i32),
                ),
                DynamicState::StencilCompareMask { faces, mask } => device
                    .cmd_set_stencil_compare_mask(
                        buffer,
                        vk::StencilFaceFlags::from_raw(faces),
                        mask,
                    ),
                DynamicState::StencilWriteMask { faces, mask } => device
                    .cmd_set_stencil_write_mask(
                        buffer,
                        vk::StencilFaceFlags::from_raw(faces),
                        mask,
                    ),
                DynamicState::StencilReference { faces, reference } => device
                    .cmd_set_stencil_reference(
                        buffer,
                        vk::StencilFaceFlags::from_raw(faces),
                        reference,
                    ),
                DynamicState::RasterizerDiscardEnable(value) => {
                    device.cmd_set_rasterizer_discard_enable(buffer, value)
                }
                DynamicState::BlendConstants(values) => {
                    device.cmd_set_blend_constants(buffer, &values)
                }
                DynamicState::LogicOp(value) => {
                    let Some(set) = self.context.optional.set_logic_op else {
                        return Err(Error::UnsupportedCommand("dynamic logic op"));
                    };
                    set(buffer, vk::LogicOp::from_raw(value as i32))
                }
                DynamicState::LineWidth(value) => device.cmd_set_line_width(buffer, value),
                DynamicState::ColorWriteEnable {
                    attachment_count,
                    mask,
                } => {
                    let Some(set) = self.context.optional.set_color_write_enable else {
                        return Err(Error::UnsupportedCommand("dynamic color write enable"));
                    };
                    let enables: Vec<vk::Bool32> = (0..attachment_count)
                        .map(|index| vk::Bool32::from(mask & (1 << index) != 0))
                        .collect();
                    set(buffer, attachment_count, enables.as_ptr())
                }
                DynamicState::DepthBounds { min, max } => {
                    device.cmd_set_depth_bounds(buffer, min, max)
                }
                DynamicState::DepthBias2 {
                    constant,
                    clamp,
                    slope,
                    representation,
                    exact,
                } => {
                    let Some(set) = self.context.optional.set_depth_bias2 else {
                        return Err(Error::UnsupportedCommand("dynamic depth bias 2"));
                    };
                    let mut representation_info = vk::DepthBiasRepresentationInfoEXT::default()
                        .depth_bias_representation(vk::DepthBiasRepresentationEXT::from_raw(
                            representation as i32,
                        ))
                        .depth_bias_exact(exact);
                    let info = vk::DepthBiasInfoEXT::default()
                        .depth_bias_constant_factor(constant)
                        .depth_bias_clamp(clamp)
                        .depth_bias_slope_factor(slope)
                        .push_next(&mut representation_info);
                    set(buffer, &info);
                }
                DynamicState::AlphaToCoverageEnable(value) => {
                    let Some(set) = self.context.optional.set_alpha_to_coverage_enable else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic alpha to coverage enable",
                        ));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::ColorBlendEnable { first, masks } => {
                    let Some(set) = self.context.optional.set_color_blend_enable else {
                        return Err(Error::UnsupportedCommand("dynamic color blend enable"));
                    };
                    let enables: Vec<vk::Bool32> = masks
                        .iter()
                        .map(|mask| vk::Bool32::from(*mask != 0))
                        .collect();
                    set(buffer, first, enables.len() as u32, enables.as_ptr());
                }
                DynamicState::ColorBlendEquation { first, equations } => {
                    let Some(set) = self.context.optional.set_color_blend_equation else {
                        return Err(Error::UnsupportedCommand("dynamic color blend equation"));
                    };
                    let values: Vec<vk::ColorBlendEquationEXT> = equations
                        .iter()
                        .map(|equation| {
                            vk::ColorBlendEquationEXT::default()
                                .src_color_blend_factor(vk::BlendFactor::from_raw(
                                    equation.source_color as i32,
                                ))
                                .dst_color_blend_factor(vk::BlendFactor::from_raw(
                                    equation.destination_color as i32,
                                ))
                                .color_blend_op(vk::BlendOp::from_raw(equation.color_op as i32))
                                .src_alpha_blend_factor(vk::BlendFactor::from_raw(
                                    equation.source_alpha as i32,
                                ))
                                .dst_alpha_blend_factor(vk::BlendFactor::from_raw(
                                    equation.destination_alpha as i32,
                                ))
                                .alpha_blend_op(vk::BlendOp::from_raw(equation.alpha_op as i32))
                        })
                        .collect();
                    set(buffer, first, values.len() as u32, values.as_ptr());
                }
                DynamicState::LogicOpEnable(value) => {
                    let Some(set) = self.context.optional.set_logic_op_enable else {
                        return Err(Error::UnsupportedCommand("dynamic logic op enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::PatchControlPoints(value) => {
                    let Some(set) = self.context.optional.set_patch_control_points else {
                        return Err(Error::UnsupportedCommand("dynamic patch control points"));
                    };
                    set(buffer, value);
                }
                DynamicState::TessellationDomainOrigin(value) => {
                    let Some(set) = self.context.optional.set_tessellation_domain_origin else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic tessellation domain origin",
                        ));
                    };
                    set(buffer, vk::TessellationDomainOrigin::from_raw(value as i32));
                }
                DynamicState::DepthClipEnable(value) => {
                    let Some(set) = self.context.optional.set_depth_clip_enable else {
                        return Err(Error::UnsupportedCommand("dynamic depth clip enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::DepthClipNegativeOneToOne(value) => {
                    let Some(set) = self.context.optional.set_depth_clip_negative_one_to_one else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic depth clip negative one to one",
                        ));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::LineStipple { factor, pattern } => {
                    let Some(set) = self.context.optional.set_line_stipple else {
                        return Err(Error::UnsupportedCommand("dynamic line stipple"));
                    };
                    set(buffer, factor, pattern);
                }
                DynamicState::SampleLocations { .. } => {
                    return Err(Error::UnsupportedCommand("dynamic sample locations"));
                }
                DynamicState::RenderingAttachmentLocations(_) => {
                    return Err(Error::UnsupportedCommand(
                        "dynamic rendering attachment locations",
                    ));
                }
            }
        }
        Ok(())
    }

    fn ensure_descriptor_layouts(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        sets: &[ObjectId],
    ) -> Result<(), Error> {
        let mut layouts = Vec::new();
        for set in sets {
            let Some(bindings) = capture.descriptor_bindings(*set, self.descriptor_sequence) else {
                continue;
            };
            for binding in bindings {
                if let lampas_model::vulkan::DescriptorContent::Image { view, layout, .. } =
                    &binding.content
                    && let Some((image, range)) = self.view_layout(*view)
                {
                    layouts.push((image, range, *layout));
                }
            }
        }
        for (image, range, layout) in layouts {
            self.ensure_image_layout(buffer, image, &range, image_layout(layout))?;
        }
        Ok(())
    }

    fn ensure_binding_layouts(
        &mut self,
        buffer: vk::CommandBuffer,
        bindings: &[DescriptorBindingContent],
    ) -> Result<(), Error> {
        let mut layouts = Vec::new();
        for binding in bindings {
            if let lampas_model::vulkan::DescriptorContent::Image { view, layout, .. } =
                &binding.content
                && let Some((image, range)) = self.view_layout(*view)
            {
                layouts.push((image, range, *layout));
            }
        }
        for (image, range, layout) in layouts {
            self.ensure_image_layout(buffer, image, &range, image_layout(layout))?;
        }
        Ok(())
    }

    fn ensure_rendering_attachment(
        &mut self,
        buffer: vk::CommandBuffer,
        attachment: &Attachment,
    ) -> Result<(), Error> {
        if let Some((image, range)) = self.view_layout(attachment.view) {
            self.ensure_image_layout(buffer, image, &range, image_layout(attachment.layout))?;
        }
        if let Some(resolve) = attachment.resolve_view
            && let Some((image, range)) = self.view_layout(resolve)
        {
            self.ensure_image_layout(
                buffer,
                image,
                &range,
                if attachment.resolve_layout == 0 {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    image_layout(attachment.resolve_layout)
                },
            )?;
        }
        Ok(())
    }

    fn rendering_attachment(
        &self,
        attachment: &Attachment,
    ) -> Result<vk::RenderingAttachmentInfo<'_>, Error> {
        let view = *self
            .scene
            .views
            .get(&attachment.view)
            .ok_or(Error::MissingObject(attachment.view.raw()))?;
        let resolve = match attachment.resolve_view {
            Some(view) => *self
                .scene
                .views
                .get(&view)
                .ok_or(Error::MissingObject(view.raw()))?,
            None => vk::ImageView::null(),
        };
        Ok(vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(image_layout(attachment.layout))
            .resolve_image_view(resolve)
            .resolve_image_layout(if attachment.resolve_layout == 0 {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                image_layout(attachment.resolve_layout)
            })
            .resolve_mode(vk::ResolveModeFlags::from_raw(attachment.resolve_mode))
            .load_op(vk::AttachmentLoadOp::from_raw(attachment.load_op as i32))
            .store_op(vk::AttachmentStoreOp::from_raw(attachment.store_op as i32))
            .clear_value(raw_clear(attachment.clear)))
    }

    fn view_layout(&self, view: ObjectId) -> Option<(ObjectId, SubresourceRange)> {
        self.scene.view_range(view)
    }

    fn subresource_layout_range(
        layers: &lampas_model::vulkan::SubresourceLayers,
    ) -> SubresourceRange {
        SubresourceRange {
            aspect: layers.aspect,
            base_mip_level: layers.mip_level,
            level_count: 1,
            base_array_layer: layers.base_array_layer,
            layer_count: layers.layer_count,
        }
    }

    fn ensure_image_layout(
        &mut self,
        buffer: vk::CommandBuffer,
        image: ObjectId,
        range: &SubresourceRange,
        layout: vk::ImageLayout,
    ) -> Result<(), Error> {
        self.scene
            .ensure_layout(&self.context.device, buffer, image, range, layout)
    }

    fn finish_render_pass_layouts(
        &mut self,
        capture: &Capture,
        render_pass: ObjectId,
        views: &[ObjectId],
    ) {
        let Some(render_pass_object) = capture.render_pass(render_pass) else {
            return;
        };
        for (index, view) in views.iter().enumerate() {
            let Some(attachment) = render_pass_object.attachments.get(index) else {
                continue;
            };
            let Some((image, range)) = self.scene.view_range(*view) else {
                continue;
            };
            self.scene
                .set_layout(image, &range, attachment.final_layout);
        }
    }

    fn record_barrier(
        &mut self,
        buffer: vk::CommandBuffer,
        dependency_flags: u32,
        memory_barriers: &[MemoryBarrier],
        buffer_barriers: &[BufferBarrier],
        image_barriers: &[ImageBarrier],
    ) -> Result<(), Error> {
        let memories: Vec<vk::MemoryBarrier2<'_>> = memory_barriers
            .iter()
            .map(|barrier| {
                vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.source_stage))
                    .src_access_mask(vk::AccessFlags2::from_raw(barrier.source_access))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.destination_stage))
                    .dst_access_mask(vk::AccessFlags2::from_raw(barrier.destination_access))
            })
            .collect();
        let mut buffers: Vec<vk::BufferMemoryBarrier2<'_>> = Vec::new();
        for barrier in buffer_barriers {
            let Some(id) = barrier.buffer else {
                continue;
            };
            let handle = self.scene.buffer(id)?;
            let concurrent = self.scene.sharing_is_concurrent(id);
            buffers.push(
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.source_stage))
                    .src_access_mask(vk::AccessFlags2::from_raw(barrier.source_access))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.destination_stage))
                    .dst_access_mask(vk::AccessFlags2::from_raw(barrier.destination_access))
                    .src_queue_family_index(if concurrent {
                        vk::QUEUE_FAMILY_IGNORED
                    } else {
                        barrier.source_queue_family
                    })
                    .dst_queue_family_index(if concurrent {
                        vk::QUEUE_FAMILY_IGNORED
                    } else {
                        barrier.destination_queue_family
                    })
                    .buffer(handle)
                    .offset(barrier.offset)
                    .size(if barrier.size == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        barrier.size
                    }),
            );
        }
        let mut images: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::new();
        let mut updates = Vec::new();
        for barrier in image_barriers {
            let Some(image) = barrier.image else {
                continue;
            };
            let concurrent = self.scene.sharing_is_concurrent(image);
            let runs = self
                .scene
                .layouts
                .get(&image)
                .map(|layouts| {
                    layouts.runs(
                        barrier.range.aspect,
                        barrier.range.base_mip_level,
                        barrier.range.level_count,
                        barrier.range.base_array_layer,
                        barrier.range.layer_count,
                    )
                })
                .unwrap_or_default();
            let recorded_old = image_layout(barrier.old_layout);
            if runs.is_empty() {
                images.push(self.image_barrier(
                    barrier,
                    &barrier.range,
                    recorded_old,
                    concurrent,
                )?);
            } else {
                for run in runs {
                    let old = if run.layout == 0 {
                        recorded_old
                    } else {
                        image_layout(run.layout)
                    };
                    images.push(self.image_barrier(barrier, &run.range, old, concurrent)?);
                }
            }
            updates.push((
                image,
                barrier.range,
                image_layout(barrier.new_layout).as_raw() as u32,
            ));
        }
        let info = vk::DependencyInfo::default()
            .dependency_flags(vk::DependencyFlags::from_raw(dependency_flags))
            .memory_barriers(&memories)
            .buffer_memory_barriers(&buffers)
            .image_memory_barriers(&images);
        unsafe { self.context.device.cmd_pipeline_barrier2(buffer, &info) };
        for (image, range, layout) in updates {
            self.scene.set_layout(image, &range, layout);
        }
        Ok(())
    }

    fn image_barrier(
        &self,
        barrier: &ImageBarrier,
        range: &SubresourceRange,
        old_layout: vk::ImageLayout,
        concurrent: bool,
    ) -> Result<vk::ImageMemoryBarrier2<'static>, Error> {
        let image = barrier.image.ok_or(Error::MissingObject(0))?;
        let handle = self.scene.image(image)?;
        Ok(vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.source_stage))
            .src_access_mask(vk::AccessFlags2::from_raw(barrier.source_access))
            .dst_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.destination_stage))
            .dst_access_mask(vk::AccessFlags2::from_raw(barrier.destination_access))
            .old_layout(old_layout)
            .new_layout(image_layout(barrier.new_layout))
            .src_queue_family_index(if concurrent {
                vk::QUEUE_FAMILY_IGNORED
            } else {
                barrier.source_queue_family
            })
            .dst_queue_family_index(if concurrent {
                vk::QUEUE_FAMILY_IGNORED
            } else {
                barrier.destination_queue_family
            })
            .image(handle)
            .subresource_range(subresource_range(range)))
    }

    fn pipeline_layout_of(
        &self,
        capture: &Capture,
        pipeline: ObjectId,
    ) -> Result<vk::PipelineLayout, Error> {
        let entry = capture
            .objects
            .get(pipeline)
            .ok_or(Error::MissingObject(pipeline.raw()))?;
        let layout = match &entry.object {
            lampas_model::vulkan::Object::GraphicsPipeline(pipeline) => pipeline.layout,
            lampas_model::vulkan::Object::ComputePipeline(pipeline) => pipeline.layout,
            _ => {
                return Err(Error::UnsupportedObject {
                    id: pipeline.raw(),
                    operation: "pipeline layout",
                });
            }
        };
        self.scene
            .pipeline_layouts
            .get(&layout)
            .copied()
            .ok_or(Error::MissingObject(layout.raw()))
    }

    fn execute(&mut self, capture: &Capture) -> Result<(), Error> {
        let submissions: Vec<&Submission> = capture.submissions().collect();
        let plan = crate::schedule::plan(capture, &submissions)?;
        for (index, waits) in plan.external.iter().enumerate() {
            for wait in waits {
                self.warnings.push(format!(
                    "submission {} waits on semaphore #{}, which the captured frame never signals; replay does not recreate that wait",
                    submissions[index].sequence,
                    wait.semaphore.raw()
                ));
            }
        }
        let mut recorded = Vec::with_capacity(submissions.len());
        for (index, submission) in submissions.iter().enumerate() {
            let count = submission.command_buffers.len() as u32;
            let family = self.family_of(capture, submission.queue)?;
            let pool = self.context.pool(family)?;
            let buffers = if count == 0 {
                Vec::new()
            } else {
                let allocate = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(count);
                let buffers = check("vkAllocateCommandBuffers", unsafe {
                    self.context.device.allocate_command_buffers(&allocate)
                })?;
                self.command_buffer_count += buffers.len();
                buffers
            };
            self.descriptor_sequence = submission.descriptor_sequence;
            for (buffer, recording) in buffers.iter().zip(submission.command_buffers.iter()) {
                self.record_primary(capture, *buffer, recording.recording, family)?;
            }
            recorded.push((
                Recorded {
                    submission,
                    pool,
                    buffers,
                },
                index,
            ));
            trace(&format!("recorded {count} command buffers"));
        }
        for index in &plan.order {
            let (item, _) = &recorded[*index];
            self.submit(item, &plan.waits[*index])?;
        }
        check("vkDeviceWaitIdle", unsafe {
            self.context.device.device_wait_idle()
        })?;
        for (item, _) in recorded {
            if !item.buffers.is_empty() {
                unsafe {
                    self.context
                        .device
                        .free_command_buffers(item.pool, &item.buffers);
                }
            }
        }
        for (family, buffer) in std::mem::take(&mut self.secondaries) {
            let pool = self.context.pool(family)?;
            unsafe {
                self.context.device.free_command_buffers(pool, &[buffer]);
            }
        }
        trace("submissions complete");
        Ok(())
    }

    fn family_of(&self, capture: &Capture, queue: u32) -> Result<u32, Error> {
        capture
            .queues
            .get(&queue)
            .map(|info| info.family)
            .ok_or(Error::MissingQueue(queue))
    }

    fn submit(&self, item: &Recorded<'_>, waits: &[SemaphoreSignal]) -> Result<(), Error> {
        let submission = item.submission;
        let queue = self.context.queue(submission.queue)?;
        let wait_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = waits
            .iter()
            .map(|wait| self.semaphore_submit(wait))
            .collect::<Result<_, _>>()?;
        let signal_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = submission
            .signals
            .iter()
            .map(|signal| self.semaphore_submit(signal))
            .collect::<Result<_, _>>()?;
        let buffers: Vec<vk::CommandBufferSubmitInfo<'_>> = item
            .buffers
            .iter()
            .map(|buffer| vk::CommandBufferSubmitInfo::default().command_buffer(*buffer))
            .collect();
        let info = vk::SubmitInfo2::default()
            .command_buffer_infos(&buffers)
            .wait_semaphore_infos(&wait_infos)
            .signal_semaphore_infos(&signal_infos);
        let result = unsafe {
            self.context
                .device
                .queue_submit2(queue, &[info], vk::Fence::null())
        };
        if let Err(source) = result {
            return Err(Error::Submission {
                sequence: submission.sequence,
                queue: submission.queue,
                source,
            });
        }
        trace(&format!("submitted {} command buffers", buffers.len()));
        Ok(())
    }

    fn semaphore_submit(
        &self,
        signal: &SemaphoreSignal,
    ) -> Result<vk::SemaphoreSubmitInfo<'static>, Error> {
        let handle = *self
            .scene
            .semaphores
            .get(&signal.semaphore)
            .ok_or(Error::MissingObject(signal.semaphore.raw()))?;
        Ok(vk::SemaphoreSubmitInfo::default()
            .semaphore(handle)
            .value(signal.value)
            .stage_mask(vk::PipelineStageFlags2::from_raw(signal.stage_mask)))
    }

    fn readback(
        &mut self,
        capture: &Capture,
        compare: bool,
        target: Option<ObjectId>,
    ) -> Result<Readback, Error> {
        let image = match target {
            Some(image) => image,
            None => capture.presented_image().ok_or(Error::NoPresentedImage)?,
        };
        let snapshot = capture
            .content_at(image, lampas_model::vulkan::ContentStage::End)
            .ok_or(Error::MissingContent(image))?;
        if !snapshot.complete {
            return Err(Error::IncompleteContent(image));
        }
        let Content::Image {
            format,
            extent,
            layers,
            samples,
            ..
        } = &snapshot.content
        else {
            return Err(Error::MissingContent(image));
        };
        if *samples != lampas_model::vulkan::ContentSamples::Single {
            return Err(Error::MultisampledReadback(image));
        }
        let comparison_enabled = compare && target.is_none() && self.remaining.is_none();
        let mut offsets = Vec::with_capacity(layers.len());
        let mut total = 0u64;
        let mut expected_total = 0u64;
        for layer in layers {
            offsets.push(total);
            total = align(total + layer.data.len() as u64);
            expected_total += layer.data.len() as u64;
        }
        let buffer = create_readback_buffer(&self.context, total.max(1))?;
        let handle = self.scene.image(image)?;
        let mut transitions = Vec::new();
        let mut aspects: Vec<u32> = Vec::new();
        for layer in layers {
            let aspect = aspect_flag(layer.aspect);
            if !aspects.contains(&aspect) {
                aspects.push(aspect);
            }
        }
        for layer in layers {
            let aspect = aspect_flag(layer.aspect);
            let Some(layouts) = self.scene.layouts.get(&image) else {
                return Err(Error::ImageLayout(image));
            };
            for run in layouts.runs(aspect, layer.mip_level, 1, layer.array_layer, 1) {
                let current = image_layout(run.layout);
                if current != vk::ImageLayout::TRANSFER_SRC_OPTIMAL {
                    transitions.push((run.range, current));
                }
            }
        }
        let (queue, family) = self.context.upload_queue(capture)?;
        unsafe {
            self.context.one_shot(queue, family, |command_buffer| {
                for (range, current) in &transitions {
                    barrier(
                        &self.context.device,
                        command_buffer,
                        handle,
                        *current,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        subresource_range(range),
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
                for (layer, offset) in layers.iter().zip(offsets.iter()) {
                    let copy = vk::BufferImageCopy::default()
                        .buffer_offset(*offset)
                        .buffer_row_length(0)
                        .buffer_image_height(0)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::from_raw(aspect_flag(
                                    layer.aspect,
                                )))
                                .mip_level(layer.mip_level)
                                .base_array_layer(layer.array_layer)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .image_extent(vk::Extent3D {
                            width: (extent[0] >> layer.mip_level).max(1),
                            height: (extent[1] >> layer.mip_level).max(1),
                            depth: (extent[2] >> layer.mip_level).max(1),
                        });
                    self.context.device.cmd_copy_image_to_buffer(
                        command_buffer,
                        handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer.buffer,
                        &[copy],
                    );
                }
                for (range, current) in transitions.iter().rev() {
                    if *current == vk::ImageLayout::UNDEFINED {
                        continue;
                    }
                    barrier(
                        &self.context.device,
                        command_buffer,
                        handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        *current,
                        subresource_range(range),
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                    );
                }
                Ok::<(), Error>(())
            })??;
        }
        let pointer = check("vkMapMemory", unsafe {
            self.context.device.map_memory(
                buffer.memory,
                0,
                total.max(1),
                vk::MemoryMapFlags::empty(),
            )
        })?;
        let data =
            unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), total as usize).to_vec() };
        unsafe {
            self.context.device.unmap_memory(buffer.memory);
            self.context.device.destroy_buffer(buffer.buffer, None);
            self.context.device.free_memory(buffer.memory, None);
        }
        let mut comparison = None;
        if comparison_enabled {
            let mut differing = 0u64;
            let mut max_difference = 0u8;
            let mut first_difference = None;
            for (cursor, layer) in layers.iter().enumerate() {
                let expected = &layer.data;
                let actual =
                    &data[offsets[cursor] as usize..offsets[cursor] as usize + expected.len()];
                for (index, (left, right)) in expected.iter().zip(actual.iter()).enumerate() {
                    if left != right {
                        differing += 1;
                        max_difference = max_difference.max(left.abs_diff(*right));
                        if first_difference.is_none() {
                            first_difference = Some(offsets[cursor] + index as u64);
                        }
                    }
                }
            }
            comparison = Some(Comparison {
                identical: differing == 0,
                total_bytes: expected_total,
                differing_bytes: differing,
                max_difference,
                first_difference,
            });
        }
        let first = layers.first().ok_or(Error::MissingContent(image))?;
        Ok(Readback {
            image,
            width: (extent[0] >> first.mip_level).max(1),
            height: (extent[1] >> first.mip_level).max(1),
            format: *format,
            aspect: first.aspect,
            pixels: data[offsets[0] as usize..offsets[0] as usize + first.data.len()].to_vec(),
            comparison,
        })
    }
}

struct Recorded<'a> {
    submission: &'a Submission,
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
}

struct Readback {
    image: ObjectId,
    width: u32,
    height: u32,
    format: PixelFormat,
    aspect: lampas_image::ImageAspect,
    pixels: Vec<u8>,
    comparison: Option<Comparison>,
}

struct ReadbackBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

fn create_readback_buffer(context: &Context, size: u64) -> Result<ReadbackBuffer, Error> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = check("vkCreateBuffer", unsafe {
        context.device.create_buffer(&info, None)
    })?;
    let requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
    let memory_type = context
        .find_memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )
        .ok_or(Error::MemoryType)?;
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(1))
        .memory_type_index(memory_type);
    let memory = check("vkAllocateMemory", unsafe {
        context.device.allocate_memory(&allocate, None)
    })?;
    check("vkBindBufferMemory", unsafe {
        context.device.bind_buffer_memory(buffer, memory, 0)
    })?;
    Ok(ReadbackBuffer { buffer, memory })
}

fn rect(area: &lampas_model::vulkan::Rect) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: area.offset[0],
            y: area.offset[1],
        },
        extent: vk::Extent2D {
            width: area.extent[0],
            height: area.extent[1],
        },
    }
}

fn viewport(viewport: &lampas_model::vulkan::Viewport) -> vk::Viewport {
    vk::Viewport {
        x: viewport.x,
        y: viewport.y,
        width: viewport.width,
        height: viewport.height,
        min_depth: viewport.min_depth,
        max_depth: viewport.max_depth,
    }
}

fn scissor(rect: &lampas_model::vulkan::Rect) -> vk::Rect2D {
    self::rect(rect)
}

fn buffer_image_copy(region: &lampas_model::vulkan::BufferImageCopy) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(region.buffer_offset)
        .buffer_row_length(region.buffer_row_length)
        .buffer_image_height(region.buffer_image_height)
        .image_subresource(subresource_layers(&region.image_subresource))
        .image_offset(vk::Offset3D {
            x: region.image_offset[0],
            y: region.image_offset[1],
            z: region.image_offset[2],
        })
        .image_extent(vk::Extent3D {
            width: region.image_extent[0],
            height: region.image_extent[1],
            depth: region.image_extent[2],
        })
}

fn subresource_layers(
    layers: &lampas_model::vulkan::SubresourceLayers,
) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(layers.aspect))
        .mip_level(layers.mip_level)
        .base_array_layer(layers.base_array_layer)
        .layer_count(layers.layer_count)
}

fn image_copy(region: &lampas_model::vulkan::ImageCopy) -> vk::ImageCopy {
    vk::ImageCopy {
        src_subresource: subresource_layers(&region.source_subresource),
        src_offset: vk::Offset3D {
            x: region.source_offset[0],
            y: region.source_offset[1],
            z: region.source_offset[2],
        },
        dst_subresource: subresource_layers(&region.destination_subresource),
        dst_offset: vk::Offset3D {
            x: region.destination_offset[0],
            y: region.destination_offset[1],
            z: region.destination_offset[2],
        },
        extent: vk::Extent3D {
            width: region.extent[0],
            height: region.extent[1],
            depth: region.extent[2],
        },
    }
}

fn image_blit(region: &lampas_model::vulkan::ImageBlit) -> vk::ImageBlit {
    vk::ImageBlit {
        src_subresource: subresource_layers(&region.source_subresource),
        src_offsets: [
            vk::Offset3D {
                x: region.source_offsets[0][0],
                y: region.source_offsets[0][1],
                z: region.source_offsets[0][2],
            },
            vk::Offset3D {
                x: region.source_offsets[1][0],
                y: region.source_offsets[1][1],
                z: region.source_offsets[1][2],
            },
        ],
        dst_subresource: subresource_layers(&region.destination_subresource),
        dst_offsets: [
            vk::Offset3D {
                x: region.destination_offsets[0][0],
                y: region.destination_offsets[0][1],
                z: region.destination_offsets[0][2],
            },
            vk::Offset3D {
                x: region.destination_offsets[1][0],
                y: region.destination_offsets[1][1],
                z: region.destination_offsets[1][2],
            },
        ],
    }
}

fn image_resolve(region: &lampas_model::vulkan::ImageResolve) -> vk::ImageResolve {
    vk::ImageResolve {
        src_subresource: subresource_layers(&region.source_subresource),
        src_offset: vk::Offset3D {
            x: region.source_offset[0],
            y: region.source_offset[1],
            z: region.source_offset[2],
        },
        dst_subresource: subresource_layers(&region.destination_subresource),
        dst_offset: vk::Offset3D {
            x: region.destination_offset[0],
            y: region.destination_offset[1],
            z: region.destination_offset[2],
        },
        extent: vk::Extent3D {
            width: region.extent[0],
            height: region.extent[1],
            depth: region.extent[2],
        },
    }
}

fn subresource_range(range: &lampas_model::vulkan::SubresourceRange) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(range.aspect))
        .base_mip_level(range.base_mip_level)
        .level_count(range.level_count)
        .base_array_layer(range.base_array_layer)
        .layer_count(range.layer_count)
}

fn barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    range: vk::ImageSubresourceRange,
    source_access: vk::AccessFlags,
    destination_access: vk::AccessFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
        .src_access_mask(source_access)
        .dst_access_mask(destination_access);
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

fn align(value: u64) -> u64 {
    value.div_ceil(16) * 16
}

fn trace(message: &str) {
    if std::env::var_os("LAMPAS_REPLAY_TRACE").is_some() {
        eprintln!("lampas replay: {message}");
    }
}
