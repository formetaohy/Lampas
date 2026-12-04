use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_vec, put_vec};
use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct ColorAttachment {
    pub view: ObjectId,
    pub load: bool,
    pub clear: [u8; 16],
}

#[derive(Clone, Debug)]
pub struct DepthAttachment {
    pub view: ObjectId,
    pub load: bool,
    pub clear: [u8; 16],
}

#[derive(Clone, Debug)]
pub enum Command {
    BeginRenderPass {
        framebuffer: ObjectId,
        render_area: [i32; 4],
        clear_values: Vec<[u8; 16]>,
    },
    EndRenderPass,
    BeginRendering {
        colors: Vec<ColorAttachment>,
        depth: Option<DepthAttachment>,
        extent: [u32; 2],
    },
    EndRendering,
    BindPipeline {
        pipeline: ObjectId,
    },
    BindDescriptorSets {
        layout: ObjectId,
        first_set: u32,
        sets: Vec<ObjectId>,
    },
    BindVertexBuffer {
        binding: u32,
        buffer: ObjectId,
        offset: u64,
    },
    BindIndexBuffer {
        buffer: ObjectId,
        offset: u64,
        index_type: u32,
    },
    PushConstants {
        offset: u32,
        data: Vec<u8>,
    },
    SetViewport {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        min_depth: f32,
        max_depth: f32,
    },
    SetScissor {
        x: i32,
        y: i32,
        width: u32,
        height: u32,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer: ObjectId,
        offset: u64,
        draw_count: u32,
        stride: u32,
        indexed: bool,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        buffer: ObjectId,
        offset: u64,
    },
    CopyBuffer {
        source: ObjectId,
        destination: ObjectId,
        regions: u32,
    },
    CopyBufferImage {
        buffer: ObjectId,
        image: ObjectId,
        to_image: bool,
        regions: u32,
    },
    CopyImage {
        source: ObjectId,
        destination: ObjectId,
        regions: u32,
    },
    BlitImage {
        source: ObjectId,
        destination: ObjectId,
        regions: u32,
    },
    ClearColorImage {
        image: ObjectId,
    },
    ClearDepthStencilImage {
        image: ObjectId,
    },
    PipelineBarrier {
        buffer_barriers: u32,
        image_barriers: u32,
    },
    MarkerBegin {
        name: String,
        color: [f32; 4],
    },
    MarkerEnd,
    InsertLabel {
        name: String,
    },
    ExecuteCommands {
        command_buffers: Vec<ObjectId>,
    },
}

impl Command {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        match self {
            Self::BeginRenderPass {
                framebuffer,
                render_area,
                clear_values,
            } => {
                writer.u8(0);
                writer.u32(framebuffer.raw());
                for value in render_area {
                    writer.i32(*value);
                }
                put_vec(writer, clear_values, |writer, value| {
                    writer.bytes(value);
                    Ok(())
                })?;
            }
            Self::EndRenderPass => writer.u8(1),
            Self::BeginRendering {
                colors,
                depth,
                extent,
            } => {
                writer.u8(2);
                put_vec(writer, colors, |writer, color| {
                    writer.u32(color.view.raw());
                    writer.bool(color.load);
                    writer.bytes(&color.clear);
                    Ok(())
                })?;
                match depth {
                    Some(depth) => {
                        writer.bool(true);
                        writer.u32(depth.view.raw());
                        writer.bool(depth.load);
                        writer.bytes(&depth.clear);
                    }
                    None => writer.bool(false),
                }
                writer.u32(extent[0]);
                writer.u32(extent[1]);
            }
            Self::EndRendering => writer.u8(3),
            Self::BindPipeline { pipeline } => {
                writer.u8(4);
                writer.u32(pipeline.raw());
            }
            Self::BindDescriptorSets {
                layout,
                first_set,
                sets,
            } => {
                writer.u8(5);
                writer.u32(layout.raw());
                writer.u32(*first_set);
                put_vec(writer, sets, |writer, id| {
                    writer.u32(id.raw());
                    Ok(())
                })?;
            }
            Self::BindVertexBuffer {
                binding,
                buffer,
                offset,
            } => {
                writer.u8(6);
                writer.u32(*binding);
                writer.u32(buffer.raw());
                writer.u64(*offset);
            }
            Self::BindIndexBuffer {
                buffer,
                offset,
                index_type,
            } => {
                writer.u8(7);
                writer.u32(buffer.raw());
                writer.u64(*offset);
                writer.u32(*index_type);
            }
            Self::PushConstants { offset, data } => {
                writer.u8(8);
                writer.u32(*offset);
                writer.count(data.len())?;
                writer.bytes(data);
            }
            Self::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            } => {
                writer.u8(9);
                for value in [x, y, width, height, min_depth, max_depth] {
                    writer.f32(*value);
                }
            }
            Self::SetScissor {
                x,
                y,
                width,
                height,
            } => {
                writer.u8(10);
                writer.i32(*x);
                writer.i32(*y);
                writer.u32(*width);
                writer.u32(*height);
            }
            Self::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                writer.u8(11);
                writer.u32(*vertex_count);
                writer.u32(*instance_count);
                writer.u32(*first_vertex);
                writer.u32(*first_instance);
            }
            Self::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                writer.u8(12);
                writer.u32(*index_count);
                writer.u32(*instance_count);
                writer.u32(*first_index);
                writer.i32(*vertex_offset);
                writer.u32(*first_instance);
            }
            Self::DrawIndirect {
                buffer,
                offset,
                draw_count,
                stride,
                indexed,
            } => {
                writer.u8(13);
                writer.u32(buffer.raw());
                writer.u64(*offset);
                writer.u32(*draw_count);
                writer.u32(*stride);
                writer.bool(*indexed);
            }
            Self::Dispatch { x, y, z } => {
                writer.u8(14);
                writer.u32(*x);
                writer.u32(*y);
                writer.u32(*z);
            }
            Self::DispatchIndirect { buffer, offset } => {
                writer.u8(15);
                writer.u32(buffer.raw());
                writer.u64(*offset);
            }
            Self::CopyBuffer {
                source,
                destination,
                regions,
            } => {
                writer.u8(16);
                writer.u32(source.raw());
                writer.u32(destination.raw());
                writer.u32(*regions);
            }
            Self::CopyBufferImage {
                buffer,
                image,
                to_image,
                regions,
            } => {
                writer.u8(17);
                writer.u32(buffer.raw());
                writer.u32(image.raw());
                writer.bool(*to_image);
                writer.u32(*regions);
            }
            Self::CopyImage {
                source,
                destination,
                regions,
            } => {
                writer.u8(18);
                writer.u32(source.raw());
                writer.u32(destination.raw());
                writer.u32(*regions);
            }
            Self::BlitImage {
                source,
                destination,
                regions,
            } => {
                writer.u8(19);
                writer.u32(source.raw());
                writer.u32(destination.raw());
                writer.u32(*regions);
            }
            Self::ClearColorImage { image } => {
                writer.u8(20);
                writer.u32(image.raw());
            }
            Self::ClearDepthStencilImage { image } => {
                writer.u8(21);
                writer.u32(image.raw());
            }
            Self::PipelineBarrier {
                buffer_barriers,
                image_barriers,
            } => {
                writer.u8(22);
                writer.u32(*buffer_barriers);
                writer.u32(*image_barriers);
            }
            Self::MarkerBegin { name, color } => {
                writer.u8(23);
                writer.string(name)?;
                for value in color {
                    writer.f32(*value);
                }
            }
            Self::MarkerEnd => writer.u8(24),
            Self::InsertLabel { name } => {
                writer.u8(25);
                writer.string(name)?;
            }
            Self::ExecuteCommands { command_buffers } => {
                writer.u8(26);
                put_vec(writer, command_buffers, |writer, id| {
                    writer.u32(id.raw());
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            0 => {
                let framebuffer = ObjectId::from_raw(reader.u32()?);
                let render_area = [reader.i32()?, reader.i32()?, reader.i32()?, reader.i32()?];
                let clear_values = get_vec(reader, |reader| {
                    let mut value = [0u8; 16];
                    for byte in &mut value {
                        *byte = reader.u8()?;
                    }
                    Ok(value)
                })?;
                Self::BeginRenderPass {
                    framebuffer,
                    render_area,
                    clear_values,
                }
            }
            1 => Self::EndRenderPass,
            2 => {
                let colors = get_vec(reader, |reader| {
                    let view = ObjectId::from_raw(reader.u32()?);
                    let load = reader.bool()?;
                    let mut clear = [0u8; 16];
                    for byte in &mut clear {
                        *byte = reader.u8()?;
                    }
                    Ok(ColorAttachment { view, load, clear })
                })?;
                let depth = if reader.bool()? {
                    let view = ObjectId::from_raw(reader.u32()?);
                    let load = reader.bool()?;
                    let mut clear = [0u8; 16];
                    for byte in &mut clear {
                        *byte = reader.u8()?;
                    }
                    Some(DepthAttachment { view, load, clear })
                } else {
                    None
                };
                let extent = [reader.u32()?, reader.u32()?];
                Self::BeginRendering {
                    colors,
                    depth,
                    extent,
                }
            }
            3 => Self::EndRendering,
            4 => Self::BindPipeline {
                pipeline: ObjectId::from_raw(reader.u32()?),
            },
            5 => Self::BindDescriptorSets {
                layout: ObjectId::from_raw(reader.u32()?),
                first_set: reader.u32()?,
                sets: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            },
            6 => Self::BindVertexBuffer {
                binding: reader.u32()?,
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
            },
            7 => Self::BindIndexBuffer {
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
                index_type: reader.u32()?,
            },
            8 => Self::PushConstants {
                offset: reader.u32()?,
                data: reader.bytes()?,
            },
            9 => Self::SetViewport {
                x: reader.f32()?,
                y: reader.f32()?,
                width: reader.f32()?,
                height: reader.f32()?,
                min_depth: reader.f32()?,
                max_depth: reader.f32()?,
            },
            10 => Self::SetScissor {
                x: reader.i32()?,
                y: reader.i32()?,
                width: reader.u32()?,
                height: reader.u32()?,
            },
            11 => Self::Draw {
                vertex_count: reader.u32()?,
                instance_count: reader.u32()?,
                first_vertex: reader.u32()?,
                first_instance: reader.u32()?,
            },
            12 => Self::DrawIndexed {
                index_count: reader.u32()?,
                instance_count: reader.u32()?,
                first_index: reader.u32()?,
                vertex_offset: reader.i32()?,
                first_instance: reader.u32()?,
            },
            13 => Self::DrawIndirect {
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
                draw_count: reader.u32()?,
                stride: reader.u32()?,
                indexed: reader.bool()?,
            },
            14 => Self::Dispatch {
                x: reader.u32()?,
                y: reader.u32()?,
                z: reader.u32()?,
            },
            15 => Self::DispatchIndirect {
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
            },
            16 => Self::CopyBuffer {
                source: ObjectId::from_raw(reader.u32()?),
                destination: ObjectId::from_raw(reader.u32()?),
                regions: reader.u32()?,
            },
            17 => Self::CopyBufferImage {
                buffer: ObjectId::from_raw(reader.u32()?),
                image: ObjectId::from_raw(reader.u32()?),
                to_image: reader.bool()?,
                regions: reader.u32()?,
            },
            18 => Self::CopyImage {
                source: ObjectId::from_raw(reader.u32()?),
                destination: ObjectId::from_raw(reader.u32()?),
                regions: reader.u32()?,
            },
            19 => Self::BlitImage {
                source: ObjectId::from_raw(reader.u32()?),
                destination: ObjectId::from_raw(reader.u32()?),
                regions: reader.u32()?,
            },
            20 => Self::ClearColorImage {
                image: ObjectId::from_raw(reader.u32()?),
            },
            21 => Self::ClearDepthStencilImage {
                image: ObjectId::from_raw(reader.u32()?),
            },
            22 => Self::PipelineBarrier {
                buffer_barriers: reader.u32()?,
                image_barriers: reader.u32()?,
            },
            23 => Self::MarkerBegin {
                name: reader.string()?,
                color: [reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?],
            },
            24 => Self::MarkerEnd,
            25 => Self::InsertLabel {
                name: reader.string()?,
            },
            26 => Self::ExecuteCommands {
                command_buffers: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            },
            value => {
                return Err(Error::UnknownTag {
                    kind: "command",
                    value: u32::from(value),
                });
            }
        })
    }
}
