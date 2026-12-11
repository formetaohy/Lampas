use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_image::{Channel, ImageAspect, PixelFormat};
use lampas_model::vulkan::{DynamicKind, DynamicState, Object, VertexAttribute};
use thiserror::Error;

use crate::capture::Capture;
use crate::frame::{DrawCall, EventKind, Frame};

#[derive(Debug, Error)]
pub enum Error {
    #[error("the frame has no event {0}")]
    MissingEvent(u32),
    #[error("event {event} is a {kind}, not a draw")]
    NotDraw { event: u32, kind: &'static str },
    #[error("event {event} carries no captured draw parameters")]
    MissingDraw { event: u32 },
    #[error("event {event} has no captured state")]
    MissingState { event: u32 },
    #[error("event {event} has no graphics pipeline")]
    MissingPipeline { event: u32 },
    #[error("pipeline {} is missing from the capture", pipeline.raw())]
    MissingPipelineObject { pipeline: ObjectId },
    #[error("geometry of {0} is not available; only vertex fetching draws carry it")]
    UnsupportedDraw(&'static str),
    #[error(
        "event {event} issues {count} draw(s); pass --sub with a value below {count} to choose one"
    )]
    SubDrawOutOfRange { event: u32, count: u32 },
    #[error(
        "event {event} reads its draw count indirect, but the count buffer cannot hold a count for its {count} draw limit"
    )]
    IndirectCount { event: u32, count: u32 },
    #[error(
        "event {event} draws {count} instance(s); pass --instance with a value below {count} to choose one"
    )]
    InstanceOutOfRange { event: u32, count: u32 },
    #[error("event {event} uses index type {kind}, which geometry cannot decode")]
    UnsupportedIndexType { event: u32, kind: u32 },
    #[error(
        "vertex attribute {location} uses format {format}, which geometry cannot decode as numeric vertex data"
    )]
    UnsupportedVertexFormat { location: u32, format: u32 },
    #[error("vertex attribute {location} refers to binding {binding}, which the draw never bound")]
    MissingVertexBinding { location: u32, binding: u32 },
    #[error("buffer {} is missing from the capture", buffer.raw())]
    MissingBuffer { buffer: ObjectId },
    #[error("the capture holds no content for buffer {}", buffer.raw())]
    MissingBufferContent { buffer: ObjectId },
    #[error(
        "buffer {buffer} holds {limit} bytes, but fetching vertex {vertex} attribute {location} reads {size} bytes from offset {offset}"
    )]
    BufferOverrun {
        buffer: u32,
        vertex: u32,
        location: u32,
        offset: u64,
        size: u64,
        limit: u64,
    },
    #[error(
        "index {index} at draw position {position} resolves to vertex {vertex}, which no vertex buffer can address"
    )]
    VertexOverflow {
        index: u32,
        position: u32,
        vertex: i64,
    },
    #[error(
        "event {event} binds an index buffer but its {size} bytes cannot hold the drawn indices"
    )]
    IndexOverrun { event: u32, size: u64 },
    #[error(
        "event {event} addresses indirect draw {draw} at offset {offset} stride {stride}, which wraps past the indirect buffer address space"
    )]
    IndirectAddress {
        event: u32,
        draw: u32,
        offset: u64,
        stride: u64,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct BufferRange {
    pub buffer: ObjectId,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct Selection {
    pub instance: u32,
    pub sub: u32,
    pub first: u32,
    pub count: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
pub struct Column {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub format_name: &'static str,
    pub components: u8,
}

#[derive(Clone, Debug)]
pub struct Row {
    pub index: Option<u32>,
    pub vertex: Option<u32>,
    pub values: Vec<[f64; 4]>,
    pub restart: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct DrawParameters {
    pub sub: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

impl DrawParameters {
    pub fn elements(&self) -> u32 {
        if self.index_count > 0 {
            self.index_count
        } else {
            self.vertex_count
        }
    }

    pub fn instance_range(&self) -> std::ops::Range<u32> {
        self.first_instance..self.first_instance.saturating_add(self.instance_count)
    }
}

#[derive(Clone, Debug)]
pub struct DrawList {
    pub event: u32,
    pub label: String,
    pub indexed: bool,
    pub indirect: bool,
    pub draws: Vec<DrawParameters>,
}

#[derive(Clone, Debug)]
pub struct Geometry {
    pub event: u32,
    pub label: String,
    pub indexed: bool,
    pub indirect: bool,
    pub draws: u32,
    pub draw: DrawParameters,
    pub instance: u32,
    pub columns: Vec<Column>,
    pub rows: Vec<Row>,
    pub skipped: u32,
}

#[derive(Clone, Copy, Debug)]
struct IndexPlan {
    buffer: ObjectId,
    offset: u64,
    size: u32,
    restart: Option<u32>,
}

#[derive(Clone, Copy, Debug)]
struct BindingPlan {
    binding: u32,
    buffer: ObjectId,
    offset: u64,
    stride: u64,
    per_instance: bool,
    divisor: u32,
}

#[derive(Clone, Copy, Debug)]
struct AttributePlan {
    location: u32,
    binding: u32,
    offset: u64,
    bytes: u32,
    format: PixelFormat,
    channels: &'static [Channel],
}

#[derive(Clone, Copy, Debug)]
struct IndirectPlan {
    buffer: ObjectId,
    offset: u64,
    stride: u64,
    count: u32,
    count_buffer: Option<(ObjectId, u64)>,
    indexed: bool,
}

#[derive(Clone, Debug)]
enum Sequence {
    Direct(Draw),
    Multi(Vec<Draw>),
    Indirect(IndirectPlan),
}

#[derive(Clone, Copy, Debug)]
struct Draw {
    vertex_count: u32,
    index_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
    sub: u32,
}

impl Draw {
    fn parameters(self) -> DrawParameters {
        DrawParameters {
            sub: self.sub,
            vertex_count: self.vertex_count,
            index_count: self.index_count,
            instance_count: self.instance_count,
            first_vertex: self.first_vertex,
            first_index: self.first_index,
            vertex_offset: self.vertex_offset,
            first_instance: self.first_instance,
        }
    }
}

pub struct Plan {
    event: u32,
    label: String,
    sequence: Sequence,
    index: Option<IndexPlan>,
    bindings: Vec<BindingPlan>,
    attributes: Vec<AttributePlan>,
    indexed: bool,
    ranges: Vec<BufferRange>,
}

impl Plan {
    pub fn of(capture: &Capture, frame: &Frame, event: u32) -> Result<Self, Error> {
        let entry = frame
            .events
            .iter()
            .find(|candidate| candidate.id.raw() == event)
            .ok_or(Error::MissingEvent(event))?;
        if entry.kind != EventKind::Draw {
            return Err(Error::NotDraw {
                event,
                kind: entry.kind.name(),
            });
        }
        let call = entry.draw.clone().ok_or(Error::MissingDraw { event })?;
        let state = entry.state.as_ref().ok_or(Error::MissingState { event })?;
        let pipeline_id = state.pipeline.ok_or(Error::MissingPipeline { event })?;
        let Some(Object::GraphicsPipeline(pipeline)) =
            capture.objects.get(pipeline_id).map(|entry| &entry.object)
        else {
            return Err(Error::MissingPipelineObject {
                pipeline: pipeline_id,
            });
        };
        let dynamic = state.dynamic.iter().rev().find_map(|state| match state {
            DynamicState::VertexInput {
                bindings,
                attributes,
            } => Some((bindings.as_slice(), attributes.as_slice())),
            _ => None,
        });
        let (bindings, attributes) = dynamic.unwrap_or((
            pipeline.vertex_bindings.as_slice(),
            pipeline.vertex_attributes.as_slice(),
        ));
        let attributes = attributes
            .iter()
            .map(attribute_plan)
            .collect::<Result<Vec<_>, Error>>()?;
        let mut plans = Vec::new();
        for binding in bindings {
            if !attributes
                .iter()
                .any(|attribute| attribute.binding == binding.binding)
            {
                continue;
            }
            let Some(vertex) = state
                .vertex_buffers
                .iter()
                .find(|candidate| candidate.binding == binding.binding)
            else {
                return Err(Error::MissingVertexBinding {
                    location: attributes
                        .iter()
                        .find(|attribute| attribute.binding == binding.binding)
                        .map(|attribute| attribute.location)
                        .unwrap_or(0),
                    binding: binding.binding,
                });
            };
            if vertex.buffer.is_none() {
                return Err(Error::MissingVertexBinding {
                    location: attributes
                        .iter()
                        .find(|attribute| attribute.binding == binding.binding)
                        .map(|attribute| attribute.location)
                        .unwrap_or(0),
                    binding: binding.binding,
                });
            }
            plans.push(BindingPlan {
                binding: binding.binding,
                buffer: vertex.buffer,
                offset: vertex.offset,
                stride: vertex.stride.unwrap_or(u64::from(binding.stride)),
                per_instance: binding.input_rate == 1,
                divisor: binding.divisor.max(1),
            });
        }
        let mut ranges: Vec<BufferRange> = Vec::new();
        let mut note = |buffer: ObjectId| -> Result<(), Error> {
            if ranges.iter().any(|range| range.buffer == buffer) {
                return Ok(());
            }
            let Some(Object::Buffer(object)) =
                capture.objects.get(buffer).map(|entry| &entry.object)
            else {
                return Err(Error::MissingBuffer { buffer });
            };
            ranges.push(BufferRange {
                buffer,
                offset: 0,
                size: object.size,
            });
            Ok(())
        };
        for binding in &plans {
            note(binding.buffer)?;
        }
        let restart_enable =
            match state.dynamic_gated(pipeline, DynamicKind::PrimitiveRestartEnable) {
                Some(DynamicState::PrimitiveRestartEnable(enable)) => *enable,
                _ => pipeline.primitive_restart,
            };
        let index = match (&call, &state.index_buffer) {
            (
                DrawCall::Indexed { .. }
                | DrawCall::Indirect { indexed: true, .. }
                | DrawCall::IndirectCount { indexed: true, .. }
                | DrawCall::Multi { indexed: true, .. },
                Some(binding),
            ) => {
                let (size, restart) = match binding.index_type {
                    0 => (2u32, 0xffffu32),
                    1 => (4, 0xffff_ffff),
                    1_000_264_000 => (1, 0xff),
                    kind => {
                        return Err(Error::UnsupportedIndexType { event, kind });
                    }
                };
                note(binding.buffer)?;
                Some(IndexPlan {
                    buffer: binding.buffer,
                    offset: binding.offset,
                    size,
                    restart: restart_enable.then_some(restart),
                })
            }
            _ => None,
        };
        let (sequence, indexed) = match call {
            DrawCall::Vertices {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => (
                Sequence::Direct(Draw {
                    vertex_count,
                    index_count: 0,
                    instance_count,
                    first_vertex,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance,
                    sub: 0,
                }),
                false,
            ),
            DrawCall::Indexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => (
                Sequence::Direct(Draw {
                    vertex_count: 0,
                    index_count,
                    instance_count,
                    first_vertex: 0,
                    first_index,
                    vertex_offset,
                    first_instance,
                    sub: 0,
                }),
                true,
            ),
            DrawCall::Indirect {
                buffer,
                offset,
                draw_count,
                stride,
                indexed,
            } => {
                note(buffer)?;
                (
                    Sequence::Indirect(IndirectPlan {
                        buffer,
                        offset,
                        stride: u64::from(stride),
                        count: draw_count,
                        count_buffer: None,
                        indexed,
                    }),
                    indexed,
                )
            }
            DrawCall::IndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                indexed,
            } => {
                note(buffer)?;
                note(count_buffer)?;
                (
                    Sequence::Indirect(IndirectPlan {
                        buffer,
                        offset,
                        stride: u64::from(stride),
                        count: max_draw_count,
                        count_buffer: Some((count_buffer, count_offset)),
                        indexed,
                    }),
                    indexed,
                )
            }
            DrawCall::Multi {
                segments,
                instances,
                first_instance,
                indexed,
            } => {
                let draws = segments
                    .iter()
                    .enumerate()
                    .map(|(sub, segment)| Draw {
                        vertex_count: match indexed {
                            true => 0,
                            false => segment.count,
                        },
                        index_count: match indexed {
                            true => segment.count,
                            false => 0,
                        },
                        instance_count: instances,
                        first_vertex: match indexed {
                            true => 0,
                            false => segment.first,
                        },
                        first_index: match indexed {
                            true => segment.first,
                            false => 0,
                        },
                        vertex_offset: segment.vertex_offset,
                        first_instance,
                        sub: sub as u32,
                    })
                    .collect();
                (Sequence::Multi(draws), indexed)
            }
            DrawCall::MeshTasks { .. } | DrawCall::MeshTasksNv { .. } => {
                return Err(Error::UnsupportedDraw("mesh tasks"));
            }
            DrawCall::MeshTasksIndirect { .. } | DrawCall::MeshTasksIndirectCount { .. } => {
                return Err(Error::UnsupportedDraw("mesh task indirection"));
            }
        };
        if indexed && index.is_none() {
            return Err(Error::UnsupportedDraw(
                "an indexed draw without an index buffer",
            ));
        }
        Ok(Self {
            event,
            label: entry.label.clone(),
            sequence,
            index,
            bindings: plans,
            attributes,
            indexed,
            ranges,
        })
    }

    pub fn ranges(&self) -> &[BufferRange] {
        &self.ranges
    }

    pub fn draws(&self, contents: &BTreeMap<ObjectId, Vec<u8>>) -> Result<DrawList, Error> {
        let buffer = |id: ObjectId| -> Result<&[u8], Error> {
            contents
                .get(&id)
                .map(Vec::as_slice)
                .ok_or(Error::MissingBufferContent { buffer: id })
        };
        let draws = match &self.sequence {
            Sequence::Direct(draw) => vec![draw.parameters()],
            Sequence::Multi(draws) => draws.iter().map(|draw| draw.parameters()).collect(),
            Sequence::Indirect(indirect) => {
                let count = self.indirect_count(buffer, *indirect)?;
                let data = buffer(indirect.buffer)?;
                (0..count)
                    .map(|sub| {
                        self.indirect_draw(data, *indirect, sub, count)
                            .map(Draw::parameters)
                    })
                    .collect::<Result<Vec<_>, Error>>()?
            }
        };
        Ok(DrawList {
            event: self.event,
            label: self.label.clone(),
            indexed: self.indexed,
            indirect: matches!(self.sequence, Sequence::Indirect(_)),
            draws,
        })
    }

    fn indirect_count<'a>(
        &self,
        buffer: impl Fn(ObjectId) -> Result<&'a [u8], Error>,
        indirect: IndirectPlan,
    ) -> Result<u32, Error> {
        match indirect.count_buffer {
            Some((count_buffer, offset)) => {
                let data = buffer(count_buffer)?;
                let end = offset.checked_add(4).ok_or(Error::IndirectCount {
                    event: self.event,
                    count: indirect.count,
                })?;
                if end > data.len() as u64 {
                    return Err(Error::IndirectCount {
                        event: self.event,
                        count: indirect.count,
                    });
                }
                Ok(u32::from_le_bytes(
                    data[offset as usize..end as usize]
                        .try_into()
                        .expect("four bytes"),
                )
                .min(indirect.count))
            }
            None => Ok(indirect.count),
        }
    }

    pub fn decode(
        &self,
        contents: &BTreeMap<ObjectId, Vec<u8>>,
        selection: Selection,
    ) -> Result<Geometry, Error> {
        let buffer = |id: ObjectId| -> Result<&[u8], Error> {
            contents
                .get(&id)
                .map(Vec::as_slice)
                .ok_or(Error::MissingBufferContent { buffer: id })
        };
        let draw = self.draw(buffer, selection.sub)?;
        if selection.instance >= draw.instance_count {
            return Err(Error::InstanceOutOfRange {
                event: self.event,
                count: draw.instance_count,
            });
        }
        let indices = match self.index {
            Some(index) if self.indexed => {
                let data = buffer(index.buffer)?;
                let start = index
                    .offset
                    .checked_add(u64::from(draw.first_index) * u64::from(index.size))
                    .ok_or(Error::IndexOverrun {
                        event: self.event,
                        size: data.len() as u64,
                    })?;
                let size = u64::from(draw.index_count) * u64::from(index.size);
                let end = start.checked_add(size).ok_or(Error::IndexOverrun {
                    event: self.event,
                    size: data.len() as u64,
                })?;
                if end > data.len() as u64 {
                    return Err(Error::IndexOverrun {
                        event: self.event,
                        size: data.len() as u64,
                    });
                }
                let mut values = Vec::with_capacity(draw.index_count as usize);
                for position in 0..draw.index_count {
                    let offset = (start + u64::from(position) * u64::from(index.size)) as usize;
                    values.push(match index.size {
                        1 => u32::from(data[offset]),
                        2 => u32::from(u16::from_le_bytes([data[offset], data[offset + 1]])),
                        4 => u32::from_le_bytes([
                            data[offset],
                            data[offset + 1],
                            data[offset + 2],
                            data[offset + 3],
                        ]),
                        _ => {
                            return Err(Error::UnsupportedIndexType {
                                event: self.event,
                                kind: index.size,
                            });
                        }
                    });
                }
                Some(values)
            }
            _ => None,
        };
        let columns: Vec<Column> = self
            .attributes
            .iter()
            .map(|attribute| Column {
                location: attribute.location,
                binding: attribute.binding,
                format: attribute.format.vulkan_code(),
                format_name: attribute.format.name(),
                components: component_count(attribute.channels),
            })
            .collect();
        let instance = draw.first_instance.checked_add(selection.instance).ok_or(
            Error::InstanceOutOfRange {
                event: self.event,
                count: draw.instance_count,
            },
        )?;
        let total = if self.indexed {
            draw.index_count
        } else {
            draw.vertex_count
        };
        let first = selection.first.min(total);
        let available = total - first;
        let count = selection.count.unwrap_or(available).min(available);
        let mut rows = Vec::with_capacity(count as usize);
        for position in first..first + count {
            let (index, vertex, restart) = if let Some(indices) = &indices {
                let index = indices[position as usize];
                let restart = self
                    .index
                    .and_then(|plan| plan.restart)
                    .is_some_and(|sentinel| index == sentinel);
                (
                    Some(index),
                    i64::from(index) + i64::from(draw.vertex_offset),
                    restart,
                )
            } else {
                (
                    None,
                    i64::from(draw.first_vertex) + i64::from(position),
                    false,
                )
            };
            if restart {
                rows.push(Row {
                    index,
                    vertex: None,
                    values: Vec::new(),
                    restart: true,
                });
                continue;
            }
            let vertex = u32::try_from(vertex).map_err(|_| Error::VertexOverflow {
                index: index.unwrap_or(position),
                position,
                vertex,
            })?;
            let mut values = Vec::with_capacity(self.attributes.len());
            for attribute in &self.attributes {
                let binding = self
                    .bindings
                    .iter()
                    .find(|binding| binding.binding == attribute.binding)
                    .ok_or(Error::MissingVertexBinding {
                        location: attribute.location,
                        binding: attribute.binding,
                    })?;
                let element = if binding.per_instance {
                    u64::from(instance / binding.divisor)
                } else {
                    u64::from(vertex)
                };
                let offset = binding
                    .offset
                    .saturating_add(element.saturating_mul(binding.stride))
                    .saturating_add(attribute.offset);
                let data = buffer(binding.buffer)?;
                let size = attribute.bytes;
                let end = offset.saturating_add(u64::from(size));
                if end > data.len() as u64 {
                    return Err(Error::BufferOverrun {
                        buffer: binding.buffer.raw(),
                        vertex,
                        location: attribute.location,
                        offset,
                        size: u64::from(size),
                        limit: data.len() as u64,
                    });
                }
                values.push(decode_attribute(
                    attribute.channels,
                    &data[offset as usize..end as usize],
                ));
            }
            rows.push(Row {
                index,
                vertex: Some(vertex),
                values,
                restart: false,
            });
        }
        Ok(Geometry {
            event: self.event,
            label: self.label.clone(),
            indexed: self.indexed,
            indirect: matches!(self.sequence, Sequence::Indirect(_)),
            draws: self.count(buffer)?,
            draw: draw.parameters(),
            instance,
            columns,
            rows,
            skipped: total.saturating_sub(count),
        })
    }

    fn count<'a>(
        &self,
        buffer: impl Fn(ObjectId) -> Result<&'a [u8], Error>,
    ) -> Result<u32, Error> {
        Ok(match &self.sequence {
            Sequence::Direct(_) => 1,
            Sequence::Multi(draws) => draws.len() as u32,
            Sequence::Indirect(indirect) => self.indirect_count(buffer, *indirect)?,
        })
    }

    fn draw<'a>(
        &self,
        buffer: impl Fn(ObjectId) -> Result<&'a [u8], Error>,
        sub: u32,
    ) -> Result<Draw, Error> {
        match &self.sequence {
            Sequence::Direct(draw) => {
                if sub != 0 {
                    return Err(Error::SubDrawOutOfRange {
                        event: self.event,
                        count: 1,
                    });
                }
                Ok(*draw)
            }
            Sequence::Multi(draws) => {
                draws
                    .get(sub as usize)
                    .copied()
                    .ok_or(Error::SubDrawOutOfRange {
                        event: self.event,
                        count: draws.len() as u32,
                    })
            }
            Sequence::Indirect(indirect) => {
                let count = self.indirect_count(&buffer, *indirect)?;
                if sub >= count {
                    return Err(Error::SubDrawOutOfRange {
                        event: self.event,
                        count,
                    });
                }
                let data = buffer(indirect.buffer)?;
                self.indirect_draw(data, *indirect, sub, count)
            }
        }
    }

    fn indirect_draw(
        &self,
        data: &[u8],
        indirect: IndirectPlan,
        sub: u32,
        count: u32,
    ) -> Result<Draw, Error> {
        let base = u64::from(sub)
            .checked_mul(indirect.stride)
            .and_then(|stride| indirect.offset.checked_add(stride))
            .ok_or(Error::IndirectAddress {
                event: self.event,
                draw: sub,
                offset: indirect.offset,
                stride: indirect.stride,
            })?;
        let fields = if indirect.indexed { 5 } else { 4 };
        let end = base.checked_add(fields * 4).ok_or(Error::IndirectAddress {
            event: self.event,
            draw: sub,
            offset: indirect.offset,
            stride: indirect.stride,
        })?;
        if end > data.len() as u64 {
            return Err(Error::SubDrawOutOfRange {
                event: self.event,
                count,
            });
        }
        let read = |offset: u64| -> u32 {
            let start = (base + offset) as usize;
            u32::from_le_bytes(data[start..start + 4].try_into().expect("four bytes"))
        };
        if indirect.indexed {
            Ok(Draw {
                vertex_count: 0,
                index_count: read(0),
                instance_count: read(4),
                first_vertex: 0,
                first_index: read(8),
                vertex_offset: read(12) as i32,
                first_instance: read(16),
                sub,
            })
        } else {
            Ok(Draw {
                vertex_count: read(0),
                index_count: 0,
                instance_count: read(4),
                first_vertex: read(8),
                first_index: 0,
                vertex_offset: 0,
                first_instance: read(12),
                sub,
            })
        }
    }
}

fn attribute_plan(attribute: &VertexAttribute) -> Result<AttributePlan, Error> {
    let unsupported = || Error::UnsupportedVertexFormat {
        location: attribute.location,
        format: attribute.format,
    };
    let format = PixelFormat::from_vulkan_raw(attribute.format).ok_or_else(unsupported)?;
    let channels = format
        .aspect_channels(ImageAspect::Color)
        .ok_or_else(unsupported)?;
    Ok(AttributePlan {
        location: attribute.location,
        binding: attribute.binding,
        offset: u64::from(attribute.offset),
        bytes: format.block().bytes,
        format,
        channels,
    })
}

fn component_count(channels: &[Channel]) -> u8 {
    channels
        .iter()
        .filter(|channel| !channel.role.is_padding())
        .count() as u8
}

fn decode_attribute(channels: &[Channel], pixel: &[u8]) -> [f64; 4] {
    let mut out = [0f64; 4];
    for channel in channels {
        let value = channel.value(pixel);
        for slot in channel.role.write_slots() {
            out[*slot] = value;
        }
    }
    out
}
