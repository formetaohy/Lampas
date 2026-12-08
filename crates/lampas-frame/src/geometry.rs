use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_model::vulkan::{DynamicState, Object, VertexAttribute};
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
        "event {event} issues {count} indirect draws; pass --sub with a value below {count} to choose one"
    )]
    IndirectIndex { event: u32, count: u32 },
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

#[derive(Clone, Debug)]
pub struct Geometry {
    pub event: u32,
    pub label: String,
    pub indexed: bool,
    pub index_count: u32,
    pub vertex_count: u32,
    pub instance_count: u32,
    pub instance: u32,
    pub sub: u32,
    pub columns: Vec<Column>,
    pub rows: Vec<Row>,
    pub skipped: u32,
}

#[derive(Clone, Copy, Debug)]
struct IndexPlan {
    buffer: ObjectId,
    offset: u64,
    size: u32,
    restart: u32,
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
    format: ScalarFormat,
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

pub struct Plan {
    event: u32,
    label: String,
    direct: Option<Draw>,
    indirect: Option<IndirectPlan>,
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
        let call = entry.draw.ok_or(Error::MissingDraw { event })?;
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
        let index = match (&call, &state.index_buffer) {
            (
                DrawCall::Indexed { .. }
                | DrawCall::Indirect { indexed: true, .. }
                | DrawCall::IndirectCount { indexed: true, .. },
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
                    restart,
                })
            }
            _ => None,
        };
        let (direct, indirect, indexed) = match call {
            DrawCall::Vertices {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => (
                Some(Draw {
                    vertex_count,
                    index_count: 0,
                    instance_count,
                    first_vertex,
                    first_index: 0,
                    vertex_offset: 0,
                    first_instance,
                    sub: 0,
                }),
                None,
                false,
            ),
            DrawCall::Indexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => (
                Some(Draw {
                    vertex_count: 0,
                    index_count,
                    instance_count,
                    first_vertex: 0,
                    first_index,
                    vertex_offset,
                    first_instance,
                    sub: 0,
                }),
                None,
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
                    None,
                    Some(IndirectPlan {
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
                    None,
                    Some(IndirectPlan {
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
            DrawCall::Multi { .. } => return Err(Error::UnsupportedDraw("multi draw")),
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
            direct,
            indirect,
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
                let start = index.offset + u64::from(draw.first_index) * u64::from(index.size);
                let size = u64::from(draw.index_count) * u64::from(index.size);
                let data = buffer(index.buffer)?;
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
                format: attribute.format.code,
                format_name: attribute.format.name,
                components: attribute.format.components,
            })
            .collect();
        let instance = draw.first_instance + selection.instance;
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
                let restart = self.index.is_some_and(|plan| index == plan.restart);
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
                let end = offset.saturating_add(u64::from(attribute.format.bytes));
                if end > data.len() as u64 {
                    return Err(Error::BufferOverrun {
                        buffer: binding.buffer.raw(),
                        vertex,
                        location: attribute.location,
                        offset,
                        size: u64::from(attribute.format.bytes),
                        limit: data.len() as u64,
                    });
                }
                values.push(
                    attribute
                        .format
                        .decode(&data[offset as usize..end as usize]),
                );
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
            index_count: draw.index_count,
            vertex_count: draw.vertex_count,
            instance_count: draw.instance_count,
            instance,
            sub: draw.sub,
            columns,
            rows,
            skipped: total.saturating_sub(count),
        })
    }

    fn draw<'a>(
        &self,
        buffer: impl Fn(ObjectId) -> Result<&'a [u8], Error>,
        sub: u32,
    ) -> Result<Draw, Error> {
        let Some(indirect) = self.indirect else {
            return Ok(self
                .direct
                .expect("lampas direct draws carry their parameters"));
        };
        let count = match indirect.count_buffer {
            Some((count_buffer, offset)) => {
                let data = buffer(count_buffer)?;
                let end = offset + 4;
                if end > data.len() as u64 {
                    return Err(Error::IndirectIndex {
                        event: self.event,
                        count: indirect.count,
                    });
                }
                u32::from_le_bytes(
                    data[offset as usize..end as usize]
                        .try_into()
                        .expect("four bytes"),
                )
                .min(indirect.count)
            }
            None => indirect.count,
        };
        if sub >= count {
            return Err(Error::IndirectIndex {
                event: self.event,
                count,
            });
        }
        let data = buffer(indirect.buffer)?;
        let base = indirect.offset + u64::from(sub) * indirect.stride;
        let fields = if indirect.indexed { 5 } else { 4 };
        let end = base + fields * 4;
        if end > data.len() as u64 {
            return Err(Error::IndirectIndex {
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
    let format = ScalarFormat::of(attribute.format).ok_or(Error::UnsupportedVertexFormat {
        location: attribute.location,
        format: attribute.format,
    })?;
    Ok(AttributePlan {
        location: attribute.location,
        binding: attribute.binding,
        offset: u64::from(attribute.offset),
        format,
    })
}

#[derive(Clone, Copy, Debug)]
struct ScalarFormat {
    code: u32,
    bytes: u32,
    components: u8,
    kind: Kind,
    layout: Layout,
    name: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Bytes,
    Packed10,
}

impl ScalarFormat {
    fn of(code: u32) -> Option<Self> {
        let (bytes, components, kind, name) = match code {
            9 => (1, 1, Kind::Unorm, "VK_FORMAT_R8_UNORM"),
            10 => (1, 1, Kind::Snorm, "VK_FORMAT_R8_SNORM"),
            11 => (1, 1, Kind::Uscaled, "VK_FORMAT_R8_USCALED"),
            12 => (1, 1, Kind::Sscaled, "VK_FORMAT_R8_SSCALED"),
            13 => (1, 1, Kind::Uint, "VK_FORMAT_R8_UINT"),
            14 => (1, 1, Kind::Sint, "VK_FORMAT_R8_SINT"),
            16 => (2, 2, Kind::Unorm, "VK_FORMAT_R8G8_UNORM"),
            17 => (2, 2, Kind::Snorm, "VK_FORMAT_R8G8_SNORM"),
            18 => (2, 2, Kind::Uscaled, "VK_FORMAT_R8G8_USCALED"),
            19 => (2, 2, Kind::Sscaled, "VK_FORMAT_R8G8_SSCALED"),
            20 => (2, 2, Kind::Uint, "VK_FORMAT_R8G8_UINT"),
            21 => (2, 2, Kind::Sint, "VK_FORMAT_R8G8_SINT"),
            23 => (3, 3, Kind::Unorm, "VK_FORMAT_R8G8B8_UNORM"),
            24 => (3, 3, Kind::Snorm, "VK_FORMAT_R8G8B8_SNORM"),
            25 => (3, 3, Kind::Uscaled, "VK_FORMAT_R8G8B8_USCALED"),
            26 => (3, 3, Kind::Sscaled, "VK_FORMAT_R8G8B8_SSCALED"),
            27 => (3, 3, Kind::Uint, "VK_FORMAT_R8G8B8_UINT"),
            28 => (3, 3, Kind::Sint, "VK_FORMAT_R8G8B8_SINT"),
            30 => (3, 3, Kind::Unorm, "VK_FORMAT_B8G8R8_UNORM"),
            31 => (3, 3, Kind::Snorm, "VK_FORMAT_B8G8R8_SNORM"),
            32 => (3, 3, Kind::Uscaled, "VK_FORMAT_B8G8R8_USCALED"),
            33 => (3, 3, Kind::Sscaled, "VK_FORMAT_B8G8R8_SSCALED"),
            34 => (3, 3, Kind::Uint, "VK_FORMAT_B8G8R8_UINT"),
            35 => (3, 3, Kind::Sint, "VK_FORMAT_B8G8R8_SINT"),
            37 => (4, 4, Kind::Unorm, "VK_FORMAT_R8G8B8A8_UNORM"),
            38 => (4, 4, Kind::Snorm, "VK_FORMAT_R8G8B8A8_SNORM"),
            39 => (4, 4, Kind::Uscaled, "VK_FORMAT_R8G8B8A8_USCALED"),
            40 => (4, 4, Kind::Sscaled, "VK_FORMAT_R8G8B8A8_SSCALED"),
            41 => (4, 4, Kind::Uint, "VK_FORMAT_R8G8B8A8_UINT"),
            42 => (4, 4, Kind::Sint, "VK_FORMAT_R8G8B8A8_SINT"),
            44 => (4, 4, Kind::Unorm, "VK_FORMAT_B8G8R8A8_UNORM"),
            45 => (4, 4, Kind::Snorm, "VK_FORMAT_B8G8R8A8_SNORM"),
            46 => (4, 4, Kind::Uscaled, "VK_FORMAT_B8G8R8A8_USCALED"),
            47 => (4, 4, Kind::Sscaled, "VK_FORMAT_B8G8R8A8_SSCALED"),
            48 => (4, 4, Kind::Uint, "VK_FORMAT_B8G8R8A8_UINT"),
            49 => (4, 4, Kind::Sint, "VK_FORMAT_B8G8R8A8_SINT"),
            51 => (4, 4, Kind::Unorm, "VK_FORMAT_A8B8G8R8_UNORM_PACK32"),
            52 => (4, 4, Kind::Snorm, "VK_FORMAT_A8B8G8R8_SNORM_PACK32"),
            53 => (4, 4, Kind::Uscaled, "VK_FORMAT_A8B8G8R8_USCALED_PACK32"),
            54 => (4, 4, Kind::Sscaled, "VK_FORMAT_A8B8G8R8_SSCALED_PACK32"),
            55 => (4, 4, Kind::Uint, "VK_FORMAT_A8B8G8R8_UINT_PACK32"),
            56 => (4, 4, Kind::Sint, "VK_FORMAT_A8B8G8R8_SINT_PACK32"),
            58 => (4, 4, Kind::Unorm, "VK_FORMAT_A2R10G10B10_UNORM_PACK32"),
            59 => (4, 4, Kind::Snorm, "VK_FORMAT_A2R10G10B10_SNORM_PACK32"),
            60 => (4, 4, Kind::Uscaled, "VK_FORMAT_A2R10G10B10_USCALED_PACK32"),
            61 => (4, 4, Kind::Sscaled, "VK_FORMAT_A2R10G10B10_SSCALED_PACK32"),
            62 => (4, 4, Kind::Uint, "VK_FORMAT_A2R10G10B10_UINT_PACK32"),
            63 => (4, 4, Kind::Sint, "VK_FORMAT_A2R10G10B10_SINT_PACK32"),
            64 => (4, 4, Kind::Unorm, "VK_FORMAT_A2B10G10R10_UNORM_PACK32"),
            65 => (4, 4, Kind::Snorm, "VK_FORMAT_A2B10G10R10_SNORM_PACK32"),
            66 => (4, 4, Kind::Uscaled, "VK_FORMAT_A2B10G10R10_USCALED_PACK32"),
            67 => (4, 4, Kind::Sscaled, "VK_FORMAT_A2B10G10R10_SSCALED_PACK32"),
            68 => (4, 4, Kind::Uint, "VK_FORMAT_A2B10G10R10_UINT_PACK32"),
            69 => (4, 4, Kind::Sint, "VK_FORMAT_A2B10G10R10_SINT_PACK32"),
            70 => (2, 1, Kind::Unorm, "VK_FORMAT_R16_UNORM"),
            71 => (2, 1, Kind::Snorm, "VK_FORMAT_R16_SNORM"),
            72 => (2, 1, Kind::Uscaled, "VK_FORMAT_R16_USCALED"),
            73 => (2, 1, Kind::Sscaled, "VK_FORMAT_R16_SSCALED"),
            74 => (2, 1, Kind::Uint, "VK_FORMAT_R16_UINT"),
            75 => (2, 1, Kind::Sint, "VK_FORMAT_R16_SINT"),
            76 => (2, 1, Kind::Float, "VK_FORMAT_R16_SFLOAT"),
            77 => (4, 2, Kind::Unorm, "VK_FORMAT_R16G16_UNORM"),
            78 => (4, 2, Kind::Snorm, "VK_FORMAT_R16G16_SNORM"),
            79 => (4, 2, Kind::Uscaled, "VK_FORMAT_R16G16_USCALED"),
            80 => (4, 2, Kind::Sscaled, "VK_FORMAT_R16G16_SSCALED"),
            81 => (4, 2, Kind::Uint, "VK_FORMAT_R16G16_UINT"),
            82 => (4, 2, Kind::Sint, "VK_FORMAT_R16G16_SINT"),
            83 => (4, 2, Kind::Float, "VK_FORMAT_R16G16_SFLOAT"),
            84 => (6, 3, Kind::Unorm, "VK_FORMAT_R16G16B16_UNORM"),
            85 => (6, 3, Kind::Snorm, "VK_FORMAT_R16G16B16_SNORM"),
            86 => (6, 3, Kind::Uscaled, "VK_FORMAT_R16G16B16_USCALED"),
            87 => (6, 3, Kind::Sscaled, "VK_FORMAT_R16G16B16_SSCALED"),
            88 => (6, 3, Kind::Uint, "VK_FORMAT_R16G16B16_UINT"),
            89 => (6, 3, Kind::Sint, "VK_FORMAT_R16G16B16_SINT"),
            90 => (6, 3, Kind::Float, "VK_FORMAT_R16G16B16_SFLOAT"),
            91 => (8, 4, Kind::Unorm, "VK_FORMAT_R16G16B16A16_UNORM"),
            92 => (8, 4, Kind::Snorm, "VK_FORMAT_R16G16B16A16_SNORM"),
            93 => (8, 4, Kind::Uscaled, "VK_FORMAT_R16G16B16A16_USCALED"),
            94 => (8, 4, Kind::Sscaled, "VK_FORMAT_R16G16B16A16_SSCALED"),
            95 => (8, 4, Kind::Uint, "VK_FORMAT_R16G16B16A16_UINT"),
            96 => (8, 4, Kind::Sint, "VK_FORMAT_R16G16B16A16_SINT"),
            97 => (8, 4, Kind::Float, "VK_FORMAT_R16G16B16A16_SFLOAT"),
            98 => (4, 1, Kind::Uint, "VK_FORMAT_R32_UINT"),
            99 => (4, 1, Kind::Sint, "VK_FORMAT_R32_SINT"),
            100 => (4, 1, Kind::Float, "VK_FORMAT_R32_SFLOAT"),
            101 => (8, 2, Kind::Uint, "VK_FORMAT_R32G32_UINT"),
            102 => (8, 2, Kind::Sint, "VK_FORMAT_R32G32_SINT"),
            103 => (8, 2, Kind::Float, "VK_FORMAT_R32G32_SFLOAT"),
            104 => (12, 3, Kind::Uint, "VK_FORMAT_R32G32B32_UINT"),
            105 => (12, 3, Kind::Sint, "VK_FORMAT_R32G32B32_SINT"),
            106 => (12, 3, Kind::Float, "VK_FORMAT_R32G32B32_SFLOAT"),
            107 => (16, 4, Kind::Uint, "VK_FORMAT_R32G32B32A32_UINT"),
            108 => (16, 4, Kind::Sint, "VK_FORMAT_R32G32B32A32_SINT"),
            109 => (16, 4, Kind::Float, "VK_FORMAT_R32G32B32A32_SFLOAT"),
            110 => (8, 1, Kind::Uint, "VK_FORMAT_R64_UINT"),
            111 => (8, 1, Kind::Sint, "VK_FORMAT_R64_SINT"),
            112 => (8, 1, Kind::Float, "VK_FORMAT_R64_SFLOAT"),
            113 => (16, 2, Kind::Uint, "VK_FORMAT_R64G64_UINT"),
            114 => (16, 2, Kind::Sint, "VK_FORMAT_R64G64_SINT"),
            115 => (16, 2, Kind::Float, "VK_FORMAT_R64G64_SFLOAT"),
            116 => (24, 3, Kind::Uint, "VK_FORMAT_R64G64B64_UINT"),
            117 => (24, 3, Kind::Sint, "VK_FORMAT_R64G64B64_SINT"),
            118 => (24, 3, Kind::Float, "VK_FORMAT_R64G64B64_SFLOAT"),
            119 => (32, 4, Kind::Uint, "VK_FORMAT_R64G64B64A64_UINT"),
            120 => (32, 4, Kind::Sint, "VK_FORMAT_R64G64B64A64_SINT"),
            121 => (32, 4, Kind::Float, "VK_FORMAT_R64G64B64A64_SFLOAT"),
            _ => return None,
        };
        let layout = match code {
            58..=69 => Layout::Packed10,
            _ => Layout::Bytes,
        };
        Some(Self {
            code,
            bytes,
            components,
            kind,
            layout,
            name,
        })
    }

    fn decode(self, bytes: &[u8]) -> [f64; 4] {
        let mut out = [0.0; 4];
        match self.layout {
            Layout::Bytes => {
                let width = self.bytes / u32::from(self.components.max(1));
                for (component, slot) in out.iter_mut().take(self.components as usize).enumerate() {
                    let offset = component * width as usize;
                    let slice = &bytes[offset..offset + width as usize];
                    let raw = match width {
                        1 => u64::from(slice[0]),
                        2 => u64::from(u16::from_le_bytes(slice.try_into().expect("two bytes"))),
                        4 => u64::from(u32::from_le_bytes(slice.try_into().expect("four bytes"))),
                        8 => u64::from_le_bytes(slice.try_into().expect("eight bytes")),
                        _ => 0,
                    };
                    *slot = match (self.kind, width) {
                        (Kind::Float, 2) => f64::from(f16(slice.try_into().expect("two bytes"))),
                        (Kind::Float, 4) => {
                            f64::from(f32::from_le_bytes(slice.try_into().expect("four bytes")))
                        }
                        (Kind::Float, 8) => {
                            f64::from_le_bytes(slice.try_into().expect("eight bytes"))
                        }
                        (Kind::Float, _) => 0.0,
                        (kind, width) => convert(kind, raw, width * 8),
                    };
                }
                if matches!(self.code, 30..=35 | 44..=49) {
                    out.swap(0, 2);
                }
            }
            Layout::Packed10 => {
                let raw = u32::from_le_bytes(bytes.try_into().expect("four bytes"));
                let mut components = [
                    raw & 0x3ff,
                    (raw >> 10) & 0x3ff,
                    (raw >> 20) & 0x3ff,
                    (raw >> 30) & 0x3,
                ];
                if (64..=69).contains(&self.code) {
                    components.swap(0, 2);
                }
                for (component, slot) in components.iter().enumerate() {
                    let bits = if component == 3 { 2 } else { 10 };
                    out[component] = convert(self.kind, u64::from(*slot), bits);
                }
            }
        }
        out
    }
}

fn convert(kind: Kind, raw: u64, bits: u32) -> f64 {
    match kind {
        Kind::Unorm => raw as f64 / ((1u64 << bits) as f64 - 1.0),
        Kind::Snorm => {
            let value = sign_extend(raw, bits) as f64;
            (value / ((1u64 << (bits - 1)) as f64 - 1.0)).max(-1.0)
        }
        Kind::Uscaled | Kind::Uint => raw as f64,
        Kind::Sscaled | Kind::Sint => sign_extend(raw, bits) as f64,
        Kind::Float => raw as f64,
    }
}

fn sign_extend(raw: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((raw << shift) as i64) >> shift
}

fn f16(bytes: [u8; 2]) -> f32 {
    let raw = u16::from_le_bytes(bytes);
    let sign = if raw & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = ((raw >> 10) & 0x1f) as i32;
    let mantissa = u32::from(raw & 0x3ff);
    let value = if exponent == 0 {
        mantissa as f32 * 2f32.powi(-24)
    } else if exponent == 0x1f {
        if mantissa == 0 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mantissa as f32 / 1024.0) * 2f32.powi(exponent - 15)
    };
    sign * value
}
