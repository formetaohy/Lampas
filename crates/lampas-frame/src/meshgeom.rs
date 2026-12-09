use lampas_shader::interface::{ScalarKind, ScalarType};
use lampas_shader::meshout::{LeafKind, MeshOutput, OutputLeaf, OutputSlot, TaskOutput};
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
    #[error("event {0} is not a mesh task draw")]
    NotMesh(u32),
    #[error("event {0} uses VK_NV_mesh_shader, which geometry cannot decode")]
    NvMesh(u32),
    #[error(
        "event {event} issues {count} draw(s); pass --sub with a value below {count} to choose one"
    )]
    SubDrawOutOfRange { event: u32, count: u32 },
    #[error("the mesh extraction output ended before meshlet {meshlet} completed")]
    Truncated { meshlet: u64 },
}

#[derive(Clone, Debug)]
pub struct MeshColumn {
    pub name: String,
    pub location: Option<u32>,
    pub built_in: Option<String>,
    pub components: u8,
}

#[derive(Clone, Debug)]
pub struct MeshVertex {
    pub vertex: u32,
    pub values: Vec<[f64; 4]>,
}

#[derive(Clone, Debug)]
pub struct MeshPrimitive {
    pub primitive: u32,
    pub indices: Vec<u32>,
    pub values: Vec<[f64; 4]>,
    pub culled: bool,
}

#[derive(Clone, Debug)]
pub struct Meshlet {
    pub meshlet: u64,
    pub vertex_count: u32,
    pub primitive_count: u32,
    pub vertices: Vec<MeshVertex>,
    pub primitives: Vec<MeshPrimitive>,
}

#[derive(Clone, Debug)]
pub struct MeshGeometry {
    pub event: u32,
    pub meshlets: Vec<Meshlet>,
    pub vertex_columns: Vec<MeshColumn>,
    pub primitive_columns: Vec<MeshColumn>,
}

#[derive(Clone, Copy, Debug)]
pub enum MeshShape {
    Direct { groups: [u32; 3] },
    Indirect,
    IndirectCount,
}

impl MeshShape {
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
        let _ = capture;
        match call {
            DrawCall::MeshTasks { group_count } => Ok(MeshShape::Direct {
                groups: group_count,
            }),
            DrawCall::MeshTasksNv { .. } => Err(Error::NvMesh(event)),
            DrawCall::MeshTasksIndirect { .. } => Ok(MeshShape::Indirect),
            DrawCall::MeshTasksIndirectCount { .. } => Ok(MeshShape::IndirectCount),
            _ => Err(Error::NotMesh(event)),
        }
    }
}

pub fn decode_mesh(
    output: &MeshOutput,
    bytes: &[u8],
    meshlets: u64,
) -> Result<MeshGeometry, Error> {
    let mut decoded = Vec::new();
    for meshlet in 0..meshlets {
        decoded.push(decode_meshlet(output, bytes, meshlet)?);
    }
    let vertex_columns = output.vertex_slot.iter().map(column_of).collect::<Vec<_>>();
    let primitive_columns = output
        .primitive_slot
        .iter()
        .map(column_of)
        .collect::<Vec<_>>();
    Ok(MeshGeometry {
        event: 0,
        meshlets: decoded,
        vertex_columns,
        primitive_columns,
    })
}

fn column_of(slot: &OutputSlot) -> MeshColumn {
    let leaf = slot.leaf.first();
    MeshColumn {
        name: slot.name.clone(),
        location: slot.location,
        built_in: slot.built_in.map(|built_in| format!("{built_in:?}")),
        components: leaf
            .map(|leaf| match leaf.kind {
                LeafKind::Scalar(_) => 1,
                LeafKind::Vector { count, .. } => count.min(4) as u8,
            })
            .unwrap_or(0),
    }
}

fn decode_meshlet(output: &MeshOutput, bytes: &[u8], meshlet: u64) -> Result<Meshlet, Error> {
    let base = output.meshlet_offset(meshlet) as usize;
    let stride = output.meshlet_stride as usize;
    let end = base.saturating_add(stride);
    if end > bytes.len() {
        return Err(Error::Truncated { meshlet });
    }
    let data = &bytes[base..end];
    let counts = read_u32s(data, output.counts_offset as usize, 2);
    let (vertex_count, primitive_count) = (counts[0], counts[1]);
    let mut vertices = Vec::new();
    for vertex in 0..vertex_count.min(output.max_vertices) {
        let mut values = Vec::new();
        for slot in &output.vertex_slot {
            values.push(read_slot(slot, data, vertex));
        }
        vertices.push(MeshVertex { vertex, values });
    }
    let mut primitives = Vec::new();
    for primitive in 0..primitive_count.min(output.max_primitives) {
        let indices = output.index_slot.as_ref().map(|slot| {
            (0..output.indices_per_primitive)
                .map(|corner| read_index_corner(slot, primitive, corner, data))
                .collect::<Vec<u32>>()
        });
        let mut values = Vec::new();
        for slot in &output.primitive_slot {
            values.push(read_slot(slot, data, primitive));
        }
        let culled = output.primitive_slot.iter().any(|slot| {
            matches!(
                slot.built_in,
                Some(lampas_shader::interface::MeshBuiltIn::CullPrimitive)
            ) && read_slot(slot, data, primitive)[0] != 0.0
        });
        primitives.push(MeshPrimitive {
            primitive,
            indices: indices.unwrap_or_default(),
            values,
            culled,
        });
    }
    Ok(Meshlet {
        meshlet,
        vertex_count,
        primitive_count,
        vertices,
        primitives,
    })
}

fn read_u32s(data: &[u8], offset: usize, count: usize) -> Vec<u32> {
    (0..count)
        .map(|index| {
            let start = offset + index * 4;
            data.get(start..start + 4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("four bytes")))
                .unwrap_or(0)
        })
        .collect()
}

fn read_slot(slot: &OutputSlot, data: &[u8], element: u32) -> [f64; 4] {
    let mut out = [0f64; 4];
    for leaf in slot.leaf.iter().take(1) {
        let base = slot.offset as usize + element as usize * slot.stride as usize;
        let bytes = match leaf.kind {
            LeafKind::Scalar(scalar) => read_scalar(data, base + leaf.offset as usize, scalar),
            LeafKind::Vector { scalar, count } => {
                let mut channels = [0f64; 4];
                for component in 0..count.min(4) {
                    channels[component as usize] = read_scalar(
                        data,
                        base + leaf.offset as usize + component as usize * scalar.size() as usize,
                        scalar,
                    );
                }
                return channels;
            }
        };
        out[0] = bytes;
    }
    out
}

fn read_index_corner(slot: &OutputSlot, primitive: u32, corner: u32, data: &[u8]) -> u32 {
    let Some(leaf) = slot.leaf.first() else {
        return 0;
    };
    let scalar = leaf.kind.scalar();
    let (component, leaf_scalar) = match leaf.kind {
        LeafKind::Scalar(scalar) => (0, scalar),
        LeafKind::Vector { scalar, .. } => (corner, scalar),
    };
    let _ = scalar;
    let base = slot.offset as usize
        + primitive as usize * slot.stride as usize
        + leaf.offset as usize
        + component as usize * leaf_scalar.size() as usize;
    read_scalar(data, base, leaf_scalar) as u32
}

fn read_scalar(data: &[u8], offset: usize, scalar: ScalarType) -> f64 {
    let size = scalar.size() as usize;
    let bytes = match data.get(offset..offset + size) {
        Some(bytes) => bytes,
        None => return 0.0,
    };
    match (scalar.kind, scalar.width) {
        (ScalarKind::Float, 32) => {
            f64::from(f32::from_le_bytes(bytes.try_into().expect("four bytes")))
        }
        (ScalarKind::Float, 64) => f64::from_le_bytes(bytes.try_into().expect("eight bytes")),
        (ScalarKind::Float, 16) => f64::from(f16(bytes)),
        (ScalarKind::SignedInt, 8) => f64::from(bytes[0] as i8),
        (ScalarKind::SignedInt, 16) => {
            f64::from(i16::from_le_bytes(bytes.try_into().expect("two bytes")))
        }
        (ScalarKind::SignedInt, 32) => {
            f64::from(i32::from_le_bytes(bytes.try_into().expect("four bytes")))
        }
        (ScalarKind::SignedInt, 64) => {
            i64::from_le_bytes(bytes.try_into().expect("eight bytes")) as f64
        }
        (ScalarKind::UnsignedInt, 8) => f64::from(bytes[0]),
        (ScalarKind::UnsignedInt, 16) => {
            f64::from(u16::from_le_bytes(bytes.try_into().expect("two bytes")))
        }
        (ScalarKind::UnsignedInt, 32) => {
            f64::from(u32::from_le_bytes(bytes.try_into().expect("four bytes")))
        }
        (ScalarKind::UnsignedInt, 64) => {
            u64::from_le_bytes(bytes.try_into().expect("eight bytes")) as f64
        }
        (ScalarKind::Bool, _) => f64::from(u32::from_le_bytes(
            bytes[..4].try_into().expect("four bytes"),
        )),
        _ => 0.0,
    }
}

fn f16(bytes: &[u8]) -> f32 {
    let bits = u16::from_le_bytes(bytes[..2].try_into().expect("two bytes"));
    let sign = f32::from((bits >> 15) & 1) * -2.0 + 1.0;
    let exponent = (bits >> 10) & 0x1f;
    let mantissa = bits & 0x3ff;
    match exponent {
        0 => sign * (mantissa as f32) * 2f32.powi(-24),
        0x1f => {
            if mantissa == 0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        exponent => sign * (1.0 + mantissa as f32 / 1024.0) * 2f32.powi(exponent as i32 - 15),
    }
}

pub fn decode_payload(output: &TaskOutput, bytes: &[u8], slot: u64) -> Vec<[f64; 4]> {
    let base = output.slot_offset(slot) as usize + output.payload_offset as usize;
    output
        .payload_leaf
        .iter()
        .map(|leaf| payload_leaf_values(leaf, bytes, base))
        .collect()
}

fn payload_leaf_values(leaf: &OutputLeaf, bytes: &[u8], base: usize) -> [f64; 4] {
    let offset = base + leaf.offset as usize;
    match leaf.kind {
        LeafKind::Scalar(scalar) => [read_scalar(bytes, offset, scalar), 0.0, 0.0, 0.0],
        LeafKind::Vector { scalar, count } => {
            let mut out = [0f64; 4];
            for component in 0..count.min(4) {
                out[component as usize] = read_scalar(
                    bytes,
                    offset + component as usize * scalar.size() as usize,
                    scalar,
                );
            }
            out
        }
    }
}
