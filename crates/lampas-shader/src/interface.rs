use std::collections::HashMap;

use rspirv::dr::Operand;
use rspirv::spirv::{BuiltIn, Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};

use crate::error::{Error, Result};
use crate::rewrite::{ConstantIndex, DecorationIndex, TypeIndex, TypeNode, literal32, load_module};

const MAX_TYPE_DEPTH: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Topology {
    Point,
    Line,
    Triangle,
}

impl Topology {
    pub fn indices_per_primitive(self) -> u32 {
        match self {
            Topology::Point => 1,
            Topology::Line => 2,
            Topology::Triangle => 3,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScalarKind {
    Float,
    SignedInt,
    UnsignedInt,
    Bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ScalarType {
    pub kind: ScalarKind,
    pub width: u32,
}

impl ScalarType {
    pub fn size(self) -> u32 {
        if self.kind == ScalarKind::Bool {
            return 4;
        }
        self.width / 8
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum TypeShape {
    Scalar(ScalarType),
    Vector {
        scalar: ScalarType,
        count: u32,
    },
    Matrix {
        scalar: ScalarType,
        column_count: u32,
        row_count: u32,
        column_stride: u32,
    },
    Array {
        element: Box<TypeShape>,
        length: u32,
        stride: u32,
    },
    Struct {
        member: Vec<StructMember>,
        size: u32,
    },
}

#[derive(Clone, PartialEq, Debug)]
pub struct StructMember {
    pub shape: TypeShape,
    pub offset: u32,
    pub built_in: Option<MeshBuiltIn>,
    pub per_primitive: bool,
}

impl TypeShape {
    pub fn align(&self) -> u32 {
        match self {
            TypeShape::Scalar(scalar) => scalar.size(),
            TypeShape::Vector { scalar, .. } => scalar.size(),
            TypeShape::Matrix { scalar, .. } => scalar.size(),
            TypeShape::Array { element, .. } => element.align(),
            TypeShape::Struct { member, .. } => member
                .iter()
                .map(|entry| entry.shape.align())
                .max()
                .unwrap_or(1),
        }
    }

    pub fn size(&self) -> u32 {
        match self {
            TypeShape::Scalar(scalar) => scalar.size(),
            TypeShape::Vector { scalar, count } => scalar.size() * count,
            TypeShape::Matrix {
                column_stride,
                column_count,
                ..
            } => column_stride * column_count,
            TypeShape::Array {
                element,
                length,
                stride,
            } => {
                if *length == 0 {
                    0
                } else {
                    stride * (length - 1) + element.size()
                }
            }
            TypeShape::Struct { size, .. } => *size,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MeshBuiltIn {
    Position,
    PointSize,
    ClipDistance,
    CullDistance,
    PrimitiveId,
    Layer,
    ViewportIndex,
    CullPrimitive,
    PrimitivePointIndices,
    PrimitiveLineIndices,
    PrimitiveTriangleIndices,
    PrimitiveShadingRate,
    Other(u32),
}

impl MeshBuiltIn {
    fn from_spirv(built_in: BuiltIn) -> Self {
        match built_in {
            BuiltIn::Position => MeshBuiltIn::Position,
            BuiltIn::PointSize => MeshBuiltIn::PointSize,
            BuiltIn::ClipDistance => MeshBuiltIn::ClipDistance,
            BuiltIn::CullDistance => MeshBuiltIn::CullDistance,
            BuiltIn::PrimitiveId => MeshBuiltIn::PrimitiveId,
            BuiltIn::Layer => MeshBuiltIn::Layer,
            BuiltIn::ViewportIndex => MeshBuiltIn::ViewportIndex,
            BuiltIn::CullPrimitiveEXT => MeshBuiltIn::CullPrimitive,
            BuiltIn::PrimitivePointIndicesEXT => MeshBuiltIn::PrimitivePointIndices,
            BuiltIn::PrimitiveLineIndicesEXT => MeshBuiltIn::PrimitiveLineIndices,
            BuiltIn::PrimitiveTriangleIndicesEXT => MeshBuiltIn::PrimitiveTriangleIndices,
            BuiltIn::PrimitiveShadingRateKHR => MeshBuiltIn::PrimitiveShadingRate,
            other => MeshBuiltIn::Other(other as u32),
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct OutputVariable {
    pub id: u32,
    pub name: String,
    pub location: Option<u32>,
    pub component: Option<u32>,
    pub built_in: Option<MeshBuiltIn>,
    pub flat: bool,
    pub per_primitive: bool,
    pub element: TypeShape,
    pub element_type: u32,
    pub array_type: u32,
    pub array_length: u32,
    pub element_stride: u32,
}

impl OutputVariable {
    pub fn indices(&self) -> bool {
        matches!(
            self.built_in,
            Some(
                MeshBuiltIn::PrimitivePointIndices
                    | MeshBuiltIn::PrimitiveLineIndices
                    | MeshBuiltIn::PrimitiveTriangleIndices
            )
        )
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct PayloadShape {
    pub variable: u32,
    pub type_id: u32,
    pub shape: TypeShape,
}

#[derive(Clone, PartialEq, Debug)]
pub struct MeshInterface {
    pub task: bool,
    pub topology: Option<Topology>,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub local_size: [u32; 3],
    pub output: Vec<OutputVariable>,
    pub payload: Option<PayloadShape>,
}

pub struct SpecOverride {
    pub values: HashMap<u32, u32>,
}

impl SpecOverride {
    pub fn none() -> Self {
        Self {
            values: HashMap::new(),
        }
    }

    pub fn of(pairs: &[(u32, u32)]) -> Self {
        Self {
            values: pairs.iter().copied().collect(),
        }
    }
}

struct ShapeSolver<'a> {
    types: &'a TypeIndex,
    decorations: &'a DecorationIndex,
    constants: &'a ConstantIndex,
    depth: u32,
}

impl<'a> ShapeSolver<'a> {
    fn evaluate_length(&self, constant: u32) -> Option<u32> {
        self.constants.u32(constant)
    }

    fn shape(&mut self, type_id: u32) -> Result<TypeShape> {
        self.depth += 1;
        if self.depth > MAX_TYPE_DEPTH {
            return Err(Error::TypeNestingLimit {
                limit: MAX_TYPE_DEPTH,
            });
        }
        let result = self.shape_of(type_id);
        self.depth -= 1;
        result
    }

    fn scalar_of(&self, type_id: u32) -> Result<ScalarType> {
        match self.types.node(type_id) {
            Some(TypeNode::Int { width, signed }) if matches!(*width, 8 | 16 | 32 | 64) => {
                Ok(ScalarType {
                    kind: if *signed {
                        ScalarKind::SignedInt
                    } else {
                        ScalarKind::UnsignedInt
                    },
                    width: *width,
                })
            }
            Some(TypeNode::Float { width }) if matches!(*width, 16 | 32 | 64) => Ok(ScalarType {
                kind: ScalarKind::Float,
                width: *width,
            }),
            Some(TypeNode::Bool) => Ok(ScalarType {
                kind: ScalarKind::Bool,
                width: 1,
            }),
            _ => Err(Error::UnmirrorableType { type_id }),
        }
    }

    fn shape_of(&mut self, type_id: u32) -> Result<TypeShape> {
        match self.types.node(type_id).cloned() {
            Some(TypeNode::Int { .. }) | Some(TypeNode::Float { .. }) | Some(TypeNode::Bool) => {
                Ok(TypeShape::Scalar(self.scalar_of(type_id)?))
            }
            Some(TypeNode::Vector { component, count }) if (2..=4).contains(&count) => {
                Ok(TypeShape::Vector {
                    scalar: self.scalar_of(component)?,
                    count,
                })
            }
            Some(TypeNode::Matrix { column, count }) if (2..=4).contains(&count) => {
                let column_shape = self.shape(column)?;
                let TypeShape::Vector {
                    scalar,
                    count: rows,
                } = column_shape
                else {
                    return Err(Error::UnmirrorableType { type_id });
                };
                let column_size = scalar
                    .size()
                    .checked_mul(rows)
                    .ok_or(Error::LayoutOverflow)?;
                let column_stride =
                    round_up(column_size, scalar.size()).ok_or(Error::LayoutOverflow)?;
                column_stride
                    .checked_mul(count)
                    .ok_or(Error::LayoutOverflow)?;
                Ok(TypeShape::Matrix {
                    scalar,
                    column_count: count,
                    row_count: rows,
                    column_stride,
                })
            }
            Some(TypeNode::Array { element, length }) => {
                let length = self
                    .evaluate_length(length)
                    .ok_or(Error::UnknownArrayLength { length })?;
                let element_shape = self.shape(element)?;
                let stride = round_up(element_shape.size(), element_shape.align())
                    .ok_or(Error::LayoutOverflow)?;
                if length > 0 {
                    stride
                        .checked_mul(length - 1)
                        .and_then(|total| total.checked_add(element_shape.size()))
                        .ok_or(Error::LayoutOverflow)?;
                }
                Ok(TypeShape::Array {
                    element: Box::new(element_shape),
                    length,
                    stride,
                })
            }
            Some(TypeNode::RuntimeArray { .. }) => Err(Error::RuntimeArray { type_id }),
            Some(TypeNode::Struct { members }) => {
                let mut entries = Vec::with_capacity(members.len());
                let mut end = 0u32;
                for (index, member_type) in members.iter().enumerate() {
                    let shape = self.shape(*member_type)?;
                    let offset = round_up(end, shape.align()).ok_or(Error::LayoutOverflow)?;
                    let built_in = self
                        .decorations
                        .member_built_in(type_id, index as u32)
                        .map(MeshBuiltIn::from_spirv);
                    let per_primitive = self.decorations.member_has(
                        type_id,
                        index as u32,
                        Decoration::PerPrimitiveEXT,
                    );
                    end = offset
                        .max(end)
                        .checked_add(shape.size())
                        .ok_or(Error::LayoutOverflow)?;
                    entries.push(StructMember {
                        shape,
                        offset,
                        built_in,
                        per_primitive,
                    });
                }
                let align = entries
                    .iter()
                    .map(|entry| entry.shape.align())
                    .max()
                    .unwrap_or(1);
                Ok(TypeShape::Struct {
                    member: entries,
                    size: round_up(end, align).ok_or(Error::LayoutOverflow)?,
                })
            }
            _ => Err(Error::UnmirrorableType { type_id }),
        }
    }
}

fn round_up(value: u32, alignment: u32) -> Option<u32> {
    if alignment == 0 {
        return Some(value);
    }
    value.div_ceil(alignment).checked_mul(alignment)
}

struct VariableRecord {
    id: u32,
    pointee: u32,
    name: String,
}

fn collect_output_variables(module: &rspirv::dr::Module, types: &TypeIndex) -> Vec<VariableRecord> {
    let mut names = HashMap::new();
    for instruction in &module.debug_names {
        if instruction.class.opcode != Op::Name {
            continue;
        }
        if let [Operand::IdRef(target), Operand::LiteralString(name)] =
            instruction.operands.as_slice()
        {
            names.insert(*target, name.clone());
        }
    }
    let mut variables = Vec::new();
    for instruction in &module.types_global_values {
        if instruction.class.opcode != Op::Variable {
            continue;
        }
        let (Some(result_type), Some(result_id)) = (instruction.result_type, instruction.result_id)
        else {
            continue;
        };
        if !matches!(
            instruction.operands.first(),
            Some(Operand::StorageClass(StorageClass::Output))
        ) {
            continue;
        }
        let Some(pointee) = types.pointee(result_type) else {
            continue;
        };
        variables.push(VariableRecord {
            id: result_id,
            pointee,
            name: names.get(&result_id).cloned().unwrap_or_default(),
        });
    }
    variables.sort_by_key(|variable| variable.id);
    variables
}

fn execution_mode_literals(
    module: &rspirv::dr::Module,
    entry: u32,
    mode: ExecutionMode,
) -> Option<Vec<u32>> {
    module.execution_modes.iter().find_map(|instruction| {
        let [
            Operand::IdRef(entry_point),
            Operand::ExecutionMode(execution_mode),
            parameters @ ..,
        ] = instruction.operands.as_slice()
        else {
            return None;
        };
        if *entry_point != entry || *execution_mode != mode {
            return None;
        }
        Some(parameters.iter().filter_map(literal32).collect())
    })
}

fn collect_local_size(
    module: &rspirv::dr::Module,
    entry: u32,
    constants: &ConstantIndex,
) -> [u32; 3] {
    for instruction in &module.execution_modes {
        match instruction.operands.as_slice() {
            [
                Operand::IdRef(entry_point),
                Operand::ExecutionMode(ExecutionMode::LocalSize),
                rest @ ..,
            ] if *entry_point == entry => {
                let literals: Vec<u32> = rest.iter().filter_map(literal32).collect();
                if literals.len() == 3 {
                    return [literals[0], literals[1], literals[2]];
                }
            }
            [
                Operand::IdRef(entry_point),
                Operand::ExecutionMode(ExecutionMode::LocalSizeId),
                rest @ ..,
            ] if *entry_point == entry => {
                let ids: Vec<u32> = rest.iter().filter_map(crate::rewrite::id_ref).collect();
                if ids.len() == 3
                    && let (Some(x), Some(y), Some(z)) = (
                        constants.u32(ids[0]),
                        constants.u32(ids[1]),
                        constants.u32(ids[2]),
                    )
                {
                    return [x, y, z];
                }
            }
            _ => {}
        }
    }
    [0, 0, 0]
}

impl MeshInterface {
    pub fn analyze(words: &[u32], overrides: &SpecOverride) -> Result<Self> {
        let module = load_module(words)?;
        let types = TypeIndex::collect(&module);
        let decorations = DecorationIndex::collect(&module);
        let mut constants = ConstantIndex::collect(&module, &decorations);
        for (spec_id, value) in &overrides.values {
            if let Some(constant) = constants.spec_ids.get(spec_id) {
                constants.u32_values.insert(*constant, *value);
            }
        }
        let mut mesh_entry = None;
        let mut task_entry = None;
        for instruction in &module.entry_points {
            if let [Operand::ExecutionModel(model), Operand::IdRef(entry), ..] =
                instruction.operands.as_slice()
            {
                match model {
                    ExecutionModel::MeshEXT => mesh_entry = Some(*entry),
                    ExecutionModel::TaskEXT => task_entry = Some(*entry),
                    _ => {}
                }
            }
        }
        let task = mesh_entry.is_none();
        let entry = mesh_entry.or(task_entry).ok_or(Error::NoStageEntry {
            stage: "mesh or task",
        })?;
        let mut solver = ShapeSolver {
            types: &types,
            decorations: &decorations,
            constants: &constants,
            depth: 0,
        };
        let mut output = Vec::new();
        for variable in collect_output_variables(&module, &types) {
            let shape = solver.shape(variable.pointee)?;
            let TypeShape::Array {
                element,
                length,
                stride,
            } = shape
            else {
                return Err(Error::OutputNotArray {
                    variable: variable.id,
                    type_id: variable.pointee,
                });
            };
            let mut per_primitive = decorations.has(variable.id, Decoration::PerPrimitiveEXT);
            if let TypeShape::Struct { member, .. } = element.as_ref()
                && member.iter().any(|entry| entry.per_primitive)
            {
                per_primitive = true;
            }
            let element_type = match types.node(variable.pointee) {
                Some(TypeNode::Array { element, .. }) => *element,
                _ => variable.pointee,
            };
            output.push(OutputVariable {
                id: variable.id,
                name: variable.name.clone(),
                location: decorations.lit(variable.id, Decoration::Location),
                component: decorations.lit(variable.id, Decoration::Component),
                built_in: decorations
                    .built_in(variable.id)
                    .map(MeshBuiltIn::from_spirv),
                flat: decorations.has(variable.id, Decoration::Flat),
                per_primitive,
                element: (*element).clone(),
                element_type,
                array_type: variable.pointee,
                array_length: length,
                element_stride: stride,
            });
        }
        let (topology, max_vertices, max_primitives) = if task {
            (None, 0, 0)
        } else {
            let topology =
                if execution_mode_literals(&module, entry, ExecutionMode::OutputTrianglesEXT)
                    .is_some()
                {
                    Some(Topology::Triangle)
                } else if execution_mode_literals(&module, entry, ExecutionMode::OutputLinesEXT)
                    .is_some()
                {
                    Some(Topology::Line)
                } else if execution_mode_literals(&module, entry, ExecutionMode::OutputPoints)
                    .is_some()
                {
                    Some(Topology::Point)
                } else {
                    None
                }
                .ok_or(Error::NoExecutionMode {
                    mode: "OutputTrianglesEXT/OutputLinesEXT/OutputPoints",
                })?;
            let max_vertices =
                execution_mode_literals(&module, entry, ExecutionMode::OutputVertices)
                    .and_then(|literals| literals.first().copied())
                    .ok_or(Error::NoExecutionMode {
                        mode: "OutputVertices",
                    })?;
            let max_primitives =
                execution_mode_literals(&module, entry, ExecutionMode::OutputPrimitivesEXT)
                    .and_then(|literals| literals.first().copied())
                    .ok_or(Error::NoExecutionMode {
                        mode: "OutputPrimitivesEXT",
                    })?;
            (Some(topology), max_vertices, max_primitives)
        };
        let payload = collect_payload(&module, &types, entry);
        let payload = match payload {
            Some((variable, pointee)) => Some(PayloadShape {
                variable,
                type_id: pointee,
                shape: solver.shape(pointee)?,
            }),
            None => None,
        };
        Ok(MeshInterface {
            task,
            topology,
            max_vertices,
            max_primitives,
            local_size: collect_local_size(&module, entry, &constants),
            output,
            payload,
        })
    }
}

fn collect_payload(
    module: &rspirv::dr::Module,
    types: &TypeIndex,
    entry: u32,
) -> Option<(u32, u32)> {
    let interface = module.entry_points.iter().find_map(|instruction| {
        let [
            Operand::ExecutionModel(_),
            Operand::IdRef(entry_point),
            Operand::LiteralString(_),
            rest @ ..,
        ] = instruction.operands.as_slice()
        else {
            return None;
        };
        if *entry_point != entry {
            return None;
        }
        Some(rest.to_vec())
    })?;
    for operand in &interface {
        let Some(variable) = literal_or_id(operand) else {
            continue;
        };
        for instruction in &module.types_global_values {
            if instruction.class.opcode != Op::Variable {
                continue;
            }
            if instruction.result_id != Some(variable) {
                continue;
            }
            if !matches!(
                instruction.operands.first(),
                Some(Operand::StorageClass(StorageClass::TaskPayloadWorkgroupEXT))
            ) {
                continue;
            }
            let pointee = instruction.result_type.and_then(|ty| types.pointee(ty))?;
            return Some((variable, pointee));
        }
    }
    None
}

fn literal_or_id(operand: &Operand) -> Option<u32> {
    crate::rewrite::id_ref(operand)
}
