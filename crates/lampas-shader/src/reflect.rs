use std::collections::{HashMap, HashSet};

use rspirv::binary::Disassemble;
use rspirv::dr::Module;
use rspirv::spirv::{Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};

use crate::binding::{Binding, BindingKind};
use crate::error::{Error, Result};
use crate::rewrite::{ConstantIndex, DecorationIndex, TypeIndex, TypeNode, id_ref, load_module};

const MAX_TYPE_DEPTH: u32 = 16;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShaderStage {
    Vertex,
    Fragment,
    Compute,
    Geometry,
    Task,
    Mesh,
    TessellationControl,
    TessellationEvaluation,
    RayGeneration,
    Intersection,
    AnyHit,
    ClosestHit,
    Miss,
    Callable,
}

impl ShaderStage {
    pub fn name(self) -> &'static str {
        match self {
            ShaderStage::Vertex => "vertex",
            ShaderStage::Fragment => "fragment",
            ShaderStage::Compute => "compute",
            ShaderStage::Geometry => "geometry",
            ShaderStage::Task => "task",
            ShaderStage::Mesh => "mesh",
            ShaderStage::TessellationControl => "tessellation control",
            ShaderStage::TessellationEvaluation => "tessellation evaluation",
            ShaderStage::RayGeneration => "ray generation",
            ShaderStage::Intersection => "intersection",
            ShaderStage::AnyHit => "any hit",
            ShaderStage::ClosestHit => "closest hit",
            ShaderStage::Miss => "miss",
            ShaderStage::Callable => "callable",
        }
    }

    pub const fn vulkan_flag(self) -> u32 {
        match self {
            ShaderStage::Vertex => 0x1,
            ShaderStage::TessellationControl => 0x2,
            ShaderStage::TessellationEvaluation => 0x4,
            ShaderStage::Geometry => 0x8,
            ShaderStage::Fragment => 0x10,
            ShaderStage::Compute => 0x20,
            ShaderStage::Task => 0x40,
            ShaderStage::Mesh => 0x80,
            ShaderStage::RayGeneration => 0x100,
            ShaderStage::AnyHit => 0x200,
            ShaderStage::ClosestHit => 0x400,
            ShaderStage::Miss => 0x800,
            ShaderStage::Intersection => 0x1000,
            ShaderStage::Callable => 0x2000,
        }
    }

    fn from_execution_model(model: ExecutionModel) -> Self {
        match model {
            ExecutionModel::Vertex => ShaderStage::Vertex,
            ExecutionModel::TessellationControl => ShaderStage::TessellationControl,
            ExecutionModel::TessellationEvaluation => ShaderStage::TessellationEvaluation,
            ExecutionModel::Geometry => ShaderStage::Geometry,
            ExecutionModel::Fragment => ShaderStage::Fragment,
            ExecutionModel::GLCompute | ExecutionModel::Kernel => ShaderStage::Compute,
            ExecutionModel::TaskNV | ExecutionModel::TaskEXT => ShaderStage::Task,
            ExecutionModel::MeshNV | ExecutionModel::MeshEXT => ShaderStage::Mesh,
            ExecutionModel::RayGenerationKHR => ShaderStage::RayGeneration,
            ExecutionModel::IntersectionKHR => ShaderStage::Intersection,
            ExecutionModel::AnyHitKHR => ShaderStage::AnyHit,
            ExecutionModel::ClosestHitKHR => ShaderStage::ClosestHit,
            ExecutionModel::MissKHR => ShaderStage::Miss,
            ExecutionModel::CallableKHR => ShaderStage::Callable,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EntryPoint {
    pub name: String,
    pub stage: ShaderStage,
    pub workgroup_size: [u32; 3],
    pub interface: Vec<u32>,
}

#[derive(Debug)]
pub struct Reflection {
    pub entry_points: Vec<EntryPoint>,
    pub bindings: Vec<Binding>,
    pub push_constant_bytes: u32,
}

impl Reflection {
    pub fn parse(words: &[u32]) -> Result<Self> {
        if words.is_empty() {
            return Err(Error::Empty);
        }
        let module = load_module(words)?;
        if module.memory_model.is_none() {
            return Err(Error::NoMemoryModel);
        }
        if module.entry_points.is_empty() {
            return Err(Error::NoEntryPoint);
        }
        let types = TypeIndex::collect(&module);
        let names = collect_names(&module);
        let constants = ConstantIndex::collect(&module, &DecorationIndex::collect(&module));
        let decorations = DecorationIndex::collect(&module);
        let local_sizes = collect_local_sizes(&module, &constants);
        let entry_points = collect_entry_points(&module, &local_sizes);
        let bindings = collect_bindings(&module, &types, &names, &decorations, &constants)?;
        let push_constant_bytes =
            collect_push_constant_bytes(&module, &types, &decorations, &constants)?;
        Ok(Reflection {
            entry_points,
            bindings,
            push_constant_bytes,
        })
    }

    pub fn bindings_of(&self, entry_point: usize) -> Option<Vec<&Binding>> {
        let entry = self.entry_points.get(entry_point)?;
        Some(
            self.bindings
                .iter()
                .filter(|binding| entry.interface.contains(&binding.variable))
                .collect(),
        )
    }
}

pub struct Disassembly(Module);

impl Disassembly {
    pub fn parse(words: &[u32]) -> Result<Self> {
        if words.is_empty() {
            return Err(Error::Empty);
        }
        Ok(Self(load_module(words)?))
    }

    pub fn text(&self) -> String {
        self.0.disassemble()
    }
}

fn collect_names(module: &Module) -> HashMap<u32, String> {
    let mut names = HashMap::new();
    for instruction in &module.debug_names {
        if instruction.class.opcode != Op::Name {
            continue;
        }
        let [
            rspirv::dr::Operand::IdRef(target),
            rspirv::dr::Operand::LiteralString(name),
        ] = instruction.operands.as_slice()
        else {
            continue;
        };
        names.insert(*target, name.clone());
    }
    names
}

fn collect_local_sizes(module: &Module, constants: &ConstantIndex) -> HashMap<u32, [u32; 3]> {
    let mut literals = HashMap::new();
    let mut identifiers = HashMap::new();
    for instruction in &module.execution_modes {
        match instruction.operands.as_slice() {
            [
                rspirv::dr::Operand::IdRef(entry_point),
                rspirv::dr::Operand::ExecutionMode(ExecutionMode::LocalSize),
                rspirv::dr::Operand::LiteralBit32(x),
                rspirv::dr::Operand::LiteralBit32(y),
                rspirv::dr::Operand::LiteralBit32(z),
            ] => {
                literals.insert(*entry_point, [*x, *y, *z]);
            }
            [
                rspirv::dr::Operand::IdRef(entry_point),
                rspirv::dr::Operand::ExecutionMode(ExecutionMode::LocalSizeId),
                rest @ ..,
            ] => {
                let ids: Vec<u32> = rest.iter().filter_map(id_ref).collect();
                if ids.len() == 3
                    && let (Some(x), Some(y), Some(z)) = (
                        constants.u32(ids[0]),
                        constants.u32(ids[1]),
                        constants.u32(ids[2]),
                    )
                {
                    identifiers.insert(*entry_point, [x, y, z]);
                }
            }
            _ => {}
        }
    }
    literals.extend(identifiers);
    literals
}

fn collect_entry_points(module: &Module, local_sizes: &HashMap<u32, [u32; 3]>) -> Vec<EntryPoint> {
    module
        .entry_points
        .iter()
        .filter_map(|instruction| {
            let [
                rspirv::dr::Operand::ExecutionModel(model),
                rspirv::dr::Operand::IdRef(entry_point),
                rspirv::dr::Operand::LiteralString(name),
                rest @ ..,
            ] = instruction.operands.as_slice()
            else {
                return None;
            };
            Some(EntryPoint {
                name: name.clone(),
                stage: ShaderStage::from_execution_model(*model),
                workgroup_size: local_sizes.get(entry_point).copied().unwrap_or_default(),
                interface: rest.iter().filter_map(id_ref).collect(),
            })
        })
        .collect()
}

fn collect_bindings(
    module: &Module,
    types: &TypeIndex,
    names: &HashMap<u32, String>,
    decorations: &DecorationIndex,
    constants: &ConstantIndex,
) -> Result<Vec<Binding>> {
    let comparison_samplers = collect_comparison_samplers(module, types);
    let mut solver = LayoutSolver::new(types, decorations, constants);
    let mut bindings = Vec::new();
    let mut seen = HashSet::new();
    for (variable, (pointer_type, storage)) in sorted_variables(types) {
        if !seen.insert(variable) {
            continue;
        }
        if let Some(binding) = variable_binding(
            variable,
            pointer_type,
            storage,
            types,
            names,
            decorations,
            &comparison_samplers,
            &mut solver,
        )? {
            bindings.push(binding);
        }
    }
    let _ = module;
    bindings.sort_by_key(|binding| (binding.group, binding.binding, binding.variable));
    Ok(bindings)
}

fn sorted_variables(types: &TypeIndex) -> Vec<(u32, (u32, StorageClass))> {
    let mut variables: Vec<(u32, (u32, StorageClass))> = types
        .variables
        .iter()
        .map(|(id, entry)| (*id, *entry))
        .collect();
    variables.sort_by_key(|(id, _)| *id);
    variables
}

fn collect_comparison_samplers(module: &Module, types: &TypeIndex) -> HashSet<u32> {
    let conducts_sampler = types.variables.values().any(|(pointer_type, _)| {
        let Some(pointee) = types.pointee(*pointer_type) else {
            return false;
        };
        matches!(
            peel_array(types, pointee).and_then(|peeled| types.node(peeled)),
            Some(TypeNode::Sampler) | Some(TypeNode::SampledImage { .. })
        )
    });
    if !conducts_sampler {
        return HashSet::new();
    }
    let mut loads = HashMap::new();
    let mut images = Vec::new();
    let mut samplers = HashSet::new();
    for instruction in module.all_inst_iter() {
        match instruction.class.opcode {
            Op::Load => {
                let (Some(result_id), [rspirv::dr::Operand::IdRef(pointer), ..]) =
                    (instruction.result_id, instruction.operands.as_slice())
                else {
                    continue;
                };
                loads.insert(result_id, *pointer);
            }
            Op::SampledImage => {
                let (
                    Some(result_type),
                    [
                        rspirv::dr::Operand::IdRef(_),
                        rspirv::dr::Operand::IdRef(sampler),
                    ],
                ) = (instruction.result_type, instruction.operands.as_slice())
                else {
                    continue;
                };
                images.push((result_type, *sampler));
            }
            _ => {}
        }
    }
    for (result_type, sampler) in images {
        let Some(TypeNode::SampledImage { image }) = types.node(result_type) else {
            continue;
        };
        let Some(TypeNode::Image { depth, .. }) = types.node(*image) else {
            continue;
        };
        if *depth == 0 {
            continue;
        }
        if let Some(pointer) = loads.get(&sampler) {
            samplers.insert(*pointer);
        }
    }
    samplers
}

fn variable_binding(
    variable: u32,
    pointer_type: u32,
    storage: StorageClass,
    types: &TypeIndex,
    names: &HashMap<u32, String>,
    decorations: &DecorationIndex,
    comparison_samplers: &HashSet<u32>,
    solver: &mut LayoutSolver<'_>,
) -> Result<Option<Binding>> {
    let (Some(group), Some(binding)) = (
        decorations.lit(variable, Decoration::DescriptorSet),
        decorations.lit(variable, Decoration::Binding),
    ) else {
        return Ok(None);
    };
    let pointer = types.pointee(pointer_type);
    let layout_type = layout_type_of(types, pointer);
    let kind = match storage {
        StorageClass::Uniform => {
            if layout_type.is_some_and(|ty| decorations.has(ty, Decoration::BufferBlock)) {
                BindingKind::StorageBuffer {
                    read_only: is_read_only(decorations, types, variable, layout_type),
                }
            } else {
                BindingKind::UniformBuffer
            }
        }
        StorageClass::StorageBuffer => BindingKind::StorageBuffer {
            read_only: is_read_only(decorations, types, variable, layout_type),
        },
        StorageClass::UniformConstant => {
            match uniform_constant_kind(types, pointer, variable, comparison_samplers) {
                Some(kind) => kind,
                None => return Ok(None),
            }
        }
        _ => return Ok(None),
    };
    let buffer_size = match layout_type {
        Some(layout_type) if kind.buffered() => solver.size(layout_type),
        _ => None,
    };
    Ok(Some(Binding {
        group,
        binding,
        kind,
        variable,
        name: names.get(&variable).cloned().unwrap_or_default(),
        buffer_size,
    }))
}

fn layout_type_of(types: &TypeIndex, pointee: Option<u32>) -> Option<u32> {
    peel_array(types, pointee?)
}

fn uniform_constant_kind(
    types: &TypeIndex,
    pointee: Option<u32>,
    variable: u32,
    comparison_samplers: &HashSet<u32>,
) -> Option<BindingKind> {
    let pointee = peel_array(types, pointee?)?;
    match types.node(pointee)? {
        TypeNode::Image {
            sampled,
            depth,
            arrayed,
            multisampled,
        } => Some(image_kind(*sampled, *depth, *arrayed, *multisampled)),
        TypeNode::SampledImage { image } => match types.node(peel_array(types, *image)?)? {
            TypeNode::Image {
                sampled,
                depth,
                arrayed,
                multisampled,
            } => Some(image_kind(*sampled, *depth, *arrayed, *multisampled)),
            _ => None,
        },
        TypeNode::Sampler => Some(BindingKind::Sampler {
            comparison: comparison_samplers.contains(&variable),
        }),
        _ => None,
    }
}

fn image_kind(sampled: u32, depth: u32, arrayed: bool, multisampled: bool) -> BindingKind {
    if sampled == 2 {
        return BindingKind::StorageImage;
    }
    BindingKind::SampledImage {
        depth: depth == 1 || depth == 2,
        arrayed,
        multisampled,
    }
}

fn peel_array(types: &TypeIndex, type_id: u32) -> Option<u32> {
    let mut current = type_id;
    for _ in 0..MAX_TYPE_DEPTH {
        match types.node(current)? {
            TypeNode::Array { element, .. } => current = *element,
            _ => return Some(current),
        }
    }
    None
}

fn is_read_only(
    decorations: &DecorationIndex,
    types: &TypeIndex,
    variable: u32,
    layout_type: Option<u32>,
) -> bool {
    if decorations.has(variable, Decoration::NonWritable) {
        return true;
    }
    let Some(layout_type) = layout_type else {
        return false;
    };
    if decorations.has(layout_type, Decoration::NonWritable) {
        return true;
    }
    let Some(TypeNode::Struct { members }) = types.node(layout_type) else {
        return false;
    };
    !members.is_empty()
        && members.iter().enumerate().all(|(index, _)| {
            decorations.member_has(layout_type, index as u32, Decoration::NonWritable)
        })
}

struct LayoutSolver<'a> {
    types: &'a TypeIndex,
    decorations: &'a DecorationIndex,
    constants: &'a ConstantIndex,
    visiting: HashSet<u32>,
    depth: u32,
}

impl<'a> LayoutSolver<'a> {
    fn new(
        types: &'a TypeIndex,
        decorations: &'a DecorationIndex,
        constants: &'a ConstantIndex,
    ) -> Self {
        Self {
            types,
            decorations,
            constants,
            visiting: HashSet::new(),
            depth: 0,
        }
    }

    fn descend(&mut self, type_id: u32) -> Option<()> {
        if self.depth >= MAX_TYPE_DEPTH || !self.visiting.insert(type_id) {
            return None;
        }
        self.depth += 1;
        Some(())
    }

    fn ascend(&mut self, type_id: u32) {
        self.visiting.remove(&type_id);
        self.depth -= 1;
    }

    fn size(&mut self, type_id: u32) -> Option<u32> {
        self.descend(type_id)?;
        let result = self.size_of(type_id);
        self.ascend(type_id);
        result
    }

    fn size_of(&mut self, type_id: u32) -> Option<u32> {
        match self.types.node(type_id)?.clone() {
            TypeNode::Int { .. } | TypeNode::Float { .. } => self.scalar_bytes(type_id),
            TypeNode::Vector { component, count } if (2..=4).contains(&count) => {
                self.scalar_bytes(component)?.checked_mul(count)
            }
            TypeNode::Matrix { column, count } => {
                let column_size = self.size(column)?;
                let column_alignment = self.alignment(column)?;
                round_up(column_size, column_alignment)?.checked_mul(count)
            }
            TypeNode::Array { element, length } => {
                let length = self.constants.u32(length)?;
                if length == 0 {
                    return Some(0);
                }
                let element_size = self.size(element)?;
                let declared_stride = self.decorations.lit(type_id, Decoration::ArrayStride);
                let stride = match declared_stride {
                    Some(stride) => stride,
                    None => round_up(element_size, self.alignment(element)?)?,
                };
                length
                    .checked_sub(1)?
                    .checked_mul(stride)?
                    .checked_add(element_size)
            }
            TypeNode::Struct { members } => {
                let mut end = 0;
                let mut alignment = 1;
                for (index, member) in members.iter().enumerate() {
                    let member_alignment = self.alignment(*member)?;
                    let offset =
                        match self
                            .decorations
                            .member_lit(type_id, index as u32, Decoration::Offset)
                        {
                            Some(offset) => offset,
                            None => round_up(end, member_alignment)?,
                        };
                    let member_size = self.size(*member)?;
                    end = end.max(offset.checked_add(member_size)?);
                    alignment = alignment.max(member_alignment);
                }
                round_up(end, alignment)
            }
            TypeNode::Pointer { pointee, .. } => self.size(pointee),
            TypeNode::RuntimeArray { .. } => Some(0),
            TypeNode::Image { .. } | TypeNode::Sampler | TypeNode::SampledImage { .. } => None,
            TypeNode::Bool => Some(4),
            TypeNode::Vector { .. } | TypeNode::Void | TypeNode::Other => None,
        }
    }

    fn alignment(&mut self, type_id: u32) -> Option<u32> {
        self.descend(type_id)?;
        let result = self.alignment_of(type_id);
        self.ascend(type_id);
        result
    }

    fn alignment_of(&mut self, type_id: u32) -> Option<u32> {
        match self.types.node(type_id)?.clone() {
            TypeNode::Int { .. } | TypeNode::Float { .. } => self.scalar_bytes(type_id),
            TypeNode::Vector { component, count } if (2..=4).contains(&count) => self
                .scalar_bytes(component)?
                .checked_mul(count.checked_next_power_of_two()?),
            TypeNode::Matrix { column, .. } => self.alignment(column),
            TypeNode::Array { element, .. } => self.alignment(element),
            TypeNode::Struct { members } => {
                let mut alignment = 1u32;
                for member in members {
                    alignment = alignment.max(self.alignment(member)?);
                }
                Some(alignment)
            }
            TypeNode::Pointer { pointee, .. } => self.alignment(pointee),
            TypeNode::Bool => Some(4),
            TypeNode::RuntimeArray { element } => self.alignment(element),
            TypeNode::Image { .. }
            | TypeNode::Sampler
            | TypeNode::SampledImage { .. }
            | TypeNode::Vector { .. }
            | TypeNode::Void
            | TypeNode::Other => None,
        }
    }

    fn scalar_bytes(&self, type_id: u32) -> Option<u32> {
        match self.types.node(type_id)? {
            TypeNode::Int { width, .. } if matches!(*width, 8 | 16 | 32 | 64) => Some(width / 8),
            TypeNode::Float { width } if matches!(*width, 16 | 32 | 64) => Some(width / 8),
            _ => None,
        }
    }
}

fn collect_push_constant_bytes(
    module: &Module,
    types: &TypeIndex,
    decorations: &DecorationIndex,
    constants: &ConstantIndex,
) -> Result<u32> {
    let mut solver = LayoutSolver::new(types, decorations, constants);
    let mut end_offset = 0;
    for (_, (pointer_type, storage)) in sorted_variables(types) {
        if storage != StorageClass::PushConstant {
            continue;
        }
        let Some(pointee) = types.pointee(pointer_type) else {
            continue;
        };
        let size = solver
            .size(pointee)
            .ok_or(Error::UnsupportedLayout { type_id: pointee })?;
        end_offset = end_offset.max(size);
    }
    let _ = module;
    Ok(end_offset)
}

fn round_up(value: u32, alignment: u32) -> Option<u32> {
    if alignment == 0 {
        return None;
    }
    value.div_ceil(alignment).checked_mul(alignment)
}
