use std::collections::{HashMap, HashSet};

use rspirv::binary::{Consumer, ParseAction};
use rspirv::dr::{Instruction, Loader, Module, ModuleHeader, Operand};
use rspirv::spirv::{Decoration, ExecutionMode, ExecutionModel, Op, StorageClass};

use crate::binding::{Binding, BindingKind};
use crate::error::{Error, Result};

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

    pub fn vulkan_flag(self) -> u32 {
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
}

#[derive(Debug)]
pub struct Reflection {
    pub entry_points: Vec<EntryPoint>,
    pub bindings: Vec<Binding>,
    pub push_constant_bytes: u32,
    module: Module,
}

impl Reflection {
    pub fn parse(words: &[u32]) -> Result<Self> {
        if words.is_empty() {
            return Err(Error::Empty);
        }
        let module = load_module(words)?;
        if module.memory_model.is_none() || module.entry_points.is_empty() {
            return Err(Error::Malformed);
        }
        let types = collect_types(&module);
        let names = collect_names(&module);
        let constants = collect_constants(&module);
        let decorations = collect_decorations(&module);
        let local_sizes = collect_local_sizes(&module, &constants);
        let entry_points = collect_entry_points(&module, &local_sizes);
        let bindings = collect_bindings(&module, &types, &names, &decorations);
        let push_constant_bytes =
            collect_push_constant_bytes(&module, &types, &decorations, &constants);
        Ok(Reflection {
            entry_points,
            bindings,
            push_constant_bytes,
            module,
        })
    }

    pub fn disassemble(&self) -> Result<String> {
        use rspirv::binary::Disassemble;
        Ok(self.module.disassemble())
    }
}

#[derive(Default)]
struct ModuleLoader {
    loader: Loader,
    execution_mode_ids: Vec<Instruction>,
}

impl Consumer for ModuleLoader {
    fn initialize(&mut self) -> ParseAction {
        self.loader.initialize()
    }

    fn finalize(&mut self) -> ParseAction {
        self.loader.finalize()
    }

    fn consume_header(&mut self, header: ModuleHeader) -> ParseAction {
        self.loader.consume_header(header)
    }

    fn consume_instruction(&mut self, instruction: Instruction) -> ParseAction {
        if instruction.class.opcode == Op::ExecutionModeId {
            self.execution_mode_ids.push(instruction);
            return ParseAction::Continue;
        }
        self.loader.consume_instruction(instruction)
    }
}

fn load_module(words: &[u32]) -> Result<Module> {
    let mut consumer = ModuleLoader::default();
    rspirv::binary::parse_words(words, &mut consumer)
        .map_err(|error| Error::Parse(error.to_string()))?;
    let mut module = consumer.loader.module();
    module.execution_modes.extend(consumer.execution_mode_ids);
    Ok(module)
}

#[derive(Clone, Copy)]
enum ImageSampled {
    Unknown,
    Sampled,
    Storage,
}

impl ImageSampled {
    fn from_operand(sampled: u32) -> Option<Self> {
        match sampled {
            0 => Some(ImageSampled::Unknown),
            1 => Some(ImageSampled::Sampled),
            2 => Some(ImageSampled::Storage),
            _ => None,
        }
    }
}

enum TypeInfo {
    Image {
        sampled: ImageSampled,
        depth: u32,
        arrayed: bool,
        multisampled: bool,
    },
    Sampler,
    SampledImage {
        image: u32,
    },
    Pointer {
        pointee: u32,
    },
    Struct {
        members: Vec<u32>,
    },
    Scalar {
        width: u32,
    },
    Vector {
        component: u32,
        count: u32,
    },
    Matrix {
        column: u32,
        count: u32,
    },
    Array {
        element: u32,
        length: u32,
    },
}

#[derive(Default)]
struct Decorations {
    descriptor_set: Option<u32>,
    binding: Option<u32>,
    non_writable: bool,
    buffer_block: bool,
    array_stride: Option<u32>,
}

#[derive(Default)]
struct DecorationTable {
    targets: HashMap<u32, Decorations>,
    member_offsets: HashMap<(u32, u32), u32>,
}

fn id_ref(operand: &Operand) -> Option<u32> {
    match operand {
        Operand::IdRef(id) => Some(*id),
        _ => None,
    }
}

fn collect_types(module: &Module) -> HashMap<u32, TypeInfo> {
    let mut types = HashMap::new();
    for instruction in &module.types_global_values {
        let Some(result_id) = instruction.result_id else {
            continue;
        };
        let info = match instruction.class.opcode {
            Op::TypeInt => {
                let Some(Operand::LiteralBit32(width)) = instruction.operands.first() else {
                    continue;
                };
                TypeInfo::Scalar { width: *width }
            }
            Op::TypeFloat => {
                let Some(Operand::LiteralBit32(width)) = instruction.operands.first() else {
                    continue;
                };
                TypeInfo::Scalar { width: *width }
            }
            Op::TypeVector => {
                let [Operand::IdRef(component), Operand::LiteralBit32(count)] =
                    instruction.operands.as_slice()
                else {
                    continue;
                };
                TypeInfo::Vector {
                    component: *component,
                    count: *count,
                }
            }
            Op::TypeMatrix => {
                let [Operand::IdRef(column), Operand::LiteralBit32(count)] =
                    instruction.operands.as_slice()
                else {
                    continue;
                };
                TypeInfo::Matrix {
                    column: *column,
                    count: *count,
                }
            }
            Op::TypeImage => {
                let [
                    Operand::IdRef(_sampled_type),
                    Operand::Dim(_dim),
                    Operand::LiteralBit32(depth),
                    Operand::LiteralBit32(arrayed),
                    Operand::LiteralBit32(multisampled),
                    Operand::LiteralBit32(sampled),
                    _format,
                    ..,
                ] = instruction.operands.as_slice()
                else {
                    continue;
                };
                let Some(sampled) = ImageSampled::from_operand(*sampled) else {
                    continue;
                };
                TypeInfo::Image {
                    sampled,
                    depth: *depth,
                    arrayed: *arrayed != 0,
                    multisampled: *multisampled != 0,
                }
            }
            Op::TypeSampler => TypeInfo::Sampler,
            Op::TypeSampledImage => {
                let [Operand::IdRef(image)] = instruction.operands.as_slice() else {
                    continue;
                };
                TypeInfo::SampledImage { image: *image }
            }
            Op::TypePointer => {
                let [_storage_class, Operand::IdRef(pointee)] = instruction.operands.as_slice()
                else {
                    continue;
                };
                TypeInfo::Pointer { pointee: *pointee }
            }
            Op::TypeStruct => TypeInfo::Struct {
                members: instruction.operands.iter().filter_map(id_ref).collect(),
            },
            Op::TypeArray => {
                let [Operand::IdRef(element), Operand::IdRef(length)] =
                    instruction.operands.as_slice()
                else {
                    continue;
                };
                TypeInfo::Array {
                    element: *element,
                    length: *length,
                }
            }
            _ => continue,
        };
        types.insert(result_id, info);
    }
    types
}

fn collect_names(module: &Module) -> HashMap<u32, String> {
    let mut names = HashMap::new();
    for instruction in &module.debug_names {
        if instruction.class.opcode != Op::Name {
            continue;
        }
        let [Operand::IdRef(target), Operand::LiteralString(name)] =
            instruction.operands.as_slice()
        else {
            continue;
        };
        names.insert(*target, name.clone());
    }
    names
}

fn collect_constants(module: &Module) -> HashMap<u32, u32> {
    let mut constants = HashMap::new();
    for instruction in &module.types_global_values {
        if !matches!(instruction.class.opcode, Op::Constant | Op::SpecConstant) {
            continue;
        }
        let (Some(result_id), [Operand::LiteralBit32(value)]) =
            (instruction.result_id, instruction.operands.as_slice())
        else {
            continue;
        };
        constants.insert(result_id, *value);
    }
    constants
}

fn collect_decorations(module: &Module) -> DecorationTable {
    let mut table = DecorationTable::default();
    for instruction in &module.annotations {
        match instruction.class.opcode {
            Op::Decorate => {
                let [
                    Operand::IdRef(target),
                    Operand::Decoration(decoration),
                    parameters @ ..,
                ] = instruction.operands.as_slice()
                else {
                    continue;
                };
                let entry = table.targets.entry(*target).or_default();
                match decoration {
                    Decoration::DescriptorSet => {
                        if let [Operand::LiteralBit32(value)] = parameters {
                            entry.descriptor_set = Some(*value);
                        }
                    }
                    Decoration::Binding => {
                        if let [Operand::LiteralBit32(value)] = parameters {
                            entry.binding = Some(*value);
                        }
                    }
                    Decoration::NonWritable => entry.non_writable = true,
                    Decoration::BufferBlock => entry.buffer_block = true,
                    Decoration::ArrayStride => {
                        if let [Operand::LiteralBit32(value)] = parameters {
                            entry.array_stride = Some(*value);
                        }
                    }
                    _ => {}
                }
            }
            Op::MemberDecorate => {
                let [
                    Operand::IdRef(structure),
                    Operand::LiteralBit32(member),
                    Operand::Decoration(decoration),
                    parameters @ ..,
                ] = instruction.operands.as_slice()
                else {
                    continue;
                };
                match decoration {
                    Decoration::Offset => {
                        if let [Operand::LiteralBit32(offset)] = parameters {
                            table.member_offsets.insert((*structure, *member), *offset);
                        }
                    }
                    Decoration::NonWritable => {
                        table.targets.entry(*structure).or_default().non_writable = true;
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    table
}

fn collect_local_sizes(module: &Module, constants: &HashMap<u32, u32>) -> HashMap<u32, [u32; 3]> {
    let mut literals = HashMap::new();
    let mut identifiers = HashMap::new();
    for instruction in &module.execution_modes {
        match instruction.operands.as_slice() {
            [
                Operand::IdRef(entry_point),
                Operand::ExecutionMode(ExecutionMode::LocalSize),
                Operand::LiteralBit32(x),
                Operand::LiteralBit32(y),
                Operand::LiteralBit32(z),
            ] => {
                literals.insert(*entry_point, [*x, *y, *z]);
            }
            [
                Operand::IdRef(entry_point),
                Operand::ExecutionMode(ExecutionMode::LocalSizeId),
                Operand::IdRef(x),
                Operand::IdRef(y),
                Operand::IdRef(z),
            ] => {
                if let (Some(x), Some(y), Some(z)) =
                    (constants.get(x), constants.get(y), constants.get(z))
                {
                    identifiers.insert(*entry_point, [*x, *y, *z]);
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
                Operand::ExecutionModel(model),
                Operand::IdRef(entry_point),
                Operand::LiteralString(name),
                ..,
            ] = instruction.operands.as_slice()
            else {
                return None;
            };
            Some(EntryPoint {
                name: name.clone(),
                stage: ShaderStage::from_execution_model(*model),
                workgroup_size: local_sizes.get(entry_point).copied().unwrap_or_default(),
            })
        })
        .collect()
}

fn collect_bindings(
    module: &Module,
    types: &HashMap<u32, TypeInfo>,
    names: &HashMap<u32, String>,
    decorations: &DecorationTable,
) -> Vec<Binding> {
    let comparison_samplers = collect_comparison_samplers(module, types);
    let mut bindings = Vec::new();
    for instruction in &module.types_global_values {
        if instruction.class.opcode != Op::Variable {
            continue;
        }
        if let Some(binding) =
            variable_binding(instruction, types, names, decorations, &comparison_samplers)
        {
            bindings.push(binding);
        }
    }
    bindings.sort_by_key(|binding| (binding.group, binding.binding));
    bindings.dedup_by_key(|binding| (binding.group, binding.binding));
    bindings
}

fn collect_comparison_samplers(module: &Module, types: &HashMap<u32, TypeInfo>) -> HashSet<u32> {
    let mut loads = HashMap::new();
    for instruction in module.all_inst_iter() {
        if instruction.class.opcode != Op::Load {
            continue;
        }
        let (Some(result_id), [Operand::IdRef(pointer)]) =
            (instruction.result_id, instruction.operands.as_slice())
        else {
            continue;
        };
        loads.insert(result_id, *pointer);
    }
    let mut samplers = HashSet::new();
    for instruction in module.all_inst_iter() {
        if instruction.class.opcode != Op::SampledImage {
            continue;
        }
        let (Some(result_type), [Operand::IdRef(_image), Operand::IdRef(sampler)]) =
            (instruction.result_type, instruction.operands.as_slice())
        else {
            continue;
        };
        let Some(TypeInfo::SampledImage { image }) = types.get(&result_type) else {
            continue;
        };
        let Some(TypeInfo::Image { depth, .. }) = types.get(image) else {
            continue;
        };
        if *depth == 0 {
            continue;
        }
        if let Some(pointer) = loads.get(sampler) {
            samplers.insert(*pointer);
        }
    }
    samplers
}

fn variable_binding(
    instruction: &Instruction,
    types: &HashMap<u32, TypeInfo>,
    names: &HashMap<u32, String>,
    decorations: &DecorationTable,
    comparison_samplers: &HashSet<u32>,
) -> Option<Binding> {
    let result_type = instruction.result_type?;
    let result = instruction.result_id?;
    let Some(Operand::StorageClass(storage_class)) = instruction.operands.first() else {
        return None;
    };
    let target = decorations.targets.get(&result)?;
    let group = target.descriptor_set?;
    let binding = target.binding?;
    let pointee = pointee_type(result_type, types);
    let kind = match storage_class {
        StorageClass::Uniform => {
            if is_buffer_block(decorations, pointee) {
                Some(BindingKind::StorageBuffer {
                    read_only: is_read_only(decorations, result, pointee),
                })
            } else {
                Some(BindingKind::UniformBuffer)
            }
        }
        StorageClass::StorageBuffer => Some(BindingKind::StorageBuffer {
            read_only: is_read_only(decorations, result, pointee),
        }),
        StorageClass::UniformConstant => {
            uniform_constant_kind(types, pointee, result, comparison_samplers)
        }
        _ => None,
    }?;
    Some(Binding {
        group,
        binding,
        kind,
        name: names.get(&result).cloned().unwrap_or_default(),
        buffer_size: None,
    })
}

fn uniform_constant_kind(
    types: &HashMap<u32, TypeInfo>,
    pointee: Option<u32>,
    variable: u32,
    comparison_samplers: &HashSet<u32>,
) -> Option<BindingKind> {
    let pointee = peel_array(types, pointee?)?;
    match types.get(&pointee)? {
        TypeInfo::Image {
            sampled,
            depth,
            arrayed,
            multisampled,
        } => Some(image_kind(*sampled, *depth, *arrayed, *multisampled)),
        TypeInfo::SampledImage { image } => match types.get(&peel_array(types, *image)?)? {
            TypeInfo::Image {
                sampled,
                depth,
                arrayed,
                multisampled,
            } => Some(image_kind(*sampled, *depth, *arrayed, *multisampled)),
            _ => None,
        },
        TypeInfo::Sampler => Some(BindingKind::Sampler {
            comparison: comparison_samplers.contains(&variable),
        }),
        _ => None,
    }
}

fn image_kind(sampled: ImageSampled, depth: u32, arrayed: bool, multisampled: bool) -> BindingKind {
    match sampled {
        ImageSampled::Storage => BindingKind::StorageImage,
        ImageSampled::Unknown | ImageSampled::Sampled => {
            sampled_image_kind(depth, arrayed, multisampled)
        }
    }
}

fn peel_array(types: &HashMap<u32, TypeInfo>, type_id: u32) -> Option<u32> {
    let mut current = type_id;
    for _ in 0..MAX_TYPE_DEPTH {
        match types.get(&current)? {
            TypeInfo::Array { element, .. } => current = *element,
            _ => return Some(current),
        }
    }
    None
}

fn sampled_image_kind(depth: u32, arrayed: bool, multisampled: bool) -> BindingKind {
    BindingKind::SampledImage {
        depth: depth == 1 || depth == 2,
        arrayed,
        multisampled,
    }
}

fn pointee_type(result_type: u32, types: &HashMap<u32, TypeInfo>) -> Option<u32> {
    match types.get(&result_type)? {
        TypeInfo::Pointer { pointee } => Some(*pointee),
        _ => None,
    }
}

fn is_buffer_block(decorations: &DecorationTable, pointee: Option<u32>) -> bool {
    pointee.is_some_and(|pointee| {
        decorations
            .targets
            .get(&pointee)
            .is_some_and(|target| target.buffer_block)
    })
}

fn is_read_only(decorations: &DecorationTable, variable: u32, pointee: Option<u32>) -> bool {
    let variable_non_writable = decorations
        .targets
        .get(&variable)
        .is_some_and(|target| target.non_writable);
    let type_non_writable = pointee.is_some_and(|pointee| {
        decorations
            .targets
            .get(&pointee)
            .is_some_and(|target| target.non_writable)
    });
    variable_non_writable || type_non_writable
}

fn collect_push_constant_bytes(
    module: &Module,
    types: &HashMap<u32, TypeInfo>,
    decorations: &DecorationTable,
    constants: &HashMap<u32, u32>,
) -> u32 {
    let mut end_offset = 0;
    for instruction in &module.types_global_values {
        if instruction.class.opcode != Op::Variable {
            continue;
        }
        let Some(result_type) = instruction.result_type else {
            continue;
        };
        let Some(Operand::StorageClass(StorageClass::PushConstant)) = instruction.operands.first()
        else {
            continue;
        };
        let Some(pointee) = pointee_type(result_type, types) else {
            continue;
        };
        if let Some(size) = type_size(pointee, types, decorations, constants, 0) {
            end_offset = end_offset.max(size);
        }
    }
    end_offset
}

fn type_size(
    type_id: u32,
    types: &HashMap<u32, TypeInfo>,
    decorations: &DecorationTable,
    constants: &HashMap<u32, u32>,
    depth: u32,
) -> Option<u32> {
    if depth > MAX_TYPE_DEPTH {
        return None;
    }
    match types.get(&type_id)? {
        TypeInfo::Scalar { width } => Some(width / 8),
        TypeInfo::Vector { component, count } => {
            scalar_bytes(types, *component)?.checked_mul(*count)
        }
        TypeInfo::Matrix { column, count } => {
            let column_size = type_size(*column, types, decorations, constants, depth + 1)?;
            let column_alignment = type_alignment(types, *column)?;
            round_up(column_size, column_alignment)?.checked_mul(*count)
        }
        TypeInfo::Array { element, length } => {
            let length = *constants.get(length)?;
            if length == 0 {
                return Some(0);
            }
            let element_size = type_size(*element, types, decorations, constants, depth + 1)?;
            let declared_stride = decorations
                .targets
                .get(&type_id)
                .and_then(|target| target.array_stride);
            let stride = match declared_stride {
                Some(stride) => stride,
                None => round_up(element_size, type_alignment(types, *element)?)?,
            };
            length
                .checked_sub(1)?
                .checked_mul(stride)?
                .checked_add(element_size)
        }
        TypeInfo::Struct { members } => {
            let mut end = 0;
            let mut alignment = 1;
            for (index, member) in members.iter().enumerate() {
                let member_alignment = type_alignment(types, *member)?;
                let offset = match decorations.member_offsets.get(&(type_id, index as u32)) {
                    Some(offset) => *offset,
                    None => round_up(end, member_alignment)?,
                };
                let member_size = type_size(*member, types, decorations, constants, depth + 1)?;
                end = end.max(offset.checked_add(member_size)?);
                alignment = alignment.max(member_alignment);
            }
            round_up(end, alignment)
        }
        TypeInfo::Pointer { pointee } => {
            type_size(*pointee, types, decorations, constants, depth + 1)
        }
        TypeInfo::Image { .. } | TypeInfo::Sampler | TypeInfo::SampledImage { .. } => None,
    }
}

fn scalar_bytes(types: &HashMap<u32, TypeInfo>, type_id: u32) -> Option<u32> {
    match types.get(&type_id)? {
        TypeInfo::Scalar { width } => Some(width / 8),
        _ => None,
    }
}

fn type_alignment(types: &HashMap<u32, TypeInfo>, type_id: u32) -> Option<u32> {
    match types.get(&type_id)? {
        TypeInfo::Scalar { width } => Some(width / 8),
        TypeInfo::Vector { component, count } => {
            scalar_bytes(types, *component)?.checked_mul(count.next_power_of_two())
        }
        TypeInfo::Matrix { column, .. } => type_alignment(types, *column),
        TypeInfo::Array { element, .. } => type_alignment(types, *element),
        TypeInfo::Struct { members } => members.iter().try_fold(1, |alignment: u32, member| {
            let candidate = type_alignment(types, *member)?;
            Some(alignment.max(candidate))
        }),
        TypeInfo::Pointer { pointee } => type_alignment(types, *pointee),
        TypeInfo::Image { .. } | TypeInfo::Sampler | TypeInfo::SampledImage { .. } => None,
    }
}

fn round_up(value: u32, alignment: u32) -> Option<u32> {
    if alignment == 0 {
        return None;
    }
    value.div_ceil(alignment).checked_mul(alignment)
}
