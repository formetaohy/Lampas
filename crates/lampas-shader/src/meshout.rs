use std::collections::HashMap;

use rspirv::dr::Instruction;
use rspirv::dr::Operand;
use rspirv::spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionModel, MemoryAccess, Op,
    StorageClass, Word,
};

use crate::error::{Error, Result};
use crate::interface::{
    MeshBuiltIn, MeshInterface, ScalarKind, ScalarType, SpecOverride, TypeShape,
};
use crate::rewrite::{
    ConstantIndex, DecorationIndex, EditModule, Insertions, TypeIndex, TypeNode, apply_insertions,
    id_ref, inst,
};

pub const MESH_COUNTS_OFFSET: u32 = 0;
pub const MESH_HEADER_BYTES: u32 = 32;
pub const TASK_COUNTS_OFFSET: u32 = 0;
pub const TASK_PAYLOAD_OFFSET: u32 = 32;
pub const DEFAULT_SPEC_ID: u32 = 63;

type Pos = (usize, usize, usize);

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum LeafKind {
    Scalar(ScalarType),
    Vector { scalar: ScalarType, count: u32 },
}

impl LeafKind {
    pub fn size(self) -> u32 {
        match self {
            LeafKind::Scalar(scalar) => scalar.size(),
            LeafKind::Vector { scalar, count } => scalar.size() * count,
        }
    }

    pub fn align(self) -> u32 {
        match self {
            LeafKind::Scalar(scalar) => scalar.size(),
            LeafKind::Vector { scalar, .. } => scalar.size(),
        }
    }

    pub fn scalar(self) -> ScalarType {
        match self {
            LeafKind::Scalar(scalar) => scalar,
            LeafKind::Vector { scalar, .. } => scalar,
        }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct OutputLeaf {
    pub path: Vec<u32>,
    pub offset: u32,
    pub kind: LeafKind,
    pub member_built_in: Option<MeshBuiltIn>,
}

#[derive(Clone, PartialEq, Debug)]
pub struct OutputSlot {
    pub variable: u32,
    pub name: String,
    pub location: Option<u32>,
    pub component: Option<u32>,
    pub built_in: Option<MeshBuiltIn>,
    pub flat: bool,
    pub offset: u32,
    pub stride: u32,
    pub array_length: u32,
    pub leaf: Vec<OutputLeaf>,
}

impl OutputSlot {
    pub fn region_size(&self) -> u32 {
        self.stride * self.array_length
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct MeshOutput {
    pub meshlet_stride: u32,
    pub counts_offset: u32,
    pub indices_offset: u32,
    pub indices_bytes: u32,
    pub vertex_data_offset: u32,
    pub primitive_data_offset: u32,
    pub indices_per_primitive: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    pub vertex_slot: Vec<OutputSlot>,
    pub primitive_slot: Vec<OutputSlot>,
    pub index_slot: Option<OutputSlot>,
    pub spec_id: u32,
}

impl MeshOutput {
    pub fn meshlet_offset(&self, meshlet: u64) -> u64 {
        meshlet * u64::from(self.meshlet_stride)
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct TaskOutput {
    pub slot_stride: u32,
    pub counts_offset: u32,
    pub payload_offset: u32,
    pub payload_bytes: u32,
    pub payload_leaf: Vec<OutputLeaf>,
    pub spec_id: u32,
}

impl TaskOutput {
    pub fn slot_offset(&self, slot: u64) -> u64 {
        slot * u64::from(self.slot_stride)
    }
}

#[derive(Clone, PartialEq, Debug)]
pub struct Instrumented {
    pub spirv: Vec<u32>,
    pub mesh_output: Option<MeshOutput>,
    pub task_output: Option<TaskOutput>,
}

#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct InstrumentConfig {
    pub spec_id: Option<u32>,
    pub spec_value: Vec<(u32, u32)>,
    pub relay: Option<Vec<u32>>,
    pub slots: u64,
}

const MAX_OUTPUT_LEAVES: usize = 1 << 16;

fn collect_leaves(shape: &TypeShape) -> Result<Vec<OutputLeaf>> {
    fn walk(
        shape: &TypeShape,
        path: &mut Vec<u32>,
        base: u32,
        member_built_in: Option<MeshBuiltIn>,
        out: &mut Vec<OutputLeaf>,
    ) -> Result<()> {
        if out.len() >= MAX_OUTPUT_LEAVES {
            return Err(Error::LayoutOverflow);
        }
        match shape {
            TypeShape::Scalar(scalar) => out.push(OutputLeaf {
                path: path.clone(),
                offset: base,
                kind: LeafKind::Scalar(*scalar),
                member_built_in,
            }),
            TypeShape::Vector { scalar, count } => out.push(OutputLeaf {
                path: path.clone(),
                offset: base,
                kind: LeafKind::Vector {
                    scalar: *scalar,
                    count: *count,
                },
                member_built_in,
            }),
            TypeShape::Matrix {
                scalar,
                column_count,
                row_count,
                column_stride,
            } => {
                for column in 0..*column_count {
                    if out.len() >= MAX_OUTPUT_LEAVES {
                        return Err(Error::LayoutOverflow);
                    }
                    let offset = column
                        .checked_mul(*column_stride)
                        .and_then(|extra| base.checked_add(extra))
                        .ok_or(Error::LayoutOverflow)?;
                    path.push(column);
                    out.push(OutputLeaf {
                        path: path.clone(),
                        offset,
                        kind: LeafKind::Vector {
                            scalar: *scalar,
                            count: *row_count,
                        },
                        member_built_in,
                    });
                    path.pop();
                }
            }
            TypeShape::Array {
                element,
                length,
                stride,
            } => {
                for index in 0..*length {
                    let offset = index
                        .checked_mul(*stride)
                        .and_then(|extra| base.checked_add(extra))
                        .ok_or(Error::LayoutOverflow)?;
                    path.push(index);
                    walk(element, path, offset, member_built_in, out)?;
                    path.pop();
                }
            }
            TypeShape::Struct { member, .. } => {
                for (index, entry) in member.iter().enumerate() {
                    let offset = base
                        .checked_add(entry.offset)
                        .ok_or(Error::LayoutOverflow)?;
                    path.push(index as u32);
                    walk(&entry.shape, path, offset, entry.built_in, out)?;
                    path.pop();
                }
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(shape, &mut Vec::new(), 0, None, &mut out)?;
    Ok(out)
}

fn align16(value: u32) -> Option<u32> {
    value.div_ceil(16).checked_mul(16)
}

fn assign_mesh_layout(interface: &MeshInterface, spec_id: u32) -> Result<MeshOutput> {
    let topology = interface
        .topology
        .unwrap_or(crate::interface::Topology::Triangle);
    let indices_per_primitive = topology.indices_per_primitive();
    let mut index_slot = None;
    let mut indices_bytes = 0u32;
    let mut vertex_slot = Vec::new();
    let mut primitive_slot = Vec::new();
    let region = |slot: &OutputSlot| -> Result<u32> {
        slot.stride
            .checked_mul(slot.array_length)
            .ok_or(Error::LayoutOverflow)
    };
    for variable in &interface.output {
        let slot = OutputSlot {
            variable: variable.id,
            name: variable.name.clone(),
            location: variable.location,
            component: variable.component,
            built_in: variable.built_in,
            flat: variable.flat,
            offset: 0,
            stride: variable.element_stride,
            array_length: variable.array_length,
            leaf: collect_leaves(&variable.element)?,
        };
        if variable.indices() {
            indices_bytes = align16(region(&slot)?).ok_or(Error::LayoutOverflow)?;
            let mut slot = slot;
            slot.offset = MESH_HEADER_BYTES;
            index_slot = Some(slot);
        } else if variable.per_primitive {
            primitive_slot.push(slot);
        } else {
            vertex_slot.push(slot);
        }
    }
    let indices_offset = MESH_HEADER_BYTES;
    let mut cursor = MESH_HEADER_BYTES
        .checked_add(indices_bytes)
        .ok_or(Error::LayoutOverflow)?;
    let vertex_data_offset = cursor;
    for slot in vertex_slot.iter_mut() {
        cursor = align16(cursor).ok_or(Error::LayoutOverflow)?;
        slot.offset = cursor;
        cursor = cursor
            .checked_add(region(slot)?)
            .ok_or(Error::LayoutOverflow)?;
    }
    let primitive_data_offset = cursor;
    for slot in primitive_slot.iter_mut() {
        cursor = align16(cursor).ok_or(Error::LayoutOverflow)?;
        slot.offset = cursor;
        cursor = cursor
            .checked_add(region(slot)?)
            .ok_or(Error::LayoutOverflow)?;
    }
    Ok(MeshOutput {
        meshlet_stride: cursor,
        counts_offset: MESH_COUNTS_OFFSET,
        indices_offset,
        indices_bytes,
        vertex_data_offset,
        primitive_data_offset,
        indices_per_primitive,
        max_vertices: interface.max_vertices,
        max_primitives: interface.max_primitives,
        vertex_slot,
        primitive_slot,
        index_slot,
        spec_id,
    })
}

pub fn instrument(words: &[u32], config: &InstrumentConfig) -> Result<Instrumented> {
    let interface = MeshInterface::analyze(words, &SpecOverride::of(&config.spec_value))?;
    let mut edit = EditModule::parse(words)?;
    let types = TypeIndex::collect(&edit.module);
    let decorations = DecorationIndex::collect(&edit.module);
    let constants = ConstantIndex::collect(&edit.module, &decorations);
    if entry_functions(&edit, ExecutionModel::MeshEXT).is_empty()
        && entry_functions(&edit, ExecutionModel::TaskEXT).is_empty()
    {
        return Err(Error::NoStageEntry {
            stage: "mesh or task",
        });
    }
    prepare_module(&mut edit);
    let spec_id = resolve_spec_id(config, &constants)?;
    let base_addr = emit_spec_constant(&mut edit, spec_id);
    let task = interface.task;
    let relay_payload = match &config.relay {
        Some(task_words) if task => {
            rewrite_task_relay(&mut edit)?;
            None
        }
        Some(task_words) => Some(rewrite_mesh_relay(&mut edit, &interface, task_words)?),
        None => None,
    };
    let scan = scan_module(&edit, &interface)?;
    let relaying = config.relay.is_some() && task;
    let (mesh_output, task_output) = {
        let mut insertions = Insertions::default();
        let mut emitter = Emitter::new(&mut edit);
        let mut context = GenContext::new(
            &types,
            &constants,
            &decorations,
            &interface,
            base_addr,
            spec_id,
        );
        context.relay_payload = relay_payload;
        context.table_bytes = config.slots.saturating_add(1).saturating_mul(4);
        if task {
            if !relaying {
                context.generate_task(&mut emitter, &scan, &mut insertions)?;
            }
        } else {
            context.generate_mesh(&mut emitter, &scan, &mut insertions)?;
        }
        apply_insertions(&mut emitter.edit.module, insertions);
        if task {
            if relaying {
                (None, None)
            } else {
                (None, Some(context.task_layout.expect("task layout")))
            }
        } else {
            (Some(context.mesh_layout), None)
        }
    };
    Ok(Instrumented {
        spirv: edit.assemble(),
        mesh_output,
        task_output,
    })
}

fn resolve_spec_id(config: &InstrumentConfig, constants: &ConstantIndex) -> Result<u32> {
    match config.spec_id {
        Some(spec_id) => {
            if constants.spec_ids.contains_key(&spec_id) {
                return Err(Error::SpecIdConflict { spec_id });
            }
            Ok(spec_id)
        }
        None => {
            let mut candidate = DEFAULT_SPEC_ID;
            while constants.spec_ids.contains_key(&candidate) {
                candidate += 1;
            }
            Ok(candidate)
        }
    }
}

fn prepare_module(edit: &mut EditModule) {
    edit.add_capability(Capability::PhysicalStorageBufferAddresses);
    edit.add_capability(Capability::Int64);
    edit.add_extension("SPV_KHR_physical_storage_buffer");
    edit.set_addressing_model(AddressingModel::PhysicalStorageBuffer64);
}

fn emit_spec_constant(edit: &mut EditModule, spec_id: u32) -> Word {
    let ulong = edit.type_int(64, false);
    let id = edit.fresh_id();
    edit.module.types_global_values.push(inst(
        Op::SpecConstant,
        Some(ulong),
        Some(id),
        vec![Operand::LiteralBit64(0)],
    ));
    edit.add_decoration(id, Decoration::SpecId, vec![Operand::LiteralBit32(spec_id)]);
    id
}

fn entry_functions(edit: &EditModule, model: ExecutionModel) -> Vec<Word> {
    edit.module
        .entry_points
        .iter()
        .filter_map(|instruction| {
            let [
                Operand::ExecutionModel(entry_model),
                Operand::IdRef(function),
                ..,
            ] = instruction.operands.as_slice()
            else {
                return None;
            };
            if *entry_model == model {
                Some(*function)
            } else {
                None
            }
        })
        .collect()
}

struct ChainDef {
    base: Word,
    indices: Vec<Word>,
}

enum Event {
    Chain {
        pos: Pos,
        result_id: Word,
    },
    Store {
        pos: Pos,
        pointer: Word,
        object: Word,
    },
    CopyMemory {
        pos: Pos,
        target: Word,
        source: Word,
    },
    SetMeshOutputs {
        pos: Pos,
        vertex_count: Word,
        primitive_count: Word,
    },
    EmitMeshTasks {
        pos: Pos,
        counts: [Word; 3],
        payload: Option<Word>,
    },
}

struct Scan {
    chains: HashMap<Word, ChainDef>,
    events: Vec<Event>,
    entry: Vec<(Word, usize)>,
}

fn scan_module(edit: &EditModule, interface: &MeshInterface) -> Result<Scan> {
    let types = TypeIndex::collect(&edit.module);
    let output_variables: HashMap<Word, ()> = interface
        .output
        .iter()
        .map(|variable| (variable.id, ()))
        .collect();
    let mut chains: HashMap<Word, ChainDef> = HashMap::new();
    let entry_functions: Vec<Word> = entry_functions(edit, ExecutionModel::MeshEXT)
        .into_iter()
        .chain(entry_functions(edit, ExecutionModel::TaskEXT))
        .collect();
    let mut entry = Vec::new();
    for (function_index, function) in edit.module.functions.iter().enumerate() {
        if let Some(function_id) = function.def_id()
            && entry_functions.contains(&function_id)
        {
            entry.push((function_id, function_index));
        }
        for block in function.blocks.iter() {
            for instruction in block.instructions.iter() {
                if !matches!(
                    instruction.class.opcode,
                    Op::AccessChain | Op::InBoundsAccessChain
                ) {
                    continue;
                }
                let Some(result_id) = instruction.result_id else {
                    continue;
                };
                let Some(base) = instruction.operands.first().and_then(id_ref) else {
                    continue;
                };
                let indices: Vec<Word> = instruction.operands[1..]
                    .iter()
                    .filter_map(id_ref)
                    .collect();
                chains.insert(result_id, ChainDef { base, indices });
            }
        }
    }
    let rooted_output = |id: Word| -> bool {
        let mut current = id;
        for _ in 0..64 {
            if output_variables.contains_key(&current) {
                return true;
            }
            match chains.get(&current) {
                Some(chain) => current = chain.base,
                None => return false,
            }
        }
        false
    };
    let is_output_pointer = |type_id: Word| -> bool {
        matches!(
            types.node(type_id),
            Some(TypeNode::Pointer {
                storage: StorageClass::Output,
                ..
            })
        )
    };
    let mut events = Vec::new();
    for (function_index, function) in edit.module.functions.iter().enumerate() {
        for (block_index, block) in function.blocks.iter().enumerate() {
            for (instruction_index, instruction) in block.instructions.iter().enumerate() {
                let pos = (function_index, block_index, instruction_index);
                match instruction.class.opcode {
                    Op::AccessChain | Op::InBoundsAccessChain => {
                        let Some(result_id) = instruction.result_id else {
                            continue;
                        };
                        if rooted_output(result_id) {
                            events.push(Event::Chain { pos, result_id });
                        }
                    }
                    Op::Store => {
                        let [Operand::IdRef(pointer), Operand::IdRef(object), ..] =
                            instruction.operands.as_slice()
                        else {
                            continue;
                        };
                        if output_variables.contains_key(pointer) || rooted_output(*pointer) {
                            events.push(Event::Store {
                                pos,
                                pointer: *pointer,
                                object: *object,
                            });
                        }
                        if rooted_output(*object) && !output_variables.contains_key(pointer) {
                            return Err(Error::PointerEscapes { pointer: *object });
                        }
                    }
                    Op::CopyMemory | Op::CopyMemorySized => {
                        let [Operand::IdRef(target), Operand::IdRef(source), ..] =
                            instruction.operands.as_slice()
                        else {
                            continue;
                        };
                        if output_variables.contains_key(target) || rooted_output(*target) {
                            events.push(Event::CopyMemory {
                                pos,
                                target: *target,
                                source: *source,
                            });
                        }
                    }
                    Op::PtrAccessChain | Op::InBoundsPtrAccessChain => {
                        let Some(Operand::IdRef(base)) = instruction.operands.first() else {
                            continue;
                        };
                        if output_variables.contains_key(base) || rooted_output(*base) {
                            return Err(Error::UnmirrorableStore { variable: *base });
                        }
                    }
                    Op::SetMeshOutputsEXT => {
                        let [
                            Operand::IdRef(vertex_count),
                            Operand::IdRef(primitive_count),
                        ] = instruction.operands.as_slice()
                        else {
                            continue;
                        };
                        events.push(Event::SetMeshOutputs {
                            pos,
                            vertex_count: *vertex_count,
                            primitive_count: *primitive_count,
                        });
                    }
                    Op::EmitMeshTasksEXT => {
                        let operands: Vec<Word> =
                            instruction.operands.iter().filter_map(id_ref).collect();
                        if operands.len() < 3 {
                            continue;
                        }
                        events.push(Event::EmitMeshTasks {
                            pos,
                            counts: [operands[0], operands[1], operands[2]],
                            payload: operands.get(3).copied(),
                        });
                    }
                    Op::Phi | Op::Select => {
                        let Some(result_type) = instruction.result_type else {
                            continue;
                        };
                        if is_output_pointer(result_type) {
                            return Err(Error::PointerEscapes {
                                pointer: instruction.result_id.unwrap_or(0),
                            });
                        }
                    }
                    opcode if atomic_write(opcode) => {
                        if let Some(Operand::IdRef(pointer)) = instruction.operands.first()
                            && (output_variables.contains_key(pointer) || rooted_output(*pointer))
                        {
                            return Err(Error::UnmirrorableStore { variable: *pointer });
                        }
                    }
                    Op::FunctionCall => {
                        for operand in &instruction.operands[1..] {
                            let Some(id) = id_ref(operand) else {
                                continue;
                            };
                            if rooted_output(id) || output_variables.contains_key(&id) {
                                return Err(Error::PointerEscapes { pointer: id });
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(Scan {
        chains,
        events,
        entry,
    })
}

fn atomic_write(opcode: Op) -> bool {
    matches!(
        opcode,
        Op::AtomicStore
            | Op::AtomicExchange
            | Op::AtomicCompareExchange
            | Op::AtomicCompareExchangeWeak
            | Op::AtomicIIncrement
            | Op::AtomicIDecrement
            | Op::AtomicIAdd
            | Op::AtomicISub
            | Op::AtomicSMin
            | Op::AtomicUMin
            | Op::AtomicSMax
            | Op::AtomicUMax
            | Op::AtomicAnd
            | Op::AtomicOr
            | Op::AtomicXor
    )
}

fn builtin_type(emitter: &mut Emitter, built_in: BuiltIn) -> Word {
    let uint = emitter.edit.type_int(32, false);
    match built_in {
        BuiltIn::WorkgroupId | BuiltIn::NumWorkgroups => emitter.edit.type_vector(uint, 3),
        BuiltIn::LocalInvocationIndex => uint,
        _ => uint,
    }
}

fn acquire_input(
    emitter: &mut Emitter,
    edit_decorations: &DecorationIndex,
    built_in: BuiltIn,
    entries: &[Word],
) -> Word {
    let existing = emitter
        .edit
        .module
        .types_global_values
        .iter()
        .filter(|instruction| instruction.class.opcode == Op::Variable)
        .filter_map(|instruction| instruction.result_id)
        .find(|variable| edit_decorations.built_in(*variable) == Some(built_in));
    if let Some(variable) = existing {
        append_interface(emitter.edit, entries, variable);
        return variable;
    }
    let pointee = builtin_type(emitter, built_in);
    let pointer = emitter.edit.type_pointer(StorageClass::Input, pointee);
    let variable = emitter
        .edit
        .add_global_variable(pointer, StorageClass::Input);
    emitter.edit.add_decoration(
        variable,
        Decoration::BuiltIn,
        vec![Operand::BuiltIn(built_in)],
    );
    append_interface(emitter.edit, entries, variable);
    variable
}

fn append_interface(edit: &mut EditModule, entries: &[Word], variable: Word) {
    for entry in entries {
        let Some(operands) = edit.entry_point_interface_mut(*entry) else {
            continue;
        };
        if operands
            .iter()
            .any(|operand| matches!(operand, Operand::IdRef(id) if *id == variable))
        {
            continue;
        }
        operands.push(Operand::IdRef(variable));
    }
}

struct GenContext<'a> {
    types: &'a TypeIndex,
    constants: &'a ConstantIndex,
    decorations: &'a DecorationIndex,
    interface: &'a MeshInterface,
    base_addr: Word,
    spec_id: u32,
    mesh_layout: MeshOutput,
    task_layout: Option<TaskOutput>,
    inputs: HashMap<BuiltIn, Word>,
    entries: Vec<Word>,
    relay_payload: Option<(Word, u32)>,
    table_bytes: u64,
}

impl<'a> GenContext<'a> {
    fn new(
        types: &'a TypeIndex,
        constants: &'a ConstantIndex,
        decorations: &'a DecorationIndex,
        interface: &'a MeshInterface,
        base_addr: Word,
        spec_id: u32,
    ) -> Self {
        GenContext {
            types,
            constants,
            decorations,
            interface,
            base_addr,
            spec_id,
            mesh_layout: MeshOutput {
                meshlet_stride: 0,
                counts_offset: 0,
                indices_offset: 0,
                indices_bytes: 0,
                vertex_data_offset: 0,
                primitive_data_offset: 0,
                indices_per_primitive: 0,
                max_vertices: 0,
                max_primitives: 0,
                vertex_slot: Vec::new(),
                primitive_slot: Vec::new(),
                index_slot: None,
                spec_id,
            },
            task_layout: None,
            inputs: HashMap::new(),
            entries: Vec::new(),
            relay_payload: None,
            table_bytes: 0,
        }
    }

    fn input(&mut self, emitter: &mut Emitter, built_in: BuiltIn) -> Word {
        if let Some(variable) = self.inputs.get(&built_in) {
            return *variable;
        }
        let variable = acquire_input(emitter, self.decorations, built_in, &self.entries);
        self.inputs.insert(built_in, variable);
        variable
    }

    fn generate_mesh(
        &mut self,
        emitter: &mut Emitter,
        scan: &Scan,
        insertions: &mut Insertions,
    ) -> Result<()> {
        self.entries = entry_functions(emitter.edit, ExecutionModel::MeshEXT);
        self.mesh_layout = assign_mesh_layout(self.interface, self.spec_id)?;
        let slot_offsets: HashMap<Word, u32> = self
            .mesh_layout
            .vertex_slot
            .iter()
            .chain(self.mesh_layout.primitive_slot.iter())
            .chain(self.mesh_layout.index_slot.iter())
            .map(|slot| (slot.variable, slot.offset))
            .collect();
        let meshlet_stride = self.mesh_layout.meshlet_stride;
        let out_slot = emit_out_slot(emitter);
        append_interface(emitter.edit, &self.entries, out_slot);
        let mut mirror_vars: HashMap<Word, (MirrorTree, u32)> = HashMap::new();
        let mut strides: Vec<(Word, u32)> = Vec::new();
        let mut offsets: Vec<(Word, u32, u32)> = Vec::new();
        for variable in &self.interface.output {
            let Some(slot_offset) = slot_offsets.get(&variable.id).copied() else {
                continue;
            };
            let array_shape = TypeShape::Array {
                element: Box::new(variable.element.clone()),
                length: variable.array_length,
                stride: variable.element_stride,
            };
            let mut builder = MirrorBuilder {
                types: self.types,
                strides: Vec::new(),
                offsets: Vec::new(),
            };
            let tree = builder.build(emitter, &array_shape, variable.array_type)?;
            strides.extend(builder.strides);
            offsets.extend(builder.offsets);
            mirror_vars.insert(variable.id, (tree, slot_offset));
        }
        emit_layout_decorations(emitter, strides, offsets);
        let entry_indexes: Vec<usize> = scan.entry.iter().map(|(_, index)| *index).collect();
        for (_, function_index) in &scan.entry {
            let pos = prologue_pos(emitter.edit, *function_index);
            let workgroup_id = self.input(emitter, BuiltIn::WorkgroupId);
            let num_workgroups = self.input(emitter, BuiltIn::NumWorkgroups);
            let instructions = match self.relay_payload {
                Some(payload) => emit_relay_prologue(
                    emitter,
                    workgroup_id,
                    num_workgroups,
                    out_slot,
                    self.base_addr,
                    meshlet_stride,
                    payload,
                    self.table_bytes,
                ),
                None => emit_flat_prologue(
                    emitter,
                    workgroup_id,
                    num_workgroups,
                    out_slot,
                    self.base_addr,
                    meshlet_stride,
                ),
            };
            insertions.before(pos.0, pos.1, pos.2, instructions);
        }
        let _ = entry_indexes;
        self.generate_events(emitter, scan, insertions, &mirror_vars, out_slot)
    }

    fn generate_events(
        &mut self,
        emitter: &mut Emitter,
        scan: &Scan,
        insertions: &mut Insertions,
        mirror_vars: &HashMap<Word, (MirrorTree, u32)>,
        out_slot: Word,
    ) -> Result<()> {
        let mut mirror_of: HashMap<Word, Word> = HashMap::new();
        for event in &scan.events {
            match event {
                Event::Chain { pos, result_id } => {
                    let chain = scan.chains.get(result_id).expect("chain def");
                    let instructions =
                        self.emit_mirror_chain(emitter, scan, chain, mirror_vars, out_slot)?;
                    if let Some(instructions) = instructions {
                        let mirror_id = instructions
                            .last()
                            .and_then(|instruction| instruction.result_id)
                            .expect("mirror chain id");
                        mirror_of.insert(*result_id, mirror_id);
                        insertions.after(pos.0, pos.1, pos.2, instructions);
                    }
                }
                Event::Store {
                    pos,
                    pointer,
                    object,
                } => {
                    let target = if mirror_vars.contains_key(pointer) {
                        MirrorTarget::Variable(*pointer)
                    } else if let Some(mirror_pointer) = mirror_of.get(pointer) {
                        MirrorTarget::Chain {
                            original: *pointer,
                            mirror: *mirror_pointer,
                        }
                    } else {
                        return Err(Error::UnmirrorableStore { variable: *pointer });
                    };
                    let instructions = self.emit_mirror_store(
                        emitter,
                        scan,
                        target,
                        *object,
                        mirror_vars,
                        out_slot,
                    )?;
                    insertions.before(pos.0, pos.1, pos.2, instructions);
                }
                Event::CopyMemory {
                    pos,
                    target,
                    source,
                } => {
                    if mirror_vars.contains_key(target) {
                        let instructions = self.emit_copy_variable_mirror(
                            emitter,
                            *target,
                            mirror_vars,
                            out_slot,
                            *source,
                        )?;
                        insertions.after(pos.0, pos.1, pos.2, instructions);
                        continue;
                    }
                    let mirror_pointer = mirror_of
                        .get(target)
                        .copied()
                        .ok_or(Error::UnmirrorableStore { variable: *target })?;
                    let instructions = self.emit_copy_mirror(
                        emitter,
                        scan,
                        *target,
                        mirror_pointer,
                        mirror_vars,
                        *source,
                    )?;
                    insertions.after(pos.0, pos.1, pos.2, instructions);
                }
                Event::SetMeshOutputs {
                    pos,
                    vertex_count,
                    primitive_count,
                } => {
                    let local_index = self.input(emitter, BuiltIn::LocalInvocationIndex);
                    let instructions = emit_counts_mirror(
                        emitter,
                        local_index,
                        out_slot,
                        *vertex_count,
                        *primitive_count,
                        MESH_COUNTS_OFFSET,
                    );
                    insertions.before(pos.0, pos.1, pos.2, instructions);
                }
                Event::EmitMeshTasks { .. } => {}
            }
        }
        Ok(())
    }

    fn emit_mirror_chain(
        &mut self,
        emitter: &mut Emitter,
        scan: &Scan,
        chain: &ChainDef,
        mirror_vars: &HashMap<Word, (MirrorTree, u32)>,
        out_slot: Word,
    ) -> Result<Option<Vec<Instruction>>> {
        let mut segments: Vec<&ChainDef> = Vec::new();
        let mut current = chain;
        loop {
            segments.push(current);
            match scan.chains.get(&current.base) {
                Some(parent) if !mirror_vars.contains_key(&current.base) => {
                    current = parent;
                }
                _ => break,
            }
            if segments.len() > 64 {
                return Err(Error::UnmirrorableStore {
                    variable: chain.base,
                });
            }
        }
        segments.reverse();
        let root = &segments[0];
        let Some((tree, slot_offset)) = mirror_vars.get(&root.base) else {
            return Ok(None);
        };
        let mut out = Vec::new();
        let base_pointer = emit_base_pointer(
            emitter,
            &mut out,
            out_slot,
            *slot_offset,
            tree.mirror_type(),
        );
        let variable_shape = self
            .interface
            .output
            .iter()
            .find(|entry| entry.id == root.base)
            .ok_or(Error::UnmirrorableStore {
                variable: root.base,
            })?;
        let mut node = tree.clone();
        let mut pointer = base_pointer;
        let mut original_type = variable_shape.array_type;
        for segment in segments {
            for index in &segment.indices {
                let (next_node, next_type) =
                    descend_mirror(&node, original_type, *index, self.types, self.constants)?;
                let pointer_type = emitter
                    .edit
                    .type_pointer(StorageClass::PhysicalStorageBuffer, next_node.mirror_type());
                pointer = emitter.access_chain(&mut out, pointer_type, pointer, &[*index]);
                node = next_node;
                original_type = next_type;
            }
        }
        let _ = pointer;
        if out.is_empty() {
            return Ok(None);
        }
        Ok(Some(out))
    }

    fn emit_mirror_store(
        &mut self,
        emitter: &mut Emitter,
        scan: &Scan,
        target: MirrorTarget,
        object: Word,
        mirror_vars: &HashMap<Word, (MirrorTree, u32)>,
        out_slot: Word,
    ) -> Result<Vec<Instruction>> {
        let (mirror_pointer, node, shape, original_type) = match target {
            MirrorTarget::Variable(variable) => {
                let (tree, slot_offset) = mirror_vars
                    .get(&variable)
                    .ok_or(Error::UnmirrorableStore { variable })?;
                let mut out = Vec::new();
                let pointer = emit_base_pointer(
                    emitter,
                    &mut out,
                    out_slot,
                    *slot_offset,
                    tree.mirror_type(),
                );
                let variable_shape = self
                    .interface
                    .output
                    .iter()
                    .find(|entry| entry.id == variable)
                    .ok_or(Error::UnmirrorableStore { variable })?;
                let array_shape = TypeShape::Array {
                    element: Box::new(variable_shape.element.clone()),
                    length: variable_shape.array_length,
                    stride: variable_shape.element_stride,
                };
                let mut instructions = out;
                self.emit_store_tree(
                    emitter,
                    &mut instructions,
                    pointer,
                    object,
                    tree,
                    &array_shape,
                    variable_shape.array_type,
                )?;
                return Ok(instructions);
            }
            MirrorTarget::Chain { original, mirror } => {
                let chain = scan
                    .chains
                    .get(&original)
                    .ok_or(Error::UnmirrorableStore { variable: original })?;
                let (node, shape, original_type) =
                    self.resolve_chain_type(scan, chain, mirror_vars)?;
                (mirror, node, shape, original_type)
            }
        };
        let mut instructions = Vec::new();
        self.emit_store_tree(
            emitter,
            &mut instructions,
            mirror_pointer,
            object,
            &node,
            &shape,
            original_type,
        )?;
        Ok(instructions)
    }

    fn resolve_chain_type(
        &self,
        scan: &Scan,
        chain: &ChainDef,
        mirror_vars: &HashMap<Word, (MirrorTree, u32)>,
    ) -> Result<(MirrorTree, TypeShape, Word)> {
        let mut segments: Vec<&ChainDef> = Vec::new();
        let mut current = chain;
        loop {
            segments.push(current);
            match scan.chains.get(&current.base) {
                Some(parent) if !mirror_vars.contains_key(&current.base) => {
                    current = parent;
                }
                _ => break,
            }
            if segments.len() > 64 {
                return Err(Error::UnmirrorableStore {
                    variable: chain.base,
                });
            }
        }
        segments.reverse();
        let root = segments[0];
        let (tree, _) = mirror_vars
            .get(&root.base)
            .ok_or(Error::UnmirrorableStore {
                variable: root.base,
            })?;
        let variable_shape = self
            .interface
            .output
            .iter()
            .find(|entry| entry.id == root.base)
            .ok_or(Error::UnmirrorableStore {
                variable: root.base,
            })?;
        let mut shape = TypeShape::Array {
            element: Box::new(variable_shape.element.clone()),
            length: variable_shape.array_length,
            stride: variable_shape.element_stride,
        };
        let mut node = tree.clone();
        let mut original_type = variable_shape.array_type;
        for segment in segments {
            for index in &segment.indices {
                let (next_node, next_type) =
                    descend_mirror(&node, original_type, *index, self.types, self.constants)?;
                shape = match descend_shape(
                    &shape,
                    original_type,
                    *index,
                    self.types,
                    self.constants,
                ) {
                    Some(shape) => shape,
                    None => {
                        return Err(Error::UnmirrorableStore {
                            variable: root.base,
                        });
                    }
                };
                node = next_node.clone();
                original_type = next_type;
            }
        }
        Ok((node, shape, original_type))
    }

    fn emit_store_tree(
        &mut self,
        emitter: &mut Emitter,
        out: &mut Vec<Instruction>,
        mirror_pointer: Word,
        object: Word,
        node: &MirrorTree,
        shape: &TypeShape,
        original_type: Word,
    ) -> Result<()> {
        match (node, shape) {
            (
                MirrorTree::Leaf {
                    mirror: mirror_leaf,
                    ..
                },
                TypeShape::Scalar(_) | TypeShape::Vector { .. },
            ) => {
                let leaf_shape = match shape {
                    TypeShape::Scalar(scalar) => LeafKind::Scalar(*scalar),
                    TypeShape::Vector { scalar, count } => LeafKind::Vector {
                        scalar: *scalar,
                        count: *count,
                    },
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                let object =
                    self.convert_bool_value(emitter, out, object, leaf_shape, *mirror_leaf)?;
                emitter.store_aligned(out, mirror_pointer, object, leaf_shape.align());
                Ok(())
            }
            (MirrorTree::Matrix { column, count, .. }, TypeShape::Matrix { .. }) => {
                let column_shape = match shape {
                    TypeShape::Matrix {
                        scalar, row_count, ..
                    } => TypeShape::Vector {
                        scalar: *scalar,
                        count: *row_count,
                    },
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                let original_column = match self.types.node(original_type).cloned() {
                    Some(TypeNode::Matrix { column, .. }) => column,
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                for index in 0..*count {
                    let index_constant = emitter.c32(index);
                    let child_pointer_type = emitter
                        .edit
                        .type_pointer(StorageClass::PhysicalStorageBuffer, column.mirror_type());
                    let child_pointer = emitter.access_chain(
                        out,
                        child_pointer_type,
                        mirror_pointer,
                        &[index_constant],
                    );
                    let child_object = emitter.append(
                        out,
                        Op::CompositeExtract,
                        original_column,
                        vec![Operand::IdRef(object), Operand::LiteralBit32(index)],
                    );
                    self.emit_store_tree(
                        emitter,
                        out,
                        child_pointer,
                        child_object,
                        column,
                        &column_shape,
                        original_column,
                    )?;
                }
                Ok(())
            }
            (
                MirrorTree::Array {
                    element, length, ..
                },
                TypeShape::Array {
                    element: element_shape,
                    length: shape_length,
                    ..
                },
            ) => {
                if length != shape_length {
                    return Err(Error::UnmirrorableType {
                        type_id: original_type,
                    });
                }
                let original_element = match self.types.node(original_type).cloned() {
                    Some(TypeNode::Array { element, .. }) => element,
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                for index in 0..*length {
                    let index_constant = emitter.c32(index);
                    let child_pointer_type = emitter
                        .edit
                        .type_pointer(StorageClass::PhysicalStorageBuffer, element.mirror_type());
                    let child_pointer = emitter.access_chain(
                        out,
                        child_pointer_type,
                        mirror_pointer,
                        &[index_constant],
                    );
                    let child_object = emitter.append(
                        out,
                        Op::CompositeExtract,
                        original_element,
                        vec![Operand::IdRef(object), Operand::LiteralBit32(index)],
                    );
                    self.emit_store_tree(
                        emitter,
                        out,
                        child_pointer,
                        child_object,
                        element,
                        element_shape,
                        original_element,
                    )?;
                }
                Ok(())
            }
            (MirrorTree::Struct { member, .. }, TypeShape::Struct { member: shapes, .. }) => {
                if member.len() != shapes.len() {
                    return Err(Error::UnmirrorableType {
                        type_id: original_type,
                    });
                }
                let original_members = match self.types.node(original_type).cloned() {
                    Some(TypeNode::Struct { members }) => members,
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                for (index, (child_node, child_shape)) in
                    member.iter().zip(shapes.iter()).enumerate()
                {
                    let index_constant = emitter.c32(index as u32);
                    let child_pointer_type = emitter.edit.type_pointer(
                        StorageClass::PhysicalStorageBuffer,
                        child_node.mirror_type(),
                    );
                    let child_pointer = emitter.access_chain(
                        out,
                        child_pointer_type,
                        mirror_pointer,
                        &[index_constant],
                    );
                    let original_member = original_members[index];
                    let child_object = emitter.append(
                        out,
                        Op::CompositeExtract,
                        original_member,
                        vec![Operand::IdRef(object), Operand::LiteralBit32(index as u32)],
                    );
                    self.emit_store_tree(
                        emitter,
                        out,
                        child_pointer,
                        child_object,
                        child_node,
                        &child_shape.shape,
                        original_member,
                    )?;
                }
                Ok(())
            }
            _ => Err(Error::UnmirrorableType {
                type_id: original_type,
            }),
        }
    }

    fn convert_bool_value(
        &mut self,
        emitter: &mut Emitter,
        out: &mut Vec<Instruction>,
        object: Word,
        leaf: LeafKind,
        mirror_leaf: Word,
    ) -> Result<Word> {
        let scalar = leaf.scalar();
        if scalar.kind != ScalarKind::Bool {
            return Ok(object);
        }
        let uint = emitter.uint();
        let zero = emitter.c32(0);
        let one = emitter.c32(1);
        match leaf {
            LeafKind::Scalar(_) => Ok(emitter.append(
                out,
                Op::Select,
                uint,
                vec![
                    Operand::IdRef(object),
                    Operand::IdRef(one),
                    Operand::IdRef(zero),
                ],
            )),
            LeafKind::Vector { count, .. } => {
                let mut components = Vec::with_capacity(count as usize);
                for index in 0..count {
                    let boolean = emitter.boolean();
                    let component = emitter.append(
                        out,
                        Op::CompositeExtract,
                        boolean,
                        vec![Operand::IdRef(object), Operand::LiteralBit32(index)],
                    );
                    let converted = emitter.append(
                        out,
                        Op::Select,
                        uint,
                        vec![
                            Operand::IdRef(component),
                            Operand::IdRef(one),
                            Operand::IdRef(zero),
                        ],
                    );
                    components.push(converted);
                }
                let mut operands = vec![];
                operands.extend(components.iter().map(|id| Operand::IdRef(*id)));
                Ok(emitter.append(out, Op::CompositeConstruct, mirror_leaf, operands))
            }
        }
    }

    fn emit_copy_variable_mirror(
        &mut self,
        emitter: &mut Emitter,
        target: Word,
        mirror_vars: &HashMap<Word, (MirrorTree, u32)>,
        out_slot: Word,
        source: Word,
    ) -> Result<Vec<Instruction>> {
        let (tree, slot_offset) = mirror_vars
            .get(&target)
            .ok_or(Error::UnmirrorableStore { variable: target })?;
        let variable_shape = self
            .interface
            .output
            .iter()
            .find(|entry| entry.id == target)
            .ok_or(Error::UnmirrorableStore { variable: target })?;
        let original_type = variable_shape.array_type;
        let source_pointee = pointer_pointee_var(self.types, source)
            .ok_or(Error::UnmirrorableStore { variable: target })?;
        if source_pointee != original_type {
            return Err(Error::UnmirrorableStore { variable: target });
        }
        let mut instructions = Vec::new();
        let mirror_pointer = emit_base_pointer(
            emitter,
            &mut instructions,
            out_slot,
            *slot_offset,
            tree.mirror_type(),
        );
        let object = emitter.append(
            &mut instructions,
            Op::Load,
            original_type,
            vec![Operand::IdRef(target)],
        );
        let array_shape = TypeShape::Array {
            element: Box::new(variable_shape.element.clone()),
            length: variable_shape.array_length,
            stride: variable_shape.element_stride,
        };
        self.emit_store_tree(
            emitter,
            &mut instructions,
            mirror_pointer,
            object,
            tree,
            &array_shape,
            original_type,
        )?;
        Ok(instructions)
    }

    fn emit_copy_mirror(
        &mut self,
        emitter: &mut Emitter,
        scan: &Scan,
        target: Word,
        mirror_pointer: Word,
        mirror_vars: &HashMap<Word, (MirrorTree, u32)>,
        source: Word,
    ) -> Result<Vec<Instruction>> {
        let chain = scan
            .chains
            .get(&target)
            .ok_or(Error::UnmirrorableStore { variable: target })?;
        let (node, shape, original_type) = self.resolve_chain_type(scan, chain, mirror_vars)?;
        let source_pointee = pointer_pointee(self.types, scan, self.constants, source)
            .ok_or(Error::UnmirrorableStore { variable: target })?;
        if source_pointee != original_type {
            return Err(Error::UnmirrorableStore { variable: target });
        }
        let mut instructions = Vec::new();
        let object = emitter.append(
            &mut instructions,
            Op::Load,
            original_type,
            vec![Operand::IdRef(target)],
        );
        self.emit_store_tree(
            emitter,
            &mut instructions,
            mirror_pointer,
            object,
            &node,
            &shape,
            original_type,
        )?;
        Ok(instructions)
    }

    fn generate_task(
        &mut self,
        emitter: &mut Emitter,
        scan: &Scan,
        insertions: &mut Insertions,
    ) -> Result<()> {
        self.entries = entry_functions(emitter.edit, ExecutionModel::TaskEXT);
        let payload_bytes = self
            .interface
            .payload
            .as_ref()
            .map(|payload| payload.shape.size())
            .unwrap_or(0);
        let payload_leaf = match self.interface.payload.as_ref() {
            Some(payload) => collect_leaves(&payload.shape)?,
            None => Vec::new(),
        };
        let slot_stride = TASK_PAYLOAD_OFFSET
            .checked_add(align16(payload_bytes).ok_or(Error::LayoutOverflow)?)
            .ok_or(Error::LayoutOverflow)?;
        self.task_layout = Some(TaskOutput {
            slot_stride,
            counts_offset: TASK_COUNTS_OFFSET,
            payload_offset: TASK_PAYLOAD_OFFSET,
            payload_bytes,
            payload_leaf,
            spec_id: self.spec_id,
        });
        let out_slot = emit_out_slot(emitter);
        append_interface(emitter.edit, &self.entries, out_slot);
        for (_, function_index) in &scan.entry {
            let pos = prologue_pos(emitter.edit, *function_index);
            let workgroup_id = self.input(emitter, BuiltIn::WorkgroupId);
            let num_workgroups = self.input(emitter, BuiltIn::NumWorkgroups);
            let instructions = emit_flat_prologue(
                emitter,
                workgroup_id,
                num_workgroups,
                out_slot,
                self.base_addr,
                slot_stride,
            );
            insertions.before(pos.0, pos.1, pos.2, instructions);
        }
        let payload_mirror = match self.interface.payload.as_ref() {
            Some(payload) => {
                let mut builder = MirrorBuilder {
                    types: self.types,
                    strides: Vec::new(),
                    offsets: Vec::new(),
                };
                let tree = builder.build(emitter, &payload.shape, payload.type_id)?;
                emit_layout_decorations(emitter, builder.strides, builder.offsets);
                Some(tree)
            }
            None => None,
        };
        for event in &scan.events {
            if let Event::EmitMeshTasks {
                pos,
                counts,
                payload,
            } = event
            {
                let local_index = self.input(emitter, BuiltIn::LocalInvocationIndex);
                let instructions = self.emit_task_mirror(
                    emitter,
                    local_index,
                    out_slot,
                    counts,
                    *payload,
                    payload_mirror.as_ref(),
                )?;
                insertions.before(pos.0, pos.1, pos.2, instructions);
            }
        }
        Ok(())
    }

    fn emit_task_mirror(
        &mut self,
        emitter: &mut Emitter,
        local_index: Word,
        out_slot: Word,
        counts: &[Word; 3],
        payload: Option<Word>,
        payload_mirror: Option<&MirrorTree>,
    ) -> Result<Vec<Instruction>> {
        let mut out = Vec::new();
        let uint = emitter.uint();
        let zero = emitter.c32(0);
        let lane = emitter.load_u32(&mut out, local_index);
        let boolean = emitter.boolean();
        let is_first = emitter.append(
            &mut out,
            Op::IEqual,
            boolean,
            vec![Operand::IdRef(lane), Operand::IdRef(zero)],
        );
        let zero64 = emitter.c64(0);
        let scratch64 = emitter.c64(16);
        let ulong = emitter.ulong();
        let count_offset = emitter.append(
            &mut out,
            Op::Select,
            ulong,
            vec![
                Operand::IdRef(is_first),
                Operand::IdRef(zero64),
                Operand::IdRef(scratch64),
            ],
        );
        let base = emitter.append(&mut out, Op::Load, ulong, vec![Operand::IdRef(out_slot)]);
        let count_addr = emitter.iadd_u64(&mut out, base, count_offset);
        let uvec3 = emitter.edit.type_vector(uint, 3);
        let counts_composite = emitter.append(
            &mut out,
            Op::CompositeConstruct,
            uvec3,
            vec![
                Operand::IdRef(counts[0]),
                Operand::IdRef(counts[1]),
                Operand::IdRef(counts[2]),
            ],
        );
        let ptr_uvec3 = emitter
            .edit
            .type_pointer(StorageClass::PhysicalStorageBuffer, uvec3);
        let count_pointer = emitter.convert_ptr(&mut out, ptr_uvec3, count_addr);
        emitter.store_aligned(&mut out, count_pointer, counts_composite, 4);
        if let (Some(payload_variable), Some(tree)) = (payload, payload_mirror) {
            let Some(payload_shape) = self.interface.payload.as_ref() else {
                return Err(Error::UnmirrorableStore {
                    variable: payload_variable,
                });
            };
            if payload_shape.variable != payload_variable {
                return Err(Error::UnmirrorableStore {
                    variable: payload_variable,
                });
            }
            let payload_addr_offset = emitter.c64(u64::from(TASK_PAYLOAD_OFFSET));
            let payload_addr = emitter.iadd_u64(&mut out, base, payload_addr_offset);
            let payload_pointer_type = emitter
                .edit
                .type_pointer(StorageClass::PhysicalStorageBuffer, tree.mirror_type());
            let payload_pointer = emitter.convert_ptr(&mut out, payload_pointer_type, payload_addr);
            let shape = payload_shape.shape.clone();
            let type_id = payload_shape.type_id;
            self.emit_copy_tree(
                emitter,
                &mut out,
                payload_variable,
                payload_pointer,
                tree,
                &shape,
                type_id,
            )?;
        }
        Ok(out)
    }

    fn emit_copy_tree(
        &mut self,
        emitter: &mut Emitter,
        out: &mut Vec<Instruction>,
        source_pointer: Word,
        mirror_pointer: Word,
        node: &MirrorTree,
        shape: &TypeShape,
        original_type: Word,
    ) -> Result<()> {
        match (node, shape) {
            (
                MirrorTree::Leaf {
                    mirror: mirror_leaf,
                    ..
                },
                TypeShape::Scalar(_) | TypeShape::Vector { .. },
            ) => {
                let leaf_shape = match shape {
                    TypeShape::Scalar(scalar) => LeafKind::Scalar(*scalar),
                    TypeShape::Vector { scalar, count } => LeafKind::Vector {
                        scalar: *scalar,
                        count: *count,
                    },
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                let value = emitter.append(
                    out,
                    Op::Load,
                    original_type,
                    vec![Operand::IdRef(source_pointer)],
                );
                let value =
                    self.convert_bool_value(emitter, out, value, leaf_shape, *mirror_leaf)?;
                emitter.store_aligned(out, mirror_pointer, value, leaf_shape.align());
                Ok(())
            }
            (MirrorTree::Matrix { column, count, .. }, TypeShape::Matrix { .. }) => {
                let column_shape = match shape {
                    TypeShape::Matrix {
                        scalar, row_count, ..
                    } => TypeShape::Vector {
                        scalar: *scalar,
                        count: *row_count,
                    },
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                let original_column = match self.types.node(original_type).cloned() {
                    Some(TypeNode::Matrix { column, .. }) => column,
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                let column_pointer_type = emitter
                    .edit
                    .type_pointer(StorageClass::TaskPayloadWorkgroupEXT, original_column);
                for index in 0..*count {
                    let index_constant = emitter.c32(index);
                    let child_source = emitter.access_chain(
                        out,
                        column_pointer_type,
                        source_pointer,
                        &[index_constant],
                    );
                    let child_pointer_type = emitter
                        .edit
                        .type_pointer(StorageClass::PhysicalStorageBuffer, column.mirror_type());
                    let child_pointer = emitter.access_chain(
                        out,
                        child_pointer_type,
                        mirror_pointer,
                        &[index_constant],
                    );
                    self.emit_copy_tree(
                        emitter,
                        out,
                        child_source,
                        child_pointer,
                        column,
                        &column_shape,
                        original_column,
                    )?;
                }
                Ok(())
            }
            (
                MirrorTree::Array {
                    element, length, ..
                },
                TypeShape::Array {
                    element: element_shape,
                    ..
                },
            ) => {
                let original_element = match self.types.node(original_type).cloned() {
                    Some(TypeNode::Array { element, .. }) => element,
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                let element_pointer_type = emitter
                    .edit
                    .type_pointer(StorageClass::TaskPayloadWorkgroupEXT, original_element);
                for index in 0..*length {
                    let index_constant = emitter.c32(index);
                    let child_source = emitter.access_chain(
                        out,
                        element_pointer_type,
                        source_pointer,
                        &[index_constant],
                    );
                    let child_pointer_type = emitter
                        .edit
                        .type_pointer(StorageClass::PhysicalStorageBuffer, element.mirror_type());
                    let child_pointer = emitter.access_chain(
                        out,
                        child_pointer_type,
                        mirror_pointer,
                        &[index_constant],
                    );
                    self.emit_copy_tree(
                        emitter,
                        out,
                        child_source,
                        child_pointer,
                        element,
                        element_shape,
                        original_element,
                    )?;
                }
                Ok(())
            }
            (MirrorTree::Struct { member, .. }, TypeShape::Struct { member: shapes, .. }) => {
                if member.len() != shapes.len() {
                    return Err(Error::UnmirrorableType {
                        type_id: original_type,
                    });
                }
                let original_members = match self.types.node(original_type).cloned() {
                    Some(TypeNode::Struct { members }) => members,
                    _ => {
                        return Err(Error::UnmirrorableType {
                            type_id: original_type,
                        });
                    }
                };
                for (index, (child_node, child_shape)) in
                    member.iter().zip(shapes.iter()).enumerate()
                {
                    let original_member = original_members[index];
                    let member_pointer_type = emitter
                        .edit
                        .type_pointer(StorageClass::TaskPayloadWorkgroupEXT, original_member);
                    let index_constant = emitter.c32(index as u32);
                    let child_source = emitter.access_chain(
                        out,
                        member_pointer_type,
                        source_pointer,
                        &[index_constant],
                    );
                    let child_pointer_type = emitter.edit.type_pointer(
                        StorageClass::PhysicalStorageBuffer,
                        child_node.mirror_type(),
                    );
                    let child_pointer = emitter.access_chain(
                        out,
                        child_pointer_type,
                        mirror_pointer,
                        &[index_constant],
                    );
                    self.emit_copy_tree(
                        emitter,
                        out,
                        child_source,
                        child_pointer,
                        child_node,
                        &child_shape.shape,
                        original_member,
                    )?;
                }
                Ok(())
            }
            _ => Err(Error::UnmirrorableType {
                type_id: original_type,
            }),
        }
    }
}

enum MirrorTarget {
    Variable(Word),
    Chain { original: Word, mirror: Word },
}

fn emit_out_slot(emitter: &mut Emitter) -> Word {
    let ulong = emitter.edit.type_int(64, false);
    let pointer = emitter.edit.type_pointer(StorageClass::Private, ulong);
    emitter
        .edit
        .add_global_variable(pointer, StorageClass::Private)
}

fn emit_base_pointer(
    emitter: &mut Emitter,
    out: &mut Vec<Instruction>,
    out_slot: Word,
    slot_offset: u32,
    array_type: Word,
) -> Word {
    let ulong = emitter.ulong();
    let base = emitter.append(out, Op::Load, ulong, vec![Operand::IdRef(out_slot)]);
    let pointer = if slot_offset == 0 {
        base
    } else {
        let offset = emitter.c64(u64::from(slot_offset));
        emitter.iadd_u64(out, base, offset)
    };
    let pointer_type = emitter
        .edit
        .type_pointer(StorageClass::PhysicalStorageBuffer, array_type);
    emitter.convert_ptr(out, pointer_type, pointer)
}

fn emit_flat_prologue(
    emitter: &mut Emitter,
    workgroup_id: Word,
    num_workgroups: Word,
    out_slot: Word,
    base_addr: Word,
    stride: u32,
) -> Vec<Instruction> {
    let mut out = Vec::new();
    let uint = emitter.edit.type_int(32, false);
    let uvec3 = emitter.edit.type_vector(uint, 3);
    let groups = emitter.append(
        &mut out,
        Op::Load,
        uvec3,
        vec![Operand::IdRef(workgroup_id)],
    );
    let dims = emitter.append(
        &mut out,
        Op::Load,
        uvec3,
        vec![Operand::IdRef(num_workgroups)],
    );
    let xsize = emitter.extract_u32(&mut out, dims, 0);
    let ysize = emitter.extract_u32(&mut out, dims, 1);
    let x = emitter.extract_u32(&mut out, groups, 0);
    let y = emitter.extract_u32(&mut out, groups, 1);
    let z = emitter.extract_u32(&mut out, groups, 2);
    let xy = emitter.imul_u32(&mut out, xsize, ysize);
    let yflat = emitter.imul_u32(&mut out, y, xsize);
    let zflat = emitter.imul_u32(&mut out, z, xy);
    let flat = emitter.iadd_u32(&mut out, x, yflat);
    let flat = emitter.iadd_u32(&mut out, flat, zflat);
    let index64 = emitter.uconvert_u64(&mut out, flat);
    let stride64 = emitter.c64(u64::from(stride));
    let scaled = emitter.imul_u64(&mut out, stride64, index64);
    let ulong = emitter.ulong();
    let address = emitter.append(
        &mut out,
        Op::IAdd,
        ulong,
        vec![Operand::IdRef(base_addr), Operand::IdRef(scaled)],
    );
    out.push(inst(
        Op::Store,
        None,
        None,
        vec![Operand::IdRef(out_slot), Operand::IdRef(address)],
    ));
    out
}

fn emit_relay_prologue(
    emitter: &mut Emitter,
    workgroup_id: Word,
    num_workgroups: Word,
    out_slot: Word,
    base_addr: Word,
    stride: u32,
    payload: (Word, u32),
    table_bytes: u64,
) -> Vec<Instruction> {
    let mut out = Vec::new();
    let uint = emitter.edit.type_int(32, false);
    let uvec3 = emitter.edit.type_vector(uint, 3);
    let groups = emitter.append(
        &mut out,
        Op::Load,
        uvec3,
        vec![Operand::IdRef(workgroup_id)],
    );
    let dims = emitter.append(
        &mut out,
        Op::Load,
        uvec3,
        vec![Operand::IdRef(num_workgroups)],
    );
    let xsize = emitter.extract_u32(&mut out, dims, 0);
    let ysize = emitter.extract_u32(&mut out, dims, 1);
    let x = emitter.extract_u32(&mut out, groups, 0);
    let y = emitter.extract_u32(&mut out, groups, 1);
    let z = emitter.extract_u32(&mut out, groups, 2);
    let xy = emitter.imul_u32(&mut out, xsize, ysize);
    let yflat = emitter.imul_u32(&mut out, y, xsize);
    let zflat = emitter.imul_u32(&mut out, z, xy);
    let flat = emitter.iadd_u32(&mut out, x, yflat);
    let flat = emitter.iadd_u32(&mut out, flat, zflat);
    let (payload_variable, meta_member) = payload;
    let ulong = emitter.ulong();
    let member = emitter.c32(meta_member);
    let meta_pointer_type = emitter
        .edit
        .type_pointer(StorageClass::TaskPayloadWorkgroupEXT, uint);
    let meta_pointer =
        emitter.access_chain(&mut out, meta_pointer_type, payload_variable, &[member]);
    let parent = emitter.append(&mut out, Op::Load, uint, vec![Operand::IdRef(meta_pointer)]);
    let parent64 = emitter.uconvert_u64(&mut out, parent);
    let four64 = emitter.c64(4);
    let scaled_parent = emitter.imul_u64(&mut out, parent64, four64);
    let table_address = emitter.append(
        &mut out,
        Op::IAdd,
        ulong,
        vec![Operand::IdRef(base_addr), Operand::IdRef(scaled_parent)],
    );
    let table_pointer_type = emitter
        .edit
        .type_pointer(StorageClass::PhysicalStorageBuffer, uint);
    let table_pointer = emitter.convert_ptr(&mut out, table_pointer_type, table_address);
    let region32 = emitter.id();
    out.push(inst(
        Op::Load,
        Some(uint),
        Some(region32),
        vec![
            Operand::IdRef(table_pointer),
            Operand::MemoryAccess(MemoryAccess::ALIGNED),
            Operand::LiteralBit32(4),
        ],
    ));
    let region = emitter.uconvert_u64(&mut out, region32);
    let index64 = emitter.uconvert_u64(&mut out, flat);
    let stride64 = emitter.c64(u64::from(stride));
    let scaled = emitter.imul_u64(&mut out, stride64, index64);
    let table_offset = emitter.c64(table_bytes);
    let with_table = emitter.append(
        &mut out,
        Op::IAdd,
        ulong,
        vec![Operand::IdRef(region), Operand::IdRef(table_offset)],
    );
    let base_plus_region = emitter.append(
        &mut out,
        Op::IAdd,
        ulong,
        vec![Operand::IdRef(base_addr), Operand::IdRef(with_table)],
    );
    let address = emitter.append(
        &mut out,
        Op::IAdd,
        ulong,
        vec![Operand::IdRef(base_plus_region), Operand::IdRef(scaled)],
    );
    out.push(inst(
        Op::Store,
        None,
        None,
        vec![Operand::IdRef(out_slot), Operand::IdRef(address)],
    ));
    out
}

fn flat_workgroup(emitter: &mut Emitter, out: &mut Vec<Instruction>, entries: &[Word]) -> Word {
    let decorations = DecorationIndex::collect(&emitter.edit.module);
    let workgroup_id = acquire_input(emitter, &decorations, BuiltIn::WorkgroupId, entries);
    let num_workgroups = acquire_input(emitter, &decorations, BuiltIn::NumWorkgroups, entries);
    let uint = emitter.edit.type_int(32, false);
    let uvec3 = emitter.edit.type_vector(uint, 3);
    let groups = emitter.append(out, Op::Load, uvec3, vec![Operand::IdRef(workgroup_id)]);
    let dims = emitter.append(out, Op::Load, uvec3, vec![Operand::IdRef(num_workgroups)]);
    let xsize = emitter.extract_u32(out, dims, 0);
    let ysize = emitter.extract_u32(out, dims, 1);
    let x = emitter.extract_u32(out, groups, 0);
    let y = emitter.extract_u32(out, groups, 1);
    let z = emitter.extract_u32(out, groups, 2);
    let xy = emitter.imul_u32(out, xsize, ysize);
    let yflat = emitter.imul_u32(out, y, xsize);
    let zflat = emitter.imul_u32(out, z, xy);
    let flat = emitter.iadd_u32(out, x, yflat);
    emitter.iadd_u32(out, flat, zflat)
}

struct EmitSite {
    function: usize,
    block: usize,
    instruction: usize,
    payload: Option<Word>,
}

fn relay_wrapper_type(edit: &mut EditModule, inner: Option<Word>) -> Word {
    let uint = edit.type_int(32, false);
    match inner {
        Some(inner) => edit.fresh_struct(&[uint, inner]),
        None => edit.fresh_struct(&[uint]),
    }
}

fn emit_sites(module: &rspirv::dr::Module) -> Vec<EmitSite> {
    let mut sites = Vec::new();
    for (function_index, function) in module.functions.iter().enumerate() {
        for (block_index, block) in function.blocks.iter().enumerate() {
            for (instruction_index, instruction) in block.instructions.iter().enumerate() {
                if instruction.class.opcode != Op::EmitMeshTasksEXT {
                    continue;
                }
                let operands: Vec<Word> = instruction.operands.iter().filter_map(id_ref).collect();
                if operands.len() < 3 {
                    continue;
                }
                sites.push(EmitSite {
                    function: function_index,
                    block: block_index,
                    instruction: instruction_index,
                    payload: operands.get(3).copied(),
                });
            }
        }
    }
    sites
}

fn payload_variable_type(
    module: &rspirv::dr::Module,
    types: &TypeIndex,
    variable: Word,
) -> Result<Word> {
    let Some((pointer_type, storage)) = types.variables.get(&variable) else {
        return Err(Error::PointerEscapes { pointer: variable });
    };
    if *storage != StorageClass::TaskPayloadWorkgroupEXT {
        return Err(Error::PointerEscapes { pointer: variable });
    }
    let pointee = types
        .pointee(*pointer_type)
        .ok_or(Error::UntransferablePayload {
            type_id: *pointer_type,
        })?;
    let _ = module;
    Ok(pointee)
}

fn rewrite_task_relay(edit: &mut EditModule) -> Result<()> {
    let types = TypeIndex::collect(&edit.module);
    let sites = emit_sites(&edit.module);
    if sites.is_empty() {
        return Ok(());
    }
    if sites.len() > 1 {
        return Err(Error::MultipleEmits {
            count: sites.len() as u32,
        });
    }
    let site = &sites[0];
    let entries = entry_functions(edit, ExecutionModel::TaskEXT);
    let uint;
    let wrapper;
    let payload_copy;
    {
        let mut emitter = Emitter::new(edit);
        uint = emitter.uint();
        let inner = match site.payload {
            Some(variable) => {
                let pointee = payload_variable_type(&emitter.edit.module, &types, variable)?;
                Some((variable, pointee))
            }
            None => None,
        };
        wrapper = relay_wrapper_type(emitter.edit, inner.map(|(_, pointee)| pointee));
        payload_copy = inner;
    }
    let wrapper_pointer = edit.type_pointer(StorageClass::TaskPayloadWorkgroupEXT, wrapper);
    let relay_variable =
        edit.add_global_variable(wrapper_pointer, StorageClass::TaskPayloadWorkgroupEXT);
    let original_payload = site.payload;
    for entry in &entries {
        let Some(operands) = edit.entry_point_interface_mut(*entry) else {
            continue;
        };
        if let Some(original) = original_payload {
            for operand in operands.iter_mut() {
                if matches!(operand, Operand::IdRef(id) if *id == original) {
                    *operand = Operand::IdRef(relay_variable);
                }
            }
        }
        if !operands
            .iter()
            .any(|operand| matches!(operand, Operand::IdRef(id) if *id == relay_variable))
        {
            operands.push(Operand::IdRef(relay_variable));
        }
    }
    if let Some((variable, pointee)) = payload_copy {
        let _ = pointee;
        let inner_index = edit.constant_u32(1);
        rewrite_task_payload_redirect(edit, variable, relay_variable, inner_index)?;
    }
    let mut emitter = Emitter::new(edit);
    let mut instructions = Vec::new();
    let flat = flat_workgroup(&mut emitter, &mut instructions, &entries);
    let member = emitter.c32(0);
    let meta_pointer_type = emitter
        .edit
        .type_pointer(StorageClass::TaskPayloadWorkgroupEXT, uint);
    let meta_pointer = emitter.access_chain(
        &mut instructions,
        meta_pointer_type,
        relay_variable,
        &[member],
    );
    instructions.push(inst(
        Op::Store,
        None,
        None,
        vec![Operand::IdRef(meta_pointer), Operand::IdRef(flat)],
    ));
    let function = &mut emitter.edit.module.functions[site.function];
    let block = &mut function.blocks[site.block];
    let emit = block.instructions.remove(site.instruction);
    let mut operands: Vec<Operand> = emit.operands.iter().take(3).cloned().collect();
    operands.push(Operand::IdRef(relay_variable));
    let rewritten = inst(Op::EmitMeshTasksEXT, None, None, operands);
    let mut merged = instructions;
    merged.push(rewritten);
    let mut rebuilt: Vec<Instruction> = Vec::with_capacity(block.instructions.len() + merged.len());
    rebuilt.extend(block.instructions.drain(..site.instruction));
    rebuilt.extend(merged);
    rebuilt.append(&mut block.instructions);
    block.instructions = rebuilt;
    Ok(())
}

fn rewrite_task_payload_redirect(
    edit: &mut EditModule,
    original: Word,
    relay: Word,
    inner_index: Word,
) -> Result<()> {
    for function in edit.module.functions.iter_mut() {
        for block in function.blocks.iter_mut() {
            for instruction in block.instructions.iter_mut() {
                match instruction.class.opcode {
                    Op::AccessChain | Op::InBoundsAccessChain => {
                        if matches!(
                            instruction.operands.first(),
                            Some(Operand::IdRef(base)) if *base == original
                        ) {
                            instruction.operands[0] = Operand::IdRef(relay);
                            instruction.operands.insert(1, Operand::IdRef(inner_index));
                        }
                    }
                    Op::Load | Op::Store | Op::CopyMemory | Op::CopyMemorySized => {
                        let uses = instruction.operands.iter().any(
                            |operand| matches!(operand, Operand::IdRef(id) if *id == original),
                        );
                        if uses {
                            return Err(Error::PointerEscapes { pointer: original });
                        }
                    }
                    Op::FunctionCall
                        if instruction.operands.iter().any(
                            |operand| matches!(operand, Operand::IdRef(id) if *id == original),
                        ) =>
                    {
                        return Err(Error::PointerEscapes { pointer: original });
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn rewrite_mesh_relay(
    edit: &mut EditModule,
    interface: &MeshInterface,
    task_words: &[u32],
) -> Result<(Word, u32)> {
    let task_module = crate::rewrite::load_module(task_words)?;
    let task_types = TypeIndex::collect(&task_module);
    let sites = emit_sites(&task_module);
    if sites.len() > 1 {
        return Err(Error::MultipleEmits {
            count: sites.len() as u32,
        });
    }
    let inner_type = match sites.first().and_then(|site| site.payload) {
        Some(variable) => Some(payload_variable_type(&task_module, &task_types, variable)?),
        None => None,
    };
    let meta_member = 0u32;
    match interface.payload.clone() {
        Some(payload) => {
            let wrapper;
            {
                let emitter = Emitter::new(edit);
                wrapper = relay_wrapper_type(emitter.edit, Some(payload.type_id));
                if inner_type.is_none() {
                    return Err(Error::UntransferablePayload {
                        type_id: payload.type_id,
                    });
                }
            }
            let wrapper_pointer = edit.type_pointer(StorageClass::TaskPayloadWorkgroupEXT, wrapper);
            let inner_pointer_type;
            {
                let emitter = Emitter::new(edit);
                inner_pointer_type = emitter
                    .edit
                    .type_pointer(StorageClass::TaskPayloadWorkgroupEXT, payload.type_id);
            }
            for instruction in edit.module.types_global_values.iter_mut() {
                if instruction.class.opcode == Op::Variable
                    && instruction.result_id == Some(payload.variable)
                {
                    instruction.result_type = Some(wrapper_pointer);
                }
            }
            {
                let values = &mut edit.module.types_global_values;
                if let Some(variable_position) = values.iter().position(|instruction| {
                    instruction.class.opcode == Op::Variable
                        && instruction.result_id == Some(payload.variable)
                }) && let Some(pointer_position) = values
                    .iter()
                    .position(|instruction| instruction.result_id == Some(wrapper_pointer))
                    && variable_position < pointer_position
                {
                    let declaration = values.remove(variable_position);
                    let insert_at = values
                        .iter()
                        .position(|instruction| instruction.result_id == Some(wrapper_pointer))
                        .expect("wrapper pointer definition")
                        + 1;
                    values.insert(insert_at, declaration);
                }
            }
            let inner_index = {
                let mut emitter = Emitter::new(edit);
                emitter.c32(1)
            };
            rewrite_payload_uses(edit, payload.variable, inner_index, inner_pointer_type)?;
            Ok((payload.variable, meta_member))
        }
        None => {
            let pointee = match inner_type {
                Some(type_id) => {
                    let task_decorations = DecorationIndex::collect(&task_module);
                    let task_constants = ConstantIndex::collect(&task_module, &task_decorations);
                    Some(clone_type(
                        edit,
                        &task_types,
                        &task_decorations,
                        &task_constants,
                        type_id,
                    )?)
                }
                None => None,
            };
            let wrapper;
            {
                let emitter = Emitter::new(edit);
                wrapper = relay_wrapper_type(emitter.edit, pointee);
            }
            let wrapper_pointer = edit.type_pointer(StorageClass::TaskPayloadWorkgroupEXT, wrapper);
            let variable =
                edit.add_global_variable(wrapper_pointer, StorageClass::TaskPayloadWorkgroupEXT);
            let entries = entry_functions(edit, ExecutionModel::MeshEXT);
            for entry in &entries {
                append_interface(edit, &[*entry], variable);
            }
            Ok((variable, meta_member))
        }
    }
}

fn rewrite_payload_uses(
    edit: &mut EditModule,
    variable: Word,
    zero: Word,
    inner_pointer_type: Word,
) -> Result<()> {
    for function in edit.module.functions.iter_mut() {
        for block in function.blocks.iter_mut() {
            let mut rebuilt: Vec<Instruction> = Vec::with_capacity(block.instructions.len() + 8);
            for instruction in block.instructions.drain(..) {
                let mut instruction = instruction;
                match instruction.class.opcode {
                    Op::AccessChain | Op::InBoundsAccessChain => {
                        if matches!(
                            instruction.operands.first(),
                            Some(Operand::IdRef(base)) if *base == variable
                        ) {
                            instruction.operands.insert(1, Operand::IdRef(zero));
                        }
                    }
                    Op::Load | Op::Store | Op::CopyMemory | Op::CopyMemorySized => {
                        let uses = instruction.operands.iter().any(
                            |operand| matches!(operand, Operand::IdRef(id) if *id == variable),
                        );
                        if uses {
                            let _ = inner_pointer_type;
                            return Err(Error::PointerEscapes { pointer: variable });
                        }
                    }
                    Op::FunctionCall => {
                        if instruction
                            .operands
                            .iter()
                            .any(|operand| matches!(operand, Operand::IdRef(id) if *id == variable))
                        {
                            return Err(Error::PointerEscapes { pointer: variable });
                        }
                    }
                    Op::EmitMeshTasksEXT => {
                        return Err(Error::PointerEscapes { pointer: variable });
                    }
                    _ => {}
                }
                rebuilt.push(instruction);
            }
            block.instructions = rebuilt;
        }
    }
    Ok(())
}

fn clone_type(
    edit: &mut EditModule,
    source_types: &TypeIndex,
    source_decorations: &DecorationIndex,
    source_constants: &ConstantIndex,
    type_id: Word,
) -> Result<Word> {
    let node = source_types
        .node(type_id)
        .cloned()
        .ok_or(Error::UntransferablePayload { type_id })?;
    let cloned = match node {
        TypeNode::Int { width, signed } => edit.type_int(width, signed),
        TypeNode::Float { width } => edit.type_float(width),
        TypeNode::Bool => edit.type_bool(),
        TypeNode::Vector { component, count } => {
            let component = clone_type(
                edit,
                source_types,
                source_decorations,
                source_constants,
                component,
            )?;
            edit.type_vector(component, count)
        }
        TypeNode::Matrix { column, count } => {
            let column = clone_type(
                edit,
                source_types,
                source_decorations,
                source_constants,
                column,
            )?;
            edit.intern(
                Op::TypeMatrix,
                None,
                vec![Operand::IdRef(column), Operand::LiteralBit32(count)],
            )
        }
        TypeNode::Array { element, length } => {
            let element = clone_type(
                edit,
                source_types,
                source_decorations,
                source_constants,
                element,
            )?;
            let length = clone_constant(edit, source_constants, length)?;
            let array = edit.type_array(element, length);
            if let Some(stride) = source_decorations.lit(type_id, Decoration::ArrayStride) {
                edit.add_decoration(
                    array,
                    Decoration::ArrayStride,
                    vec![Operand::LiteralBit32(stride)],
                );
            }
            array
        }
        TypeNode::Struct { members } => {
            let mut cloned_members = Vec::with_capacity(members.len());
            for member in &members {
                cloned_members.push(clone_type(
                    edit,
                    source_types,
                    source_decorations,
                    source_constants,
                    *member,
                )?);
            }
            let structure = edit.type_struct(&cloned_members);
            for (index, _) in members.iter().enumerate() {
                if let Some(offset) =
                    source_decorations.member_lit(type_id, index as u32, Decoration::Offset)
                {
                    edit.add_member_decoration(
                        structure,
                        index as u32,
                        Decoration::Offset,
                        vec![Operand::LiteralBit32(offset)],
                    );
                }
            }
            structure
        }
        _ => return Err(Error::UntransferablePayload { type_id }),
    };
    Ok(cloned)
}

fn clone_constant(
    edit: &mut EditModule,
    source_constants: &ConstantIndex,
    id: Word,
) -> Result<Word> {
    let value = source_constants
        .u32(id)
        .ok_or(Error::UntransferablePayload { type_id: id })?;
    let spec = source_constants
        .spec_ids
        .iter()
        .find(|(_, constant)| **constant == id)
        .map(|(spec_id, _)| *spec_id);
    match spec {
        Some(spec_id) => {
            if edit.module.annotations.iter().any(|instruction| {
                instruction.class.opcode == Op::Decorate
                    && matches!(
                        instruction.operands.as_slice(),
                        [
                            _,
                            Operand::Decoration(Decoration::SpecId),
                            Operand::LiteralBit32(existing),
                        ] if *existing == spec_id
                    )
            }) {
                return Err(Error::UntransferablePayload { type_id: id });
            }
            let ulong = edit.type_int(32, false);
            let constant = edit.fresh_id();
            edit.module.types_global_values.push(inst(
                Op::SpecConstant,
                Some(ulong),
                Some(constant),
                vec![Operand::LiteralBit32(value)],
            ));
            edit.add_decoration(
                constant,
                Decoration::SpecId,
                vec![Operand::LiteralBit32(spec_id)],
            );
            Ok(constant)
        }
        None => Ok(edit.constant_u32(value)),
    }
}

fn prologue_pos(edit: &EditModule, function_index: usize) -> Pos {
    let function = &edit.module.functions[function_index];
    let Some(block) = function.blocks.first() else {
        return (function_index, 0, 0);
    };
    for (index, instruction) in block.instructions.iter().enumerate() {
        match instruction.class.opcode {
            Op::Variable | Op::Line | Op::NoLine => continue,
            _ => return (function_index, 0, index),
        }
    }
    (function_index, 0, block.instructions.len())
}

fn emit_counts_mirror(
    emitter: &mut Emitter,
    local_index: Word,
    out_slot: Word,
    vertex_count: Word,
    primitive_count: Word,
    counts_offset: u32,
) -> Vec<Instruction> {
    let mut out = Vec::new();
    let zero = emitter.c32(0);
    let lane = emitter.load_u32(&mut out, local_index);
    let boolean = emitter.boolean();
    let is_first = emitter.append(
        &mut out,
        Op::IEqual,
        boolean,
        vec![Operand::IdRef(lane), Operand::IdRef(zero)],
    );
    let zero64 = emitter.c64(u64::from(counts_offset));
    let scratch64 = emitter.c64(u64::from(counts_offset + 16));
    let ulong = emitter.ulong();
    let byte_offset = emitter.append(
        &mut out,
        Op::Select,
        ulong,
        vec![
            Operand::IdRef(is_first),
            Operand::IdRef(zero64),
            Operand::IdRef(scratch64),
        ],
    );
    let base = emitter.append(&mut out, Op::Load, ulong, vec![Operand::IdRef(out_slot)]);
    let address = emitter.iadd_u64(&mut out, base, byte_offset);
    let uint = emitter.uint();
    let uvec2 = emitter.edit.type_vector(uint, 2);
    let counts = emitter.append(
        &mut out,
        Op::CompositeConstruct,
        uvec2,
        vec![
            Operand::IdRef(vertex_count),
            Operand::IdRef(primitive_count),
        ],
    );
    let ptr_uvec2 = emitter
        .edit
        .type_pointer(StorageClass::PhysicalStorageBuffer, uvec2);
    let pointer = emitter.convert_ptr(&mut out, ptr_uvec2, address);
    emitter.store_aligned(&mut out, pointer, counts, 4);
    out
}

fn emit_layout_decorations(
    emitter: &mut Emitter,
    strides: Vec<(Word, u32)>,
    offsets: Vec<(Word, u32, u32)>,
) {
    let mut seen_strides = Vec::new();
    for (array, stride) in strides {
        if seen_strides.contains(&array) {
            continue;
        }
        seen_strides.push(array);
        emitter.edit.add_decoration(
            array,
            Decoration::ArrayStride,
            vec![Operand::LiteralBit32(stride)],
        );
    }
    let mut seen_offsets = Vec::new();
    for (structure, member, offset) in offsets {
        if seen_offsets.contains(&(structure, member)) {
            continue;
        }
        seen_offsets.push((structure, member));
        emitter.edit.add_member_decoration(
            structure,
            member,
            Decoration::Offset,
            vec![Operand::LiteralBit32(offset)],
        );
    }
}

fn descend_mirror(
    node: &MirrorTree,
    original_type: Word,
    index: Word,
    types: &TypeIndex,
    constants: &ConstantIndex,
) -> Result<(MirrorTree, Word)> {
    match node {
        MirrorTree::Array { element, .. } => {
            let next_type = match types.node(original_type).cloned() {
                Some(TypeNode::Array { element, .. }) => element,
                _ => {
                    return Err(Error::UnmirrorableType {
                        type_id: original_type,
                    });
                }
            };
            Ok(((**element).clone(), next_type))
        }
        MirrorTree::Struct { member, .. } => {
            let index_value = constants.u32(index).ok_or(Error::UnmirrorableType {
                type_id: original_type,
            })?;
            let members = match types.node(original_type).cloned() {
                Some(TypeNode::Struct { members }) => members,
                _ => {
                    return Err(Error::UnmirrorableType {
                        type_id: original_type,
                    });
                }
            };
            let child =
                member
                    .get(index_value as usize)
                    .cloned()
                    .ok_or(Error::UnmirrorableType {
                        type_id: original_type,
                    })?;
            let next_type =
                members
                    .get(index_value as usize)
                    .copied()
                    .ok_or(Error::UnmirrorableType {
                        type_id: original_type,
                    })?;
            Ok((child, next_type))
        }
        MirrorTree::Matrix { column, .. } => {
            let next_type = match types.node(original_type).cloned() {
                Some(TypeNode::Matrix { column, .. }) => column,
                _ => {
                    return Err(Error::UnmirrorableType {
                        type_id: original_type,
                    });
                }
            };
            Ok(((**column).clone(), next_type))
        }
        MirrorTree::Leaf { .. } => {
            let Some(TypeNode::Vector { component, .. }) = types.node(original_type).cloned()
            else {
                return Err(Error::UnmirrorableType {
                    type_id: original_type,
                });
            };
            if matches!(types.node(component), Some(TypeNode::Bool)) {
                return Err(Error::UnmirrorableType {
                    type_id: original_type,
                });
            }
            Ok((MirrorTree::Leaf { mirror: component }, component))
        }
    }
}

fn pointer_pointee_var(types: &TypeIndex, variable: Word) -> Option<Word> {
    let (pointer_type, _) = types.variables.get(&variable)?;
    types.pointee(*pointer_type)
}

fn pointer_pointee(
    types: &TypeIndex,
    scan: &Scan,
    constants: &ConstantIndex,
    pointer: Word,
) -> Option<Word> {
    if let Some((pointer_type, _)) = types.variables.get(&pointer) {
        return types.pointee(*pointer_type);
    }
    let chain = scan.chains.get(&pointer)?;
    let mut current_type = pointer_pointee(types, scan, constants, chain.base)?;
    for index in &chain.indices {
        current_type = match types.node(current_type).cloned()? {
            TypeNode::Array { element, .. } => element,
            TypeNode::Struct { members } => {
                let index_value = constants.u32(*index)?;
                members.get(index_value as usize).copied()?
            }
            TypeNode::Matrix { column, .. } => column,
            _ => return None,
        };
    }
    Some(current_type)
}

fn descend_shape(
    shape: &TypeShape,
    original_type: Word,
    index: Word,
    types: &TypeIndex,
    constants: &ConstantIndex,
) -> Option<TypeShape> {
    match shape {
        TypeShape::Array { element, .. } => Some((**element).clone()),
        TypeShape::Struct { member, .. } => {
            let index_value = constants.u32(index)?;
            member
                .get(index_value as usize)
                .map(|entry| entry.shape.clone())
        }
        TypeShape::Matrix {
            scalar, row_count, ..
        } => Some(TypeShape::Vector {
            scalar: *scalar,
            count: *row_count,
        }),
        TypeShape::Vector { scalar, .. } => Some(TypeShape::Scalar(*scalar)),
        _ => {
            let _ = (original_type, types, index, constants);
            None
        }
    }
}

struct Emitter<'a> {
    edit: &'a mut EditModule,
}

impl<'a> Emitter<'a> {
    fn new(edit: &'a mut EditModule) -> Self {
        Emitter { edit }
    }

    fn id(&mut self) -> Word {
        self.edit.fresh_id()
    }

    fn c32(&mut self, value: u32) -> Word {
        self.edit.constant_u32(value)
    }

    fn c64(&mut self, value: u64) -> Word {
        self.edit.constant_u64(value)
    }

    fn uint(&mut self) -> Word {
        self.edit.type_int(32, false)
    }

    fn ulong(&mut self) -> Word {
        self.edit.type_int(64, false)
    }

    fn boolean(&mut self) -> Word {
        self.edit.type_bool()
    }

    fn append(
        &mut self,
        out: &mut Vec<Instruction>,
        opcode: Op,
        result_type: Word,
        operands: Vec<Operand>,
    ) -> Word {
        let id = self.id();
        out.push(inst(opcode, Some(result_type), Some(id), operands));
        id
    }

    fn load_u32(&mut self, out: &mut Vec<Instruction>, pointer: Word) -> Word {
        let uint = self.uint();
        self.append(out, Op::Load, uint, vec![Operand::IdRef(pointer)])
    }

    fn extract_u32(&mut self, out: &mut Vec<Instruction>, composite: Word, index: u32) -> Word {
        let uint = self.uint();
        self.append(
            out,
            Op::CompositeExtract,
            uint,
            vec![Operand::IdRef(composite), Operand::LiteralBit32(index)],
        )
    }

    fn imul_u32(&mut self, out: &mut Vec<Instruction>, a: Word, b: Word) -> Word {
        let uint = self.uint();
        self.append(
            out,
            Op::IMul,
            uint,
            vec![Operand::IdRef(a), Operand::IdRef(b)],
        )
    }

    fn iadd_u32(&mut self, out: &mut Vec<Instruction>, a: Word, b: Word) -> Word {
        let uint = self.uint();
        self.append(
            out,
            Op::IAdd,
            uint,
            vec![Operand::IdRef(a), Operand::IdRef(b)],
        )
    }

    fn iadd_u64(&mut self, out: &mut Vec<Instruction>, a: Word, b: Word) -> Word {
        let ulong = self.ulong();
        self.append(
            out,
            Op::IAdd,
            ulong,
            vec![Operand::IdRef(a), Operand::IdRef(b)],
        )
    }

    fn imul_u64(&mut self, out: &mut Vec<Instruction>, a: Word, b: Word) -> Word {
        let ulong = self.ulong();
        self.append(
            out,
            Op::IMul,
            ulong,
            vec![Operand::IdRef(a), Operand::IdRef(b)],
        )
    }

    fn uconvert_u64(&mut self, out: &mut Vec<Instruction>, value: Word) -> Word {
        let ulong = self.ulong();
        self.append(out, Op::UConvert, ulong, vec![Operand::IdRef(value)])
    }

    fn convert_ptr(
        &mut self,
        out: &mut Vec<Instruction>,
        pointer_type: Word,
        address: Word,
    ) -> Word {
        self.append(
            out,
            Op::ConvertUToPtr,
            pointer_type,
            vec![Operand::IdRef(address)],
        )
    }

    fn access_chain(
        &mut self,
        out: &mut Vec<Instruction>,
        pointer_type: Word,
        base: Word,
        indices: &[Word],
    ) -> Word {
        let mut operands = vec![Operand::IdRef(base)];
        operands.extend(indices.iter().map(|index| Operand::IdRef(*index)));
        self.append(out, Op::AccessChain, pointer_type, operands)
    }

    fn store_aligned(
        &mut self,
        out: &mut Vec<Instruction>,
        pointer: Word,
        object: Word,
        alignment: u32,
    ) {
        out.push(inst(
            Op::Store,
            None,
            None,
            vec![
                Operand::IdRef(pointer),
                Operand::IdRef(object),
                Operand::MemoryAccess(MemoryAccess::ALIGNED),
                Operand::LiteralBit32(alignment),
            ],
        ));
    }
}

#[derive(Clone)]
enum MirrorTree {
    Leaf {
        mirror: Word,
    },
    Matrix {
        mirror: Word,
        column: Box<MirrorTree>,
        count: u32,
    },
    Array {
        mirror: Word,
        element: Box<MirrorTree>,
        length: u32,
    },
    Struct {
        mirror: Word,
        member: Vec<MirrorTree>,
    },
}

impl MirrorTree {
    fn mirror_type(&self) -> Word {
        match self {
            MirrorTree::Leaf { mirror, .. } => *mirror,
            MirrorTree::Matrix { mirror, .. } => *mirror,
            MirrorTree::Array { mirror, .. } => *mirror,
            MirrorTree::Struct { mirror, .. } => *mirror,
        }
    }
}

struct MirrorBuilder<'a> {
    types: &'a TypeIndex,
    strides: Vec<(Word, u32)>,
    offsets: Vec<(Word, u32, u32)>,
}

impl<'a> MirrorBuilder<'a> {
    fn build(
        &mut self,
        emitter: &mut Emitter,
        shape: &TypeShape,
        original: Word,
    ) -> Result<MirrorTree> {
        match shape {
            TypeShape::Scalar(_) | TypeShape::Vector { .. } => {
                let mirror = match self.types.node(original).cloned() {
                    Some(TypeNode::Bool) => emitter.edit.type_int(32, false),
                    Some(TypeNode::Int { .. }) | Some(TypeNode::Float { .. }) => original,
                    Some(TypeNode::Vector { component, count }) => {
                        let component_mirror = match self.types.node(component) {
                            Some(TypeNode::Bool) => emitter.edit.type_int(32, false),
                            Some(TypeNode::Int { .. }) | Some(TypeNode::Float { .. }) => component,
                            _ => return Err(Error::UnmirrorableType { type_id: original }),
                        };
                        if component_mirror == component {
                            original
                        } else {
                            emitter.edit.type_vector(component_mirror, count)
                        }
                    }
                    _ => return Err(Error::UnmirrorableType { type_id: original }),
                };
                Ok(MirrorTree::Leaf { mirror })
            }
            TypeShape::Matrix {
                column_count,
                row_count,
                ..
            } => {
                let Some(TypeNode::Matrix { column, count }) = self.types.node(original).cloned()
                else {
                    return Err(Error::UnmirrorableType { type_id: original });
                };
                let column_shape = TypeShape::Vector {
                    scalar: match shape {
                        TypeShape::Matrix { scalar, .. } => *scalar,
                        _ => return Err(Error::UnmirrorableType { type_id: original }),
                    },
                    count: *row_count,
                };
                let column_tree = self.build(emitter, &column_shape, column)?;
                let mirror_column = column_tree.mirror_type();
                let mirror = emitter.edit.intern(
                    Op::TypeMatrix,
                    None,
                    vec![Operand::IdRef(mirror_column), Operand::LiteralBit32(count)],
                );
                let _ = column_count;
                Ok(MirrorTree::Matrix {
                    mirror,
                    column: Box::new(column_tree),
                    count,
                })
            }
            TypeShape::Array {
                element,
                length,
                stride,
            } => {
                let Some(TypeNode::Array {
                    element: element_type,
                    length: length_id,
                }) = self.types.node(original).cloned()
                else {
                    return Err(Error::UnmirrorableType { type_id: original });
                };
                let element_tree = self.build(emitter, element, element_type)?;
                let mirror_array = emitter
                    .edit
                    .fresh_array(element_tree.mirror_type(), length_id);
                self.strides.push((mirror_array, *stride));
                let _ = length;
                Ok(MirrorTree::Array {
                    mirror: mirror_array,
                    element: Box::new(element_tree),
                    length: *length,
                })
            }
            TypeShape::Struct { member, .. } => {
                let Some(TypeNode::Struct { members }) = self.types.node(original).cloned() else {
                    return Err(Error::UnmirrorableType { type_id: original });
                };
                if members.len() != member.len() {
                    return Err(Error::UnmirrorableType { type_id: original });
                }
                let mut trees = Vec::with_capacity(members.len());
                for (member_type, member_shape) in members.iter().zip(member.iter()) {
                    let tree = self.build(emitter, &member_shape.shape, *member_type)?;
                    trees.push(tree);
                }
                let member_types: Vec<Word> = trees.iter().map(|tree| tree.mirror_type()).collect();
                let mirror = emitter.edit.fresh_struct(&member_types);
                for (index, member_shape) in member.iter().enumerate() {
                    self.offsets
                        .push((mirror, index as u32, member_shape.offset));
                }
                Ok(MirrorTree::Struct {
                    mirror,
                    member: trees,
                })
            }
        }
    }
}
