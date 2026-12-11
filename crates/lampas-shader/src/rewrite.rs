use std::collections::HashMap;

use rspirv::binary::{Assemble, Consumer, ParseAction};
use rspirv::dr::{Instruction, Loader, Module, ModuleHeader, Operand};
use rspirv::spirv::{Capability, Decoration, Op, StorageClass, Word};

use crate::error::{Error, Result};

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TypeNode {
    Void,
    Bool,
    Int {
        width: u32,
        signed: bool,
    },
    Float {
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
    RuntimeArray {
        element: u32,
    },
    Struct {
        members: Vec<u32>,
    },
    Pointer {
        storage: StorageClass,
        pointee: u32,
    },
    Image {
        depth: u32,
        arrayed: bool,
        multisampled: bool,
        sampled: u32,
    },
    Sampler,
    SampledImage {
        image: u32,
    },
    Other,
}

impl TypeNode {
    pub fn struct_members(&self) -> &[u32] {
        match self {
            TypeNode::Struct { members } => members,
            _ => &[],
        }
    }
}

#[derive(Default)]
pub struct TypeIndex {
    pub nodes: HashMap<u32, TypeNode>,
    pub variables: HashMap<u32, (u32, StorageClass)>,
}

impl TypeIndex {
    pub fn collect(module: &Module) -> Self {
        let mut index = TypeIndex::default();
        for instruction in &module.types_global_values {
            let Some(result_id) = instruction.result_id else {
                continue;
            };
            if instruction.class.opcode == Op::Variable {
                if let (Some(result_type), Some(Operand::StorageClass(storage))) =
                    (instruction.result_type, instruction.operands.first())
                {
                    index.variables.insert(result_id, (result_type, *storage));
                }
                continue;
            }
            let node = match instruction.class.opcode {
                Op::TypeVoid => TypeNode::Void,
                Op::TypeBool => TypeNode::Bool,
                Op::TypeInt => {
                    let [Operand::LiteralBit32(width), Operand::LiteralBit32(signed)] =
                        instruction.operands.as_slice()
                    else {
                        continue;
                    };
                    if !matches!(*width, 8 | 16 | 32 | 64) {
                        continue;
                    }
                    TypeNode::Int {
                        width: *width,
                        signed: *signed != 0,
                    }
                }
                Op::TypeFloat => {
                    let [Operand::LiteralBit32(width)] = instruction.operands.as_slice() else {
                        continue;
                    };
                    if !matches!(*width, 16 | 32 | 64) {
                        continue;
                    }
                    TypeNode::Float { width: *width }
                }
                Op::TypeVector => {
                    let [Operand::IdRef(component), Operand::LiteralBit32(count)] =
                        instruction.operands.as_slice()
                    else {
                        continue;
                    };
                    if !(2..=4).contains(count) {
                        continue;
                    }
                    TypeNode::Vector {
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
                    if !(2..=4).contains(count) {
                        continue;
                    }
                    TypeNode::Matrix {
                        column: *column,
                        count: *count,
                    }
                }
                Op::TypeArray => {
                    let [Operand::IdRef(element), Operand::IdRef(length)] =
                        instruction.operands.as_slice()
                    else {
                        continue;
                    };
                    TypeNode::Array {
                        element: *element,
                        length: *length,
                    }
                }
                Op::TypeRuntimeArray => {
                    let [Operand::IdRef(element)] = instruction.operands.as_slice() else {
                        continue;
                    };
                    TypeNode::RuntimeArray { element: *element }
                }
                Op::TypeStruct => TypeNode::Struct {
                    members: instruction.operands.iter().filter_map(id_ref).collect(),
                },
                Op::TypePointer => {
                    let [Operand::StorageClass(storage), Operand::IdRef(pointee)] =
                        instruction.operands.as_slice()
                    else {
                        continue;
                    };
                    TypeNode::Pointer {
                        storage: *storage,
                        pointee: *pointee,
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
                        ..,
                    ] = instruction.operands.as_slice()
                    else {
                        continue;
                    };
                    TypeNode::Image {
                        depth: *depth,
                        arrayed: *arrayed != 0,
                        multisampled: *multisampled != 0,
                        sampled: *sampled,
                    }
                }
                Op::TypeSampler => TypeNode::Sampler,
                Op::TypeSampledImage => {
                    let [Operand::IdRef(image)] = instruction.operands.as_slice() else {
                        continue;
                    };
                    TypeNode::SampledImage { image: *image }
                }
                _ => continue,
            };
            index.nodes.insert(result_id, node);
        }
        index
    }

    pub fn node(&self, type_id: u32) -> Option<&TypeNode> {
        self.nodes.get(&type_id)
    }

    pub fn pointee(&self, pointer_type: u32) -> Option<u32> {
        match self.nodes.get(&pointer_type)? {
            TypeNode::Pointer { pointee, .. } => Some(*pointee),
            _ => None,
        }
    }
}

pub type DecorationEntry = Vec<(Decoration, Vec<Operand>)>;

#[derive(Default)]
pub struct DecorationIndex {
    pub targets: HashMap<u32, DecorationEntry>,
    pub members: HashMap<(u32, u32), DecorationEntry>,
}

impl DecorationIndex {
    pub fn collect(module: &Module) -> Self {
        let mut index = DecorationIndex::default();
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
                    index
                        .targets
                        .entry(*target)
                        .or_default()
                        .push((*decoration, parameters.to_vec()));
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
                    index
                        .members
                        .entry((*structure, *member))
                        .or_default()
                        .push((*decoration, parameters.to_vec()));
                }
                _ => {}
            }
        }
        index
    }

    pub fn lit(&self, target: u32, decoration: Decoration) -> Option<u32> {
        self.targets
            .get(&target)?
            .iter()
            .find_map(|(deco, parameters)| {
                if *deco != decoration {
                    return None;
                }
                match parameters.as_slice() {
                    [Operand::LiteralBit32(value)] => Some(*value),
                    _ => None,
                }
            })
    }

    pub fn built_in(&self, target: u32) -> Option<rspirv::spirv::BuiltIn> {
        self.targets
            .get(&target)?
            .iter()
            .find_map(|(deco, parameters)| {
                if *deco != Decoration::BuiltIn {
                    return None;
                }
                match parameters.as_slice() {
                    [Operand::BuiltIn(built_in)] => Some(*built_in),
                    _ => None,
                }
            })
    }

    pub fn has(&self, target: u32, decoration: Decoration) -> bool {
        self.targets
            .get(&target)
            .is_some_and(|entries| entries.iter().any(|(deco, _)| *deco == decoration))
    }

    pub fn member_lit(&self, structure: u32, member: u32, decoration: Decoration) -> Option<u32> {
        self.members
            .get(&(structure, member))?
            .iter()
            .find_map(|(deco, parameters)| {
                if *deco != decoration {
                    return None;
                }
                match parameters.as_slice() {
                    [Operand::LiteralBit32(value)] => Some(*value),
                    _ => None,
                }
            })
    }

    pub fn member_built_in(&self, structure: u32, member: u32) -> Option<rspirv::spirv::BuiltIn> {
        self.members
            .get(&(structure, member))?
            .iter()
            .find_map(|(deco, parameters)| {
                if *deco != Decoration::BuiltIn {
                    return None;
                }
                match parameters.as_slice() {
                    [Operand::BuiltIn(built_in)] => Some(*built_in),
                    _ => None,
                }
            })
    }

    pub fn member_has(&self, structure: u32, member: u32, decoration: Decoration) -> bool {
        self.members
            .get(&(structure, member))
            .is_some_and(|entries| entries.iter().any(|(deco, _)| *deco == decoration))
    }
}

#[derive(Default)]
pub struct ConstantIndex {
    pub u32_values: HashMap<u32, u32>,
    pub spec_ids: HashMap<u32, u32>,
}

impl ConstantIndex {
    pub fn collect(module: &Module, decorations: &DecorationIndex) -> Self {
        let mut index = ConstantIndex::default();
        for instruction in &module.types_global_values {
            let Some(result_id) = instruction.result_id else {
                continue;
            };
            match instruction.class.opcode {
                Op::Constant | Op::SpecConstant => {
                    if let [Operand::LiteralBit32(value)] = instruction.operands.as_slice() {
                        index.u32_values.insert(result_id, *value);
                    }
                    if instruction.class.opcode == Op::SpecConstant
                        && let Some(spec_id) = decorations.lit(result_id, Decoration::SpecId)
                    {
                        index.spec_ids.insert(spec_id, result_id);
                    }
                }
                Op::SpecConstantComposite | Op::ConstantComposite => {}
                _ => {}
            }
        }
        index
    }

    pub fn u32(&self, id: u32) -> Option<u32> {
        self.u32_values.get(&id).copied()
    }
}

pub fn literal32(operand: &Operand) -> Option<u32> {
    match operand {
        Operand::LiteralBit32(value) => Some(*value),
        _ => None,
    }
}

pub fn id_ref(operand: &Operand) -> Option<u32> {
    match operand {
        Operand::IdRef(id) => Some(*id),
        _ => None,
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

pub fn load_module(words: &[u32]) -> Result<Module> {
    if words.is_empty() {
        return Err(Error::Empty);
    }
    let mut consumer = ModuleLoader::default();
    rspirv::binary::parse_words(words, &mut consumer)
        .map_err(|error| Error::Parse(error.to_string()))?;
    let mut module = consumer.loader.module();
    module.execution_modes.extend(consumer.execution_mode_ids);
    Ok(module)
}

pub struct EditModule {
    pub module: Module,
    next: u32,
}

impl EditModule {
    pub fn parse(words: &[u32]) -> Result<Self> {
        let module = load_module(words)?;
        let next = module
            .header
            .as_ref()
            .map(|header| header.bound)
            .unwrap_or(1);
        Ok(Self { module, next })
    }

    pub fn assemble(mut self) -> Vec<u32> {
        if let Some(header) = self.module.header.as_mut() {
            header.bound = header.bound.max(self.next);
        }
        let mut words: Vec<u32> = Vec::new();
        if let Some(header) = &self.module.header {
            header.assemble_into(&mut words);
        }
        for inst in self.module.global_inst_iter() {
            inst.assemble_into(&mut words);
        }
        for fun in &self.module.functions {
            fun.assemble_into(&mut words);
        }
        words
    }

    pub fn fresh_id(&mut self) -> Word {
        let id = self.next;
        self.next += 1;
        id
    }

    pub fn intern(
        &mut self,
        opcode: Op,
        result_type: Option<Word>,
        operands: Vec<Operand>,
    ) -> Word {
        let needle = Instruction::new(opcode, result_type, None, operands.clone());
        let mut matches = Vec::new();
        for instruction in &self.module.types_global_values {
            if instruction.class.opcode != opcode {
                continue;
            }
            if instruction.result_type != result_type || instruction.operands != needle.operands {
                continue;
            }
            if let Some(result_id) = instruction.result_id {
                matches.push(result_id);
            }
        }
        if let Some(existing) = matches.first() {
            return *existing;
        }
        let id = self.fresh_id();
        let instruction = Instruction::new(opcode, result_type, Some(id), operands);
        self.module.types_global_values.push(instruction);
        id
    }

    pub fn type_int(&mut self, width: u32, signed: bool) -> Word {
        self.intern(
            Op::TypeInt,
            None,
            vec![
                Operand::LiteralBit32(width),
                Operand::LiteralBit32(signed as u32),
            ],
        )
    }

    pub fn type_float(&mut self, width: u32) -> Word {
        self.intern(Op::TypeFloat, None, vec![Operand::LiteralBit32(width)])
    }

    pub fn type_bool(&mut self) -> Word {
        self.intern(Op::TypeBool, None, vec![])
    }

    pub fn type_vector(&mut self, component: Word, count: u32) -> Word {
        self.intern(
            Op::TypeVector,
            None,
            vec![Operand::IdRef(component), Operand::LiteralBit32(count)],
        )
    }

    pub fn type_array(&mut self, element: Word, length: Word) -> Word {
        self.intern(
            Op::TypeArray,
            None,
            vec![Operand::IdRef(element), Operand::IdRef(length)],
        )
    }

    pub fn type_struct(&mut self, members: &[Word]) -> Word {
        self.intern(
            Op::TypeStruct,
            None,
            members
                .iter()
                .map(|member| Operand::IdRef(*member))
                .collect(),
        )
    }

    pub fn fresh_array(&mut self, element: Word, length: Word) -> Word {
        let id = self.fresh_id();
        self.module.types_global_values.push(Instruction::new(
            Op::TypeArray,
            None,
            Some(id),
            vec![Operand::IdRef(element), Operand::IdRef(length)],
        ));
        id
    }

    pub fn fresh_struct(&mut self, members: &[Word]) -> Word {
        let id = self.fresh_id();
        self.module.types_global_values.push(Instruction::new(
            Op::TypeStruct,
            None,
            Some(id),
            members
                .iter()
                .map(|member| Operand::IdRef(*member))
                .collect(),
        ));
        id
    }

    pub fn type_pointer(&mut self, storage: StorageClass, pointee: Word) -> Word {
        self.intern(
            Op::TypePointer,
            None,
            vec![Operand::StorageClass(storage), Operand::IdRef(pointee)],
        )
    }

    pub fn constant_u32(&mut self, value: u32) -> Word {
        let uint = self.type_int(32, false);
        self.intern(Op::Constant, Some(uint), vec![Operand::LiteralBit32(value)])
    }

    pub fn constant_u64(&mut self, value: u64) -> Word {
        let ulong = self.type_int(64, false);
        self.intern(
            Op::Constant,
            Some(ulong),
            vec![Operand::LiteralBit64(value)],
        )
    }

    pub fn constant_bool(&mut self, value: bool) -> Word {
        let boolean = self.type_bool();
        self.intern(
            if value {
                Op::ConstantTrue
            } else {
                Op::ConstantFalse
            },
            Some(boolean),
            vec![],
        )
    }

    pub fn add_decoration(
        &mut self,
        target: Word,
        decoration: Decoration,
        parameters: Vec<Operand>,
    ) {
        let mut operands = vec![Operand::IdRef(target), Operand::Decoration(decoration)];
        operands.extend(parameters);
        self.module
            .annotations
            .push(Instruction::new(Op::Decorate, None, None, operands));
    }

    pub fn add_member_decoration(
        &mut self,
        structure: Word,
        member: u32,
        decoration: Decoration,
        parameters: Vec<Operand>,
    ) {
        let mut operands = vec![
            Operand::IdRef(structure),
            Operand::LiteralBit32(member),
            Operand::Decoration(decoration),
        ];
        operands.extend(parameters);
        self.module
            .annotations
            .push(Instruction::new(Op::MemberDecorate, None, None, operands));
    }

    pub fn add_global_variable(&mut self, pointer_type: Word, storage: StorageClass) -> Word {
        let id = self.fresh_id();
        self.module.types_global_values.push(Instruction::new(
            Op::Variable,
            Some(pointer_type),
            Some(id),
            vec![Operand::StorageClass(storage)],
        ));
        id
    }

    pub fn has_capability(&self, capability: Capability) -> bool {
        self.module.capabilities.iter().any(|instruction| {
            matches!(
                instruction.operands.first(),
                Some(Operand::Capability(existing)) if *existing == capability
            )
        })
    }

    pub fn add_capability(&mut self, capability: Capability) {
        if self.has_capability(capability) {
            return;
        }
        self.module.capabilities.push(Instruction::new(
            Op::Capability,
            None,
            None,
            vec![Operand::Capability(capability)],
        ));
    }

    pub fn has_extension(&self, extension: &str) -> bool {
        self.module.extensions.iter().any(|instruction| {
            matches!(
                instruction.operands.first(),
                Some(Operand::LiteralString(existing)) if existing == extension
            )
        })
    }

    pub fn add_extension(&mut self, extension: &str) {
        if self.has_extension(extension) {
            return;
        }
        self.module.extensions.push(Instruction::new(
            Op::Extension,
            None,
            None,
            vec![Operand::LiteralString(extension.to_owned())],
        ));
    }

    pub fn set_addressing_model(&mut self, addressing: rspirv::spirv::AddressingModel) {
        if let Some(memory_model) = self.module.memory_model.as_mut()
            && let Some(first) = memory_model.operands.first_mut()
        {
            *first = Operand::AddressingModel(addressing);
        }
    }

    pub fn entry_point_interface_mut(&mut self, entry_function: Word) -> Option<&mut Vec<Operand>> {
        self.module
            .entry_points
            .iter_mut()
            .find(|instruction| {
                matches!(
                    instruction.operands.get(1),
                    Some(Operand::IdRef(id)) if *id == entry_function
                )
            })
            .map(|instruction| &mut instruction.operands)
    }
}

#[derive(Default)]
pub struct Insertions {
    before: HashMap<(usize, usize, usize), Vec<Instruction>>,
    after: HashMap<(usize, usize, usize), Vec<Instruction>>,
}

impl Insertions {
    pub fn before(
        &mut self,
        function: usize,
        block: usize,
        instruction: usize,
        instructions: Vec<Instruction>,
    ) {
        self.before
            .entry((function, block, instruction))
            .or_default()
            .extend(instructions);
    }

    pub fn after(
        &mut self,
        function: usize,
        block: usize,
        instruction: usize,
        instructions: Vec<Instruction>,
    ) {
        self.after
            .entry((function, block, instruction))
            .or_default()
            .extend(instructions);
    }
}

pub fn apply_insertions(module: &mut Module, insertions: Insertions) {
    for (function_index, function) in module.functions.iter_mut().enumerate() {
        for (block_index, block) in function.blocks.iter_mut().enumerate() {
            let needs_rebuild = (0..block.instructions.len()).any(|instruction_index| {
                insertions
                    .before
                    .contains_key(&(function_index, block_index, instruction_index))
                    || insertions.after.contains_key(&(
                        function_index,
                        block_index,
                        instruction_index,
                    ))
            });
            if !needs_rebuild {
                continue;
            }
            let mut rebuilt = Vec::with_capacity(block.instructions.len());
            for (instruction_index, instruction) in
                block.instructions.drain(..).enumerate().collect::<Vec<_>>()
            {
                if let Some(before) =
                    insertions
                        .before
                        .get(&(function_index, block_index, instruction_index))
                {
                    rebuilt.extend(before.iter().cloned());
                }
                rebuilt.push(instruction);
                if let Some(after) =
                    insertions
                        .after
                        .get(&(function_index, block_index, instruction_index))
                {
                    rebuilt.extend(after.iter().cloned());
                }
            }
            block.instructions = rebuilt;
        }
    }
}

pub fn inst(
    opcode: Op,
    result_type: Option<Word>,
    result_id: Option<Word>,
    operands: Vec<Operand>,
) -> Instruction {
    Instruction::new(opcode, result_type, result_id, operands)
}
