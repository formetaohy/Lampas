use std::collections::HashMap;

use rspirv::dr::{Instruction, Operand};
use rspirv::spirv::{Capability, Op, StorageClass};

use crate::rewrite::load_module;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BdaUse {
    Never,
    Writes,
}

fn physical(capabilities: &[Instruction]) -> bool {
    capabilities.iter().any(|instruction| {
        instruction.class.opcode == Op::Capability
            && matches!(
                instruction.operands.first(),
                Some(Operand::Capability(
                    Capability::PhysicalStorageBufferAddresses
                ))
            )
    })
}

fn writes_to_pointer(opcode: Op) -> bool {
    matches!(
        opcode,
        Op::Store
            | Op::AtomicLoad
            | Op::AtomicStore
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
            | Op::AtomicFAddEXT
            | Op::AtomicFMinEXT
            | Op::AtomicFMaxEXT
            | Op::CopyMemory
            | Op::CopyMemorySized
    )
}

fn storage_of(types: &HashMap<u32, u32>, values: &HashMap<u32, u32>, id: u32) -> Option<u32> {
    let value_type = values.get(&id).copied()?;
    types.get(&value_type).copied()
}

fn storage_bits(pointer: &Instruction) -> Option<u32> {
    match pointer.operands.first() {
        Some(Operand::StorageClass(storage)) => Some(*storage as u32),
        _ => None,
    }
}

fn all_instructions(module: &rspirv::dr::Module) -> impl Iterator<Item = &Instruction> {
    module.global_inst_iter().chain(
        module
            .functions
            .iter()
            .flat_map(|function| function.all_inst_iter()),
    )
}

pub fn classify(words: &[u32]) -> BdaUse {
    let Ok(module) = load_module(words) else {
        return BdaUse::Writes;
    };
    if !physical(&module.capabilities) {
        return BdaUse::Never;
    }
    let mut types: HashMap<u32, u32> = HashMap::new();
    let mut values: HashMap<u32, u32> = HashMap::new();
    for instruction in all_instructions(&module) {
        if instruction.class.opcode == Op::TypePointer
            && let Some(id) = instruction.result_id
        {
            match storage_bits(instruction) {
                Some(bits) => {
                    types.insert(id, bits);
                }
                None => {
                    types.insert(id, u32::MAX);
                }
            }
        }
        if let (Some(id), Some(value_type)) = (instruction.result_id, instruction.result_type) {
            values.insert(id, value_type);
        }
    }
    let physical_bits = StorageClass::PhysicalStorageBuffer as u32;
    for instruction in all_instructions(&module) {
        if !writes_to_pointer(instruction.class.opcode) {
            continue;
        }
        let Some(Operand::IdRef(pointer)) = instruction.operands.first() else {
            return BdaUse::Writes;
        };
        match storage_of(&types, &values, *pointer) {
            Some(bits) if bits == physical_bits => return BdaUse::Writes,
            Some(bits) if bits != u32::MAX => {}
            _ => return BdaUse::Writes,
        }
    }
    BdaUse::Never
}
