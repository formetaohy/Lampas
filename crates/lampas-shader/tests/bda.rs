use lampas_shader::bda::{BdaUse, classify};

const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_STORE: u32 = 62;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;
const CAPABILITY_SHADER: u32 = 1;
const CAPABILITY_PHYSICAL_STORAGE: u32 = 5347;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_PHYSICAL: u32 = 5349;

fn inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
    let mut words = vec![((operands.len() as u32 + 1) << 16) | opcode];
    words.extend_from_slice(operands);
    words
}

fn pack_name(name: &str) -> Vec<u32> {
    let mut bytes = name.as_bytes().to_vec();
    bytes.push(0);
    bytes.resize(bytes.len().div_ceil(4) * 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect()
}

fn module(capabilities: &[u32]) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
    for capability in capabilities {
        words.extend(inst(OP_CAPABILITY, &[*capability]));
    }
    words.extend(inst(OP_MEMORY_MODEL, &[0, 1]));
    let mut entry = vec![5, 1];
    entry.extend(pack_name("main"));
    words.extend(inst(OP_ENTRY_POINT, &entry));
    words
}

fn module_with_store(storage: u32) -> Vec<u32> {
    let mut words = module(&[CAPABILITY_SHADER, CAPABILITY_PHYSICAL_STORAGE]);
    words.extend(inst(OP_TYPE_VOID, &[2]));
    words.extend(inst(OP_TYPE_INT, &[3, 32, 0]));
    words.extend(inst(OP_TYPE_FUNCTION, &[4, 2]));
    words.extend(inst(OP_CONSTANT, &[3, 6, 7]));
    words.extend(inst(OP_TYPE_POINTER, &[5, storage, 3]));
    words.extend(inst(OP_VARIABLE, &[5, 7, storage]));
    words.extend(inst(OP_FUNCTION, &[2, 1, 0, 4]));
    words.extend(inst(OP_LABEL, &[8]));
    words.extend(inst(OP_STORE, &[7, 6]));
    words.extend(inst(OP_RETURN, &[]));
    words.extend(inst(OP_FUNCTION_END, &[]));
    words
}

#[test]
fn classify_empty_words_is_writes() {
    assert_eq!(classify(&[]), BdaUse::Writes);
}

#[test]
fn classify_unparseable_words_is_writes() {
    assert_eq!(classify(&[0xDEAD_BEEF]), BdaUse::Writes);
    assert_eq!(classify(&[0x0723_0203, 0x0001_0000]), BdaUse::Writes);
}

#[test]
fn classify_without_physical_capability_is_never() {
    let words = module(&[CAPABILITY_SHADER]);
    assert_eq!(classify(&words), BdaUse::Never);
}

#[test]
fn classify_with_capability_but_no_store_is_never() {
    let words = module(&[CAPABILITY_SHADER, CAPABILITY_PHYSICAL_STORAGE]);
    assert_eq!(classify(&words), BdaUse::Never);
}

#[test]
fn classify_store_to_physical_pointer_is_writes() {
    let words = module_with_store(STORAGE_PHYSICAL);
    assert_eq!(classify(&words), BdaUse::Writes);
}

#[test]
fn classify_store_to_uniform_pointer_is_never() {
    let words = module_with_store(STORAGE_UNIFORM);
    assert_eq!(classify(&words), BdaUse::Never);
}
