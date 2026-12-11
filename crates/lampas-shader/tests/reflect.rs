use lampas_shader::{Disassembly, Error, Reflection, ShaderStage};

const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_EXECUTION_MODE_ID: u32 = 331;
const OP_NAME: u32 = 5;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const MODE_LOCAL_SIZE: u32 = 17;
const MODE_LOCAL_SIZE_ID: u32 = 38;
const DECORATION_OFFSET: u32 = 35;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;
const STORAGE_PUSH_CONSTANT: u32 = 9;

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

fn header() -> Vec<u32> {
    vec![0x0723_0203, 0x0001_0000, 0, 100, 0]
}

fn entry_module(model: u32, name: &str, interface: &[u32]) -> Vec<u32> {
    let mut words = header();
    words.extend(inst(OP_CAPABILITY, &[1]));
    words.extend(inst(OP_MEMORY_MODEL, &[0, 1]));
    let mut operands = vec![model, 1];
    operands.extend(pack_name(name));
    operands.extend_from_slice(interface);
    words.extend(inst(OP_ENTRY_POINT, &operands));
    words
}

#[test]
fn parse_rejects_empty_words() {
    assert!(matches!(Reflection::parse(&[]), Err(Error::Empty)));
    assert!(matches!(Disassembly::parse(&[]), Err(Error::Empty)));
}

#[test]
fn parse_rejects_bad_magic() {
    let words = [0x0302_2307, 0x0001_0000, 0, 2, 0];
    assert!(matches!(Reflection::parse(&words), Err(Error::Parse(_))));
}

#[test]
fn parse_rejects_truncated_header() {
    let words = [0x0723_0203, 0x0001_0000, 0];
    assert!(matches!(Reflection::parse(&words), Err(Error::Parse(_))));
}

#[test]
fn parse_rejects_module_without_memory_model() {
    let mut words = header();
    words.extend(inst(OP_CAPABILITY, &[1]));
    assert!(matches!(
        Reflection::parse(&words),
        Err(Error::NoMemoryModel)
    ));
}

#[test]
fn parse_rejects_module_without_entry_point() {
    let mut words = header();
    words.extend(inst(OP_CAPABILITY, &[1]));
    words.extend(inst(OP_MEMORY_MODEL, &[0, 1]));
    assert!(matches!(
        Reflection::parse(&words),
        Err(Error::NoEntryPoint)
    ));
}

#[test]
fn parse_reads_entry_point_name_and_stage() {
    let mut words = entry_module(5, "main", &[]);
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_LOCAL_SIZE, 8, 4, 2]));
    let reflection = Reflection::parse(&words).unwrap();
    assert_eq!(reflection.entry_points.len(), 1);
    let entry = &reflection.entry_points[0];
    assert_eq!(entry.name, "main");
    assert_eq!(entry.stage, ShaderStage::Compute);
    assert_eq!(entry.workgroup_size, [8, 4, 2]);
    assert!(entry.interface.is_empty());
    assert!(reflection.bindings.is_empty());
    assert_eq!(reflection.push_constant_bytes, 0);
    assert_eq!(reflection.bindings_of(0).unwrap().len(), 0);
    assert!(reflection.bindings_of(1).is_none());
}

#[test]
fn parse_maps_every_execution_model_to_its_stage() {
    let cases = [
        (0, ShaderStage::Vertex),
        (1, ShaderStage::TessellationControl),
        (2, ShaderStage::TessellationEvaluation),
        (3, ShaderStage::Geometry),
        (4, ShaderStage::Fragment),
        (5, ShaderStage::Compute),
        (6, ShaderStage::Compute),
        (5267, ShaderStage::Task),
        (5268, ShaderStage::Mesh),
        (5313, ShaderStage::RayGeneration),
        (5314, ShaderStage::Intersection),
        (5315, ShaderStage::AnyHit),
        (5316, ShaderStage::ClosestHit),
        (5317, ShaderStage::Miss),
        (5318, ShaderStage::Callable),
        (5364, ShaderStage::Task),
        (5365, ShaderStage::Mesh),
    ];
    for (model, stage) in cases {
        let words = entry_module(model, "main", &[]);
        let reflection = Reflection::parse(&words).unwrap();
        assert_eq!(reflection.entry_points.len(), 1, "model {model}");
        assert_eq!(reflection.entry_points[0].stage, stage, "model {model}");
        assert_eq!(reflection.entry_points[0].workgroup_size, [0, 0, 0]);
    }
}

#[test]
fn parse_reads_entry_point_name_with_trailing_text() {
    let words = entry_module(4, "shade-pixel", &[]);
    let reflection = Reflection::parse(&words).unwrap();
    assert_eq!(reflection.entry_points[0].name, "shade-pixel");
}

#[test]
fn parse_reads_local_size_id_through_constants() {
    let mut words = entry_module(5, "main", &[]);
    words.extend(inst(OP_TYPE_INT, &[2, 32, 0]));
    words.extend(inst(OP_CONSTANT, &[2, 3, 16]));
    words.extend(inst(OP_CONSTANT, &[2, 4, 1]));
    words.extend(inst(OP_CONSTANT, &[2, 5, 1]));
    words.extend(inst(
        OP_EXECUTION_MODE_ID,
        &[1, MODE_LOCAL_SIZE_ID, 3, 4, 5],
    ));
    let reflection = Reflection::parse(&words).unwrap();
    assert_eq!(reflection.entry_points[0].workgroup_size, [16, 1, 1]);
}

#[test]
fn parse_collects_uniform_buffer_binding() {
    let mut words = entry_module(5, "main", &[5]);
    let mut name_words = vec![5];
    name_words.extend(pack_name("ubo"));
    words.extend(inst(OP_NAME, &name_words));
    words.extend(inst(OP_TYPE_INT, &[2, 32, 0]));
    words.extend(inst(OP_TYPE_STRUCT, &[3, 2]));
    words.extend(inst(OP_TYPE_POINTER, &[4, STORAGE_UNIFORM, 3]));
    words.extend(inst(OP_DECORATE, &[5, DECORATION_DESCRIPTOR_SET, 0]));
    words.extend(inst(OP_DECORATE, &[5, DECORATION_BINDING, 2]));
    words.extend(inst(OP_MEMBER_DECORATE, &[3, 0, DECORATION_OFFSET, 0]));
    words.extend(inst(OP_VARIABLE, &[4, 5, STORAGE_UNIFORM]));
    let reflection = Reflection::parse(&words).unwrap();
    assert_eq!(reflection.entry_points[0].interface, vec![5]);
    assert_eq!(reflection.bindings.len(), 1);
    let binding = &reflection.bindings[0];
    assert_eq!(binding.group, 0);
    assert_eq!(binding.binding, 2);
    assert_eq!(binding.variable, 5);
    assert_eq!(binding.name, "ubo");
    assert_eq!(binding.buffer_size, Some(4));
    assert!(binding.kind.buffered());
    let visible = reflection.bindings_of(0).unwrap();
    assert_eq!(visible.len(), 1);
    assert_eq!(visible[0].variable, 5);
}

#[test]
fn parse_collects_readonly_storage_buffer_binding() {
    let mut words = entry_module(5, "main", &[5]);
    words.extend(inst(OP_TYPE_INT, &[2, 32, 0]));
    words.extend(inst(OP_TYPE_STRUCT, &[3, 2]));
    words.extend(inst(OP_TYPE_POINTER, &[4, STORAGE_STORAGE_BUFFER, 3]));
    words.extend(inst(OP_DECORATE, &[5, DECORATION_DESCRIPTOR_SET, 1]));
    words.extend(inst(OP_DECORATE, &[5, DECORATION_BINDING, 0]));
    words.extend(inst(OP_MEMBER_DECORATE, &[3, 0, DECORATION_OFFSET, 0]));
    words.extend(inst(OP_MEMBER_DECORATE, &[3, 0, 24]));
    words.extend(inst(OP_VARIABLE, &[4, 5, STORAGE_STORAGE_BUFFER]));
    let reflection = Reflection::parse(&words).unwrap();
    assert_eq!(reflection.bindings.len(), 1);
    let binding = &reflection.bindings[0];
    assert_eq!(binding.group, 1);
    assert_eq!(binding.binding, 0);
    assert_eq!(binding.kind.name(), "readonly storage buffer");
    assert_eq!(binding.buffer_size, Some(4));
}

#[test]
fn parse_reads_push_constant_bytes_from_struct_layout() {
    let mut words = entry_module(5, "main", &[]);
    words.extend(inst(OP_TYPE_INT, &[2, 32, 0]));
    words.extend(inst(OP_TYPE_STRUCT, &[3, 2, 2]));
    words.extend(inst(OP_TYPE_POINTER, &[4, STORAGE_PUSH_CONSTANT, 3]));
    words.extend(inst(OP_MEMBER_DECORATE, &[3, 0, DECORATION_OFFSET, 0]));
    words.extend(inst(OP_MEMBER_DECORATE, &[3, 1, DECORATION_OFFSET, 4]));
    words.extend(inst(OP_VARIABLE, &[4, 5, STORAGE_PUSH_CONSTANT]));
    let reflection = Reflection::parse(&words).unwrap();
    assert_eq!(reflection.push_constant_bytes, 8);
    assert!(reflection.bindings.is_empty());
}

#[test]
fn parse_rejects_push_constant_without_layout() {
    let mut words = entry_module(5, "main", &[]);
    words.extend(inst(OP_TYPE_INT, &[2, 32, 0]));
    words.extend(inst(25, &[3, 2, 1, 0, 0, 0, 1, 0]));
    words.extend(inst(OP_TYPE_POINTER, &[4, STORAGE_PUSH_CONSTANT, 3]));
    words.extend(inst(OP_VARIABLE, &[4, 5, STORAGE_PUSH_CONSTANT]));
    assert!(matches!(
        Reflection::parse(&words),
        Err(Error::UnsupportedLayout { type_id: 3 })
    ));
}

#[test]
fn disassembly_round_trips_entry_point_text() {
    let words = entry_module(5, "main", &[]);
    let disassembly = Disassembly::parse(&words).unwrap();
    let text = disassembly.text();
    assert!(text.contains("OpEntryPoint"), "{text}");
    assert!(text.contains("GLCompute"), "{text}");
    assert!(text.contains("main"), "{text}");
}
