use lampas_shader::{
    Error, MeshInterface, ScalarKind, ScalarType, SpecOverride, Topology, TypeShape,
};

const OP_CAPABILITY: u32 = 17;
const OP_MEMORY_MODEL: u32 = 14;
const OP_ENTRY_POINT: u32 = 15;
const OP_EXECUTION_MODE: u32 = 16;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const MODE_LOCAL_SIZE: u32 = 17;
const MODE_OUTPUT_VERTICES: u32 = 26;
const MODE_OUTPUT_PRIMITIVES_EXT: u32 = 5270;
const MODE_OUTPUT_TRIANGLES_EXT: u32 = 5298;
const MODE_OUTPUT_LINES_EXT: u32 = 5269;
const DECORATION_LOCATION: u32 = 30;
const STORAGE_OUTPUT: u32 = 3;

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

fn module(model: u32, interface: &[u32]) -> Vec<u32> {
    let mut words = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
    words.extend(inst(OP_CAPABILITY, &[1]));
    words.extend(inst(OP_MEMORY_MODEL, &[0, 1]));
    let mut entry = vec![model, 1];
    entry.extend(pack_name("main"));
    entry.extend_from_slice(interface);
    words.extend(inst(OP_ENTRY_POINT, &entry));
    words
}

fn mesh_modes(words: &mut Vec<u32>, topology_mode: u32) {
    words.extend(inst(OP_EXECUTION_MODE, &[1, topology_mode]));
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_OUTPUT_VERTICES, 64]));
    words.extend(inst(
        OP_EXECUTION_MODE,
        &[1, MODE_OUTPUT_PRIMITIVES_EXT, 126],
    ));
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_LOCAL_SIZE, 32, 1, 1]));
}

fn analyze(words: &[u32]) -> Result<MeshInterface, Error> {
    MeshInterface::analyze(words, &SpecOverride::none())
}

#[test]
fn spec_override_none_is_empty() {
    assert!(SpecOverride::none().values.is_empty());
}

#[test]
fn spec_override_of_collects_pairs_with_last_winning() {
    let override_spec = SpecOverride::of(&[(3, 10), (7, 20), (3, 30)]);
    assert_eq!(override_spec.values.len(), 2);
    assert_eq!(override_spec.values.get(&3), Some(&30));
    assert_eq!(override_spec.values.get(&7), Some(&20));
}

#[test]
fn analyze_rejects_non_mesh_module() {
    let words = module(5, &[]);
    assert!(matches!(
        analyze(&words),
        Err(Error::NoStageEntry {
            stage: "mesh or task"
        })
    ));
}

#[test]
fn analyze_rejects_mesh_without_topology_mode() {
    let mut words = module(5365, &[]);
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_LOCAL_SIZE, 32, 1, 1]));
    assert!(matches!(
        analyze(&words),
        Err(Error::NoExecutionMode {
            mode: "OutputTrianglesEXT/OutputLinesEXT/OutputPoints"
        })
    ));
}

#[test]
fn analyze_rejects_mesh_without_output_vertices() {
    let mut words = module(5365, &[]);
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_OUTPUT_TRIANGLES_EXT]));
    assert!(matches!(
        analyze(&words),
        Err(Error::NoExecutionMode {
            mode: "OutputVertices"
        })
    ));
}

#[test]
fn analyze_rejects_mesh_without_output_primitives() {
    let mut words = module(5365, &[]);
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_OUTPUT_TRIANGLES_EXT]));
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_OUTPUT_VERTICES, 64]));
    assert!(matches!(
        analyze(&words),
        Err(Error::NoExecutionMode {
            mode: "OutputPrimitivesEXT"
        })
    ));
}

#[test]
fn analyze_reads_triangle_mesh_interface() {
    let mut words = module(5365, &[]);
    mesh_modes(&mut words, MODE_OUTPUT_TRIANGLES_EXT);
    let interface = analyze(&words).unwrap();
    assert!(!interface.task);
    assert_eq!(interface.topology, Some(Topology::Triangle));
    assert_eq!(interface.max_vertices, 64);
    assert_eq!(interface.max_primitives, 126);
    assert_eq!(interface.local_size, [32, 1, 1]);
    assert!(interface.output.is_empty());
    assert!(interface.payload.is_none());
}

#[test]
fn analyze_reads_line_mesh_topology() {
    let mut words = module(5365, &[]);
    mesh_modes(&mut words, MODE_OUTPUT_LINES_EXT);
    let interface = analyze(&words).unwrap();
    assert_eq!(interface.topology, Some(Topology::Line));
    assert_eq!(interface.max_vertices, 64);
}

#[test]
fn analyze_reads_task_module_without_topology() {
    let mut words = module(5364, &[]);
    words.extend(inst(OP_EXECUTION_MODE, &[1, MODE_LOCAL_SIZE, 8, 2, 1]));
    let interface = analyze(&words).unwrap();
    assert!(interface.task);
    assert_eq!(interface.topology, None);
    assert_eq!(interface.max_vertices, 0);
    assert_eq!(interface.max_primitives, 0);
    assert_eq!(interface.local_size, [8, 2, 1]);
    assert!(interface.output.is_empty());
}

#[test]
fn analyze_reads_output_array_variable() {
    let mut words = module(5365, &[7]);
    mesh_modes(&mut words, MODE_OUTPUT_TRIANGLES_EXT);
    words.extend(inst(OP_TYPE_INT, &[2, 32, 0]));
    words.extend(inst(OP_TYPE_FLOAT, &[3, 32]));
    words.extend(inst(OP_CONSTANT, &[2, 4, 3]));
    words.extend(inst(OP_TYPE_ARRAY, &[5, 3, 4]));
    words.extend(inst(OP_TYPE_POINTER, &[6, STORAGE_OUTPUT, 5]));
    words.extend(inst(OP_DECORATE, &[7, DECORATION_LOCATION, 0]));
    words.extend(inst(OP_VARIABLE, &[6, 7, STORAGE_OUTPUT]));
    let interface = analyze(&words).unwrap();
    assert_eq!(interface.output.len(), 1);
    let output = &interface.output[0];
    assert_eq!(output.id, 7);
    assert_eq!(output.location, Some(0));
    assert_eq!(output.component, None);
    assert_eq!(output.built_in, None);
    assert!(!output.flat);
    assert!(!output.per_primitive);
    assert_eq!(output.array_length, 3);
    assert_eq!(output.element_type, 3);
    assert_eq!(output.array_type, 5);
    assert_eq!(output.element_stride, 4);
    assert_eq!(
        output.element,
        TypeShape::Scalar(ScalarType {
            kind: ScalarKind::Float,
            width: 32,
        })
    );
    assert!(!output.indices());
}

#[test]
fn analyze_rejects_output_variable_that_is_not_an_array() {
    let mut words = module(5365, &[6]);
    mesh_modes(&mut words, MODE_OUTPUT_TRIANGLES_EXT);
    words.extend(inst(OP_TYPE_FLOAT, &[3, 32]));
    words.extend(inst(OP_TYPE_POINTER, &[5, STORAGE_OUTPUT, 3]));
    words.extend(inst(OP_VARIABLE, &[5, 6, STORAGE_OUTPUT]));
    assert!(matches!(
        analyze(&words),
        Err(Error::OutputNotArray {
            variable: 6,
            type_id: 3
        })
    ));
}
