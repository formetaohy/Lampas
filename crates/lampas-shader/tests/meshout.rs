use lampas_shader::meshout::{
    DEFAULT_SPEC_ID, MESH_COUNTS_OFFSET, MESH_HEADER_BYTES, TASK_COUNTS_OFFSET, TASK_PAYLOAD_OFFSET,
};
use lampas_shader::{Error, InstrumentConfig, MeshOutput, OutputSlot, TaskOutput, instrument};

#[test]
fn layout_constants_match_source_values() {
    assert_eq!(MESH_COUNTS_OFFSET, 0);
    assert_eq!(MESH_HEADER_BYTES, 32);
    assert_eq!(TASK_COUNTS_OFFSET, 0);
    assert_eq!(TASK_PAYLOAD_OFFSET, 32);
    assert_eq!(DEFAULT_SPEC_ID, 63);
}

#[test]
fn output_slot_region_size_is_stride_times_length() {
    let slot = OutputSlot {
        variable: 7,
        name: "position".to_owned(),
        location: Some(0),
        component: None,
        built_in: None,
        flat: false,
        offset: 32,
        stride: 12,
        array_length: 9,
        leaf: vec![],
    };
    assert_eq!(slot.region_size(), 108);
}

#[test]
fn mesh_output_meshlet_offset_scales_by_stride() {
    let output = MeshOutput {
        meshlet_stride: 256,
        counts_offset: MESH_COUNTS_OFFSET,
        indices_offset: MESH_HEADER_BYTES,
        indices_bytes: 0,
        vertex_data_offset: MESH_HEADER_BYTES,
        primitive_data_offset: MESH_HEADER_BYTES,
        indices_per_primitive: 3,
        max_vertices: 64,
        max_primitives: 126,
        vertex_slot: vec![],
        primitive_slot: vec![],
        index_slot: None,
        spec_id: DEFAULT_SPEC_ID,
    };
    assert_eq!(output.meshlet_offset(0), 0);
    assert_eq!(output.meshlet_offset(1), 256);
    assert_eq!(output.meshlet_offset(41), 10_496);
}

#[test]
fn task_output_slot_offset_scales_by_stride() {
    let output = TaskOutput {
        slot_stride: 48,
        counts_offset: TASK_COUNTS_OFFSET,
        payload_offset: TASK_PAYLOAD_OFFSET,
        payload_bytes: 0,
        payload_leaf: vec![],
        spec_id: 7,
    };
    assert_eq!(output.slot_offset(0), 0);
    assert_eq!(output.slot_offset(3), 144);
}

#[test]
fn instrument_config_default_is_empty() {
    let config = InstrumentConfig::default();
    assert_eq!(config.spec_id, None);
    assert!(config.spec_value.is_empty());
    assert!(config.relay.is_none());
    assert_eq!(config.slots, 0);
}

#[test]
fn instrument_rejects_compute_module() {
    let mut words = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
    words.extend([((2) << 16) | 17, 1]);
    words.extend([((3) << 16) | 14, 0, 1]);
    words.extend([((5) << 16) | 15, 5, 1, 0x6E69_616D, 0]);
    let result = instrument(&words, &InstrumentConfig::default());
    assert!(matches!(
        result,
        Err(Error::NoStageEntry {
            stage: "mesh or task"
        })
    ));
}
