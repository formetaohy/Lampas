use std::collections::{BTreeMap, BTreeSet};

use lampas_core::{GraphicsApi, ObjectId};
use lampas_frame::Capture;
use lampas_frame::capture::ResourceContent;
use lampas_model::vulkan::{
    AccelerationStructure, AccelerationStructureBuild, BufferSlice, BuildGeometry, BuildRange,
    BuildRanges, Completeness, Content, ContentGap, ContentSnapshot, ContentStage, IndirectBuild,
    Object,
};
use lampas_replay::Error;
use lampas_replay::scan::{
    BuildPosition, acceleration_dependencies, build_instance_stage, instance_references,
};

const FRAME: u32 = 7;
const PARENT_ADDRESS: u64 = 0x1000;
const CHILD_ADDRESS: u64 = 0x2000;
const OTHER_ADDRESS: u64 = 0x3000;

fn id(raw: u32) -> ObjectId {
    ObjectId::from_raw(raw)
}

fn parent() -> ObjectId {
    id(11)
}

fn child() -> ObjectId {
    id(12)
}

fn other() -> ObjectId {
    id(13)
}

fn instance_buffer() -> ObjectId {
    id(21)
}

fn range_buffer() -> ObjectId {
    id(22)
}

fn range_data(ranges: &[(u32, u32)]) -> Vec<u8> {
    let mut data = vec![0_u8; 16 * ranges.len().max(1)];
    for (index, (count, offset)) in ranges.iter().enumerate() {
        data[index * 16..index * 16 + 4].copy_from_slice(&count.to_le_bytes());
        data[index * 16 + 4..index * 16 + 8].copy_from_slice(&offset.to_le_bytes());
    }
    data
}

fn instance_data(references: &[u64]) -> Vec<u8> {
    let mut data = vec![0_u8; 64 * references.len().max(1)];
    for (index, reference) in references.iter().enumerate() {
        let at = index * 64 + 56;
        data[at..at + 8].copy_from_slice(&reference.to_le_bytes());
    }
    data
}

fn buffer_snapshot(stage: ContentStage, buffer: ObjectId, data: Vec<u8>) -> ContentSnapshot {
    ContentSnapshot {
        stage,
        layouts: Vec::new(),
        content: Content::Buffer { buffer, data },
        completeness: Completeness::complete(),
    }
}

fn capture_with(start: Option<Vec<u8>>, end: Option<Vec<u8>>) -> Capture {
    let mut capture = Capture::blank(GraphicsApi::Vulkan);
    for (structure, address) in [
        (parent(), PARENT_ADDRESS),
        (child(), CHILD_ADDRESS),
        (other(), OTHER_ADDRESS),
    ] {
        capture.objects.insert(
            structure,
            None,
            format!("as-{}", structure.raw()),
            Object::AccelerationStructure(AccelerationStructure {
                device_address: address,
                ..Default::default()
            }),
        );
    }
    let mut content = ResourceContent::default();
    if let Some(data) = start {
        content.insert(buffer_snapshot(
            ContentStage::Start,
            instance_buffer(),
            data,
        ));
    }
    if let Some(data) = end {
        content.insert(buffer_snapshot(ContentStage::End, instance_buffer(), data));
    }
    capture.contents.insert((FRAME, instance_buffer()), content);
    capture
}

fn capture_with_range_snapshots(
    capture: &mut Capture,
    start: Option<Vec<u8>>,
    end: Option<Vec<u8>>,
) {
    let mut content = ResourceContent::default();
    if let Some(data) = start {
        content.insert(buffer_snapshot(ContentStage::Start, range_buffer(), data));
    }
    if let Some(data) = end {
        content.insert(buffer_snapshot(ContentStage::End, range_buffer(), data));
    }
    capture.contents.insert((FRAME, range_buffer()), content);
}

fn instance_build(destination: ObjectId, ranges: BuildRanges) -> AccelerationStructureBuild {
    AccelerationStructureBuild {
        destination,
        source: None,
        flags: 0,
        mode: 0,
        geometries: vec![BuildGeometry::Instances {
            flags: 0,
            instances: BufferSlice {
                buffer: instance_buffer(),
                offset: 0,
            },
        }],
        ranges,
        scratch: BufferSlice {
            buffer: ObjectId::NONE,
            offset: 0,
        },
    }
}

fn direct_build(destination: ObjectId, primitives: u32) -> AccelerationStructureBuild {
    instance_build(
        destination,
        BuildRanges::Direct(vec![BuildRange {
            primitive_count: primitives,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        }]),
    )
}

fn indirect_build(destination: ObjectId) -> AccelerationStructureBuild {
    instance_build(
        destination,
        BuildRanges::Indirect {
            indirect: IndirectBuild {
                address: BufferSlice {
                    buffer: range_buffer(),
                    offset: 0,
                },
                stride: 16,
                geometry_count: 1,
            },
            max_primitive_counts: vec![1],
        },
    )
}

fn writes(positions: &[BuildPosition]) -> BTreeMap<ObjectId, Vec<BuildPosition>> {
    BTreeMap::from([(instance_buffer(), positions.to_vec())])
}

fn dependencies(
    capture: &Capture,
    positioned: &[(BuildPosition, AccelerationStructureBuild)],
    write_positions: &BTreeMap<ObjectId, Vec<BuildPosition>>,
) -> Result<BTreeMap<ObjectId, BTreeSet<ObjectId>>, Error> {
    dependencies_with_unpositioned(capture, positioned, write_positions, &BTreeSet::new())
}

fn dependencies_with_unpositioned(
    capture: &Capture,
    positioned: &[(BuildPosition, AccelerationStructureBuild)],
    write_positions: &BTreeMap<ObjectId, Vec<BuildPosition>>,
    unpositioned_writers: &BTreeSet<ObjectId>,
) -> Result<BTreeMap<ObjectId, BTreeSet<ObjectId>>, Error> {
    acceleration_dependencies(
        capture,
        FRAME,
        positioned,
        write_positions,
        unpositioned_writers,
    )
}

fn rejected(result: Result<BTreeMap<ObjectId, BTreeSet<ObjectId>>, Error>, needle: &str) {
    match result {
        Err(Error::UnsupportedCapture(message)) => {
            assert!(message.contains(needle), "message: {message}");
        }
        Err(error) => panic!("expected UnsupportedCapture, got {error}"),
        Ok(found) => panic!("expected rejection, got dependencies {found:?}"),
    }
}

#[test]
fn frame_build_reads_start_snapshot_when_rewritten_only_after() {
    let capture = capture_with(
        Some(instance_data(&[CHILD_ADDRESS])),
        Some(instance_data(&[0])),
    );
    let build = direct_build(parent(), 1);
    let found = dependencies(
        &capture,
        &[(BuildPosition(10, 3), build)],
        &writes(&[BuildPosition(10, 5)]),
    )
    .unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn frame_build_reads_end_snapshot_when_rewritten_only_before() {
    let capture = capture_with(
        Some(instance_data(&[0])),
        Some(instance_data(&[CHILD_ADDRESS])),
    );
    let build = direct_build(parent(), 1);
    let found = dependencies(
        &capture,
        &[(BuildPosition(10, 3), build)],
        &writes(&[BuildPosition(10, 1)]),
    )
    .unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn frame_build_reads_end_snapshot_when_never_rewritten() {
    let capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    let build = direct_build(parent(), 1);
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn frame_build_rewritten_on_both_sides_is_rejected() {
    let capture = capture_with(
        Some(instance_data(&[CHILD_ADDRESS])),
        Some(instance_data(&[CHILD_ADDRESS])),
    );
    let build = direct_build(parent(), 1);
    let result = dependencies(
        &capture,
        &[(BuildPosition(10, 3), build)],
        &writes(&[BuildPosition(10, 1), BuildPosition(10, 5)]),
    );
    rejected(result, "both sides");
}

#[test]
fn frame_build_without_selected_start_snapshot_is_rejected() {
    let capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    let build = direct_build(parent(), 1);
    let result = dependencies(
        &capture,
        &[(BuildPosition(10, 3), build)],
        &writes(&[BuildPosition(10, 5)]),
    );
    rejected(result, "no start-of-frame snapshot");
}

#[test]
fn frame_build_without_selected_end_snapshot_is_rejected() {
    let capture = capture_with(Some(instance_data(&[CHILD_ADDRESS])), None);
    let build = direct_build(parent(), 1);
    let result = dependencies(
        &capture,
        &[(BuildPosition(10, 3), build)],
        &writes(&[BuildPosition(10, 1)]),
    );
    rejected(result, "no end-of-frame snapshot");
}

#[test]
fn prestate_build_prefers_start_snapshot_even_when_rewritten() {
    let mut capture = capture_with(
        Some(instance_data(&[CHILD_ADDRESS])),
        Some(instance_data(&[0])),
    );
    capture
        .acceleration_builds
        .insert(parent(), vec![direct_build(parent(), 1)]);
    let found = dependencies(
        &capture,
        &[],
        &writes(&[BuildPosition(10, 1), BuildPosition(10, 5)]),
    )
    .unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn prestate_build_falls_back_to_end_snapshot_without_writes() {
    let mut capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    capture
        .acceleration_builds
        .insert(parent(), vec![direct_build(parent(), 1)]);
    let found = dependencies(&capture, &[], &BTreeMap::new()).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn prestate_build_without_start_snapshot_and_with_writes_is_rejected() {
    let mut capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    capture
        .acceleration_builds
        .insert(parent(), vec![direct_build(parent(), 1)]);
    let result = dependencies(&capture, &[], &writes(&[BuildPosition(10, 1)]));
    rejected(result, "no start-of-frame snapshot");
}

#[test]
fn prestate_build_without_any_snapshot_is_rejected() {
    let mut capture = capture_with(None, None);
    capture
        .acceleration_builds
        .insert(parent(), vec![direct_build(parent(), 1)]);
    let result = dependencies(&capture, &[], &BTreeMap::new());
    rejected(result, "no start-of-frame snapshot");
}

#[test]
fn frame_build_with_incomplete_selected_snapshot_is_rejected() {
    let mut capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    let content = capture
        .contents
        .get_mut(&(FRAME, instance_buffer()))
        .unwrap();
    content.end.as_mut().unwrap().completeness = Completeness {
        gaps: vec![ContentGap::Unexplained],
    };
    let build = direct_build(parent(), 1);
    let result = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new());
    rejected(result, "incomplete");
}

#[test]
fn unknown_instance_address_is_rejected() {
    let capture = capture_with(None, Some(instance_data(&[0x9999])));
    let build = direct_build(parent(), 1);
    let result = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new());
    rejected(result, "never recorded");
}

#[test]
fn self_reference_is_not_a_dependency() {
    let capture = capture_with(None, Some(instance_data(&[PARENT_ADDRESS])));
    let build = direct_build(parent(), 1);
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert!(found[&parent()].is_empty());
}

#[test]
fn every_instance_contributes_its_dependency() {
    let capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS, OTHER_ADDRESS])));
    let build = direct_build(parent(), 2);
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child(), other()]));
}

#[test]
fn triangles_geometry_contributes_no_dependencies() {
    let capture = capture_with(None, None);
    let build = AccelerationStructureBuild {
        destination: parent(),
        source: None,
        flags: 0,
        mode: 0,
        geometries: vec![BuildGeometry::Triangles {
            flags: 0,
            vertex: BufferSlice {
                buffer: instance_buffer(),
                offset: 0,
            },
            vertex_format: 0,
            vertex_stride: 12,
            max_vertex: 3,
            index: None,
            index_type: 0,
            transform: None,
        }],
        ranges: BuildRanges::Direct(vec![BuildRange {
            primitive_count: 1,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        }]),
        scratch: BufferSlice {
            buffer: ObjectId::NONE,
            offset: 0,
        },
    };
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert!(found[&parent()].is_empty());
}

#[test]
fn indirect_build_reads_declared_range_from_range_buffer() {
    let mut capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS, OTHER_ADDRESS])));
    capture_with_range_snapshots(&mut capture, None, Some(range_data(&[(1, 0)])));
    let build = indirect_build(parent());
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn indirect_build_ignores_nonzero_qwords_outside_declared_range() {
    let mut capture = capture_with(
        None,
        Some(instance_data(&[CHILD_ADDRESS, 0x9999, OTHER_ADDRESS])),
    );
    capture_with_range_snapshots(&mut capture, None, Some(range_data(&[(1, 0)])));
    let build = indirect_build(parent());
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn indirect_build_applies_nonzero_primitive_offset() {
    let mut capture = capture_with(None, Some(instance_data(&[OTHER_ADDRESS, CHILD_ADDRESS])));
    capture_with_range_snapshots(&mut capture, None, Some(range_data(&[(1, 64)])));
    let build = indirect_build(parent());
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn indirect_build_without_range_snapshot_is_rejected() {
    let capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    let build = indirect_build(parent());
    let result = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new());
    rejected(result, "no end-of-frame snapshot");
}

#[test]
fn indirect_build_reads_range_buffer_at_its_own_stage() {
    let mut capture = capture_with(
        Some(instance_data(&[CHILD_ADDRESS, OTHER_ADDRESS])),
        Some(instance_data(&[OTHER_ADDRESS, CHILD_ADDRESS])),
    );
    capture_with_range_snapshots(
        &mut capture,
        Some(range_data(&[(1, 64)])),
        Some(range_data(&[(1, 0)])),
    );
    let build = indirect_build(parent());
    let write_positions = BTreeMap::from([
        (instance_buffer(), vec![BuildPosition(10, 5)]),
        (range_buffer(), vec![BuildPosition(10, 1)]),
    ]);
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &write_positions).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn indirect_build_with_unknown_instance_address_is_rejected() {
    let mut capture = capture_with(None, Some(instance_data(&[0x9999])));
    capture_with_range_snapshots(&mut capture, None, Some(range_data(&[(1, 0)])));
    let build = indirect_build(parent());
    let result = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new());
    rejected(result, "never recorded");
}

#[test]
fn indirect_build_reads_range_at_address_offset_and_stride() {
    let mut capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS, OTHER_ADDRESS])));
    let mut ranges = vec![0_u8; 64];
    ranges[16..20].copy_from_slice(&1_u32.to_le_bytes());
    ranges[48..52].copy_from_slice(&1_u32.to_le_bytes());
    ranges[52..56].copy_from_slice(&64_u32.to_le_bytes());
    capture_with_range_snapshots(&mut capture, None, Some(ranges));
    let geometry = BuildGeometry::Instances {
        flags: 0,
        instances: BufferSlice {
            buffer: instance_buffer(),
            offset: 0,
        },
    };
    let build = AccelerationStructureBuild {
        destination: parent(),
        source: None,
        flags: 0,
        mode: 0,
        geometries: vec![geometry.clone(), geometry],
        ranges: BuildRanges::Indirect {
            indirect: IndirectBuild {
                address: BufferSlice {
                    buffer: range_buffer(),
                    offset: 16,
                },
                stride: 32,
                geometry_count: 2,
            },
            max_primitive_counts: vec![1, 1],
        },
        scratch: BufferSlice {
            buffer: ObjectId::NONE,
            offset: 0,
        },
    };
    let found = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new()).unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child(), other()]));
}

#[test]
fn indirect_build_range_beyond_range_buffer_is_rejected() {
    let mut capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    capture_with_range_snapshots(&mut capture, None, Some(vec![0_u8; 8]));
    let build = indirect_build(parent());
    let result = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new());
    rejected(result, "shorter than geometry 0");
}

#[test]
fn shader_unpositioned_writer_blocks_frame_build_stage() {
    let capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    let build = direct_build(parent(), 1);
    let result = dependencies_with_unpositioned(
        &capture,
        &[(BuildPosition(10, 3), build)],
        &BTreeMap::new(),
        &BTreeSet::from([instance_buffer()]),
    );
    rejected(result, "shader command");
}

#[test]
fn prestate_end_fallback_rejected_with_shader_writer() {
    let mut capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    capture
        .acceleration_builds
        .insert(parent(), vec![direct_build(parent(), 1)]);
    let result = dependencies_with_unpositioned(
        &capture,
        &[],
        &BTreeMap::new(),
        &BTreeSet::from([instance_buffer()]),
    );
    rejected(result, "shader command");
}

#[test]
fn prestate_start_snapshot_still_proves_with_shader_writer() {
    let mut capture = capture_with(
        Some(instance_data(&[CHILD_ADDRESS])),
        Some(instance_data(&[OTHER_ADDRESS])),
    );
    capture
        .acceleration_builds
        .insert(parent(), vec![direct_build(parent(), 1)]);
    let found = dependencies_with_unpositioned(
        &capture,
        &[],
        &BTreeMap::new(),
        &BTreeSet::from([instance_buffer()]),
    )
    .unwrap();
    assert_eq!(found[&parent()], BTreeSet::from([child()]));
}

#[test]
fn build_instance_stage_decision_table() {
    let build = BuildPosition(10, 3);
    let buffer = instance_buffer();
    assert_eq!(
        build_instance_stage(&[], build, parent(), buffer, false).unwrap(),
        ContentStage::End
    );
    assert_eq!(
        build_instance_stage(&[BuildPosition(10, 1)], build, parent(), buffer, false).unwrap(),
        ContentStage::End
    );
    assert_eq!(
        build_instance_stage(&[BuildPosition(10, 5)], build, parent(), buffer, false).unwrap(),
        ContentStage::Start
    );
    assert_eq!(
        build_instance_stage(&[BuildPosition(10, 3)], build, parent(), buffer, false).unwrap(),
        ContentStage::End
    );
    assert_eq!(
        build_instance_stage(&[BuildPosition(9, 99)], build, parent(), buffer, false).unwrap(),
        ContentStage::End
    );
    assert_eq!(
        build_instance_stage(&[BuildPosition(11, 0)], build, parent(), buffer, false).unwrap(),
        ContentStage::Start
    );
    match build_instance_stage(
        &[BuildPosition(10, 1), BuildPosition(10, 5)],
        build,
        parent(),
        buffer,
        false,
    ) {
        Err(Error::UnsupportedCapture(message)) => {
            assert!(message.contains("both sides"), "message: {message}");
        }
        other => panic!("expected both-sides rejection, got {other:?}"),
    }
    match build_instance_stage(&[], build, parent(), buffer, true) {
        Err(Error::UnsupportedCapture(message)) => {
            assert!(message.contains("shader command"), "message: {message}");
            assert!(message.contains("#11"), "message: {message}");
            assert!(message.contains("#21"), "message: {message}");
        }
        other => panic!("expected shader-writer rejection, got {other:?}"),
    }
}

fn instances_mut(build: &mut AccelerationStructureBuild) -> &mut BufferSlice {
    match &mut build.geometries[0] {
        BuildGeometry::Instances { instances, .. } => instances,
        other => panic!("expected instances geometry, got {other:?}"),
    }
}

#[test]
fn direct_instance_beyond_captured_bytes_is_rejected() {
    let capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    let build = direct_build(parent(), 2);
    let result = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new());
    rejected(result, "beyond");
}

#[test]
fn direct_instance_offset_overflow_is_rejected() {
    let mut build = direct_build(parent(), 1);
    instances_mut(&mut build).offset = u64::MAX - 8;
    let range = BuildRange {
        primitive_count: 1,
        ..Default::default()
    };
    let result = instance_references(&build, 0, range, &instance_data(&[CHILD_ADDRESS]));
    match result {
        Err(Error::UnsupportedCapture(message)) => assert!(message.contains("overflows")),
        other => panic!("expected overflow rejection, got {other:?}"),
    }
}

#[test]
fn direct_build_without_range_for_geometry_is_rejected() {
    let capture = capture_with(None, Some(instance_data(&[CHILD_ADDRESS])));
    let build = instance_build(parent(), BuildRanges::Direct(Vec::new()));
    let result = dependencies(&capture, &[(BuildPosition(10, 3), build)], &BTreeMap::new());
    rejected(result, "no build range");
}

#[test]
fn indirect_instance_offset_overflow_is_rejected() {
    let mut build = indirect_build(parent());
    instances_mut(&mut build).offset = u64::MAX - 8;
    let range = BuildRange {
        primitive_count: 1,
        ..Default::default()
    };
    let result = instance_references(&build, 0, range, &instance_data(&[CHILD_ADDRESS]));
    match result {
        Err(Error::UnsupportedCapture(message)) => assert!(message.contains("overflows")),
        other => panic!("expected overflow rejection, got {other:?}"),
    }
}
