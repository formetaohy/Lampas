use lampas_core::ObjectId;
use lampas_format::ChunkId;
use lampas_format::chunk::ids;
use lampas_format::policy::Category;
use lampas_model::record::CommandRun;
use lampas_model::vulkan::{
    CaptureInfo, ContentSamples, ContentStage, InstanceInfo, PhysicalDeviceInfo, QueryPoolReset,
    QueueInfo, RecordingBegin,
};
use lampas_model::{Error, Record};

fn round_trip(record: &Record) -> Record {
    let bytes = record.encode().unwrap();
    Record::decode(record.chunk_id(), &bytes).unwrap()
}

#[test]
fn frame_begin_round_trip_and_identity() {
    let record = Record::FrameBegin(17);
    let decoded = round_trip(&record);
    assert!(matches!(decoded, Record::FrameBegin(17)));
    assert_eq!(record.chunk_id(), ids::FRAME_BEGIN);
    assert_eq!(record.category(), Category::Metadata);
    assert_eq!(record.encode().unwrap(), 17_u32.to_le_bytes());
}

#[test]
fn frame_end_round_trip_and_identity() {
    let record = Record::FrameEnd(3);
    let decoded = round_trip(&record);
    assert!(matches!(decoded, Record::FrameEnd(3)));
    assert_eq!(record.chunk_id(), ids::FRAME_END);
}

#[test]
fn object_destroyed_round_trip_preserves_id() {
    let record = Record::ObjectDestroyed(ObjectId::from_raw(991));
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::ObjectDestroyed(id) if id == ObjectId::from_raw(991)
    ));
    assert_eq!(record.chunk_id(), ids::OBJECT_DESTROYED);
    assert_eq!(record.encode().unwrap(), 991_u32.to_le_bytes());
}

#[test]
fn object_named_round_trip_preserves_id_and_name() {
    let record = Record::ObjectNamed {
        id: ObjectId::from_raw(5),
        name: "main buffer".to_owned(),
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::ObjectNamed { id, ref name }
            if id == ObjectId::from_raw(5) && name == "main buffer"
    ));
    assert_eq!(record.chunk_id(), ids::OBJECT_NAMED);
}

#[test]
fn buffer_address_round_trip_preserves_fields() {
    let record = Record::BufferAddress {
        buffer: ObjectId::from_raw(9),
        address: 0x0000_7F00_0000_1000,
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::BufferAddress { buffer, address }
            if buffer == ObjectId::from_raw(9) && address == 0x0000_7F00_0000_1000
    ));
    assert_eq!(record.chunk_id(), ids::BUFFER_ADDRESS);
}

#[test]
fn warning_round_trip_preserves_message() {
    let record = Record::Warning("capture gap detected".to_owned());
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::Warning(ref message) if message == "capture gap detected"
    ));
    assert_eq!(record.chunk_id(), ids::WARNING);
}

#[test]
fn replay_blocker_round_trip_preserves_reason() {
    let record = Record::ReplayBlocker("unsupported extension".to_owned());
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::ReplayBlocker(ref reason) if reason == "unsupported extension"
    ));
    assert_eq!(record.chunk_id(), ids::REPLAY_BLOCKER);
}

#[test]
fn command_index_round_trip_preserves_runs() {
    let record = Record::CommandIndex {
        runs: vec![
            CommandRun {
                recording: 1,
                offset: 0,
                commands: 12,
            },
            CommandRun {
                recording: 2,
                offset: 4096,
                commands: 0,
            },
        ],
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::CommandIndex { ref runs }
            if runs.len() == 2
                && runs[0].recording == 1
                && runs[0].offset == 0
                && runs[0].commands == 12
                && runs[1].recording == 2
                && runs[1].offset == 4096
                && runs[1].commands == 0
    ));
    assert_eq!(record.chunk_id(), ids::COMMAND_INDEX);
    assert_eq!(record.category(), Category::Command);
}

#[test]
fn command_index_round_trip_of_empty_runs() {
    let record = Record::CommandIndex { runs: Vec::new() };
    let decoded = round_trip(&record);
    assert!(matches!(decoded, Record::CommandIndex { ref runs } if runs.is_empty()));
}

#[test]
fn content_header_round_trip_preserves_fields() {
    let record = Record::ContentHeader {
        resource: ObjectId::from_raw(23),
        stage: ContentStage::End,
        frame: 41,
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::ContentHeader { resource, stage, frame }
            if resource == ObjectId::from_raw(23) && stage == ContentStage::End && frame == 41
    ));
    assert_eq!(record.chunk_id(), ids::CONTENT_HEADER);
}

#[test]
fn content_summary_single_round_trip_preserves_fields() {
    let record = Record::ContentSummary {
        resource: ObjectId::from_raw(4),
        stage: ContentStage::Start,
        frame: 9,
        bytes: 2048,
        source_samples: 1,
        samples: ContentSamples::Single,
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::ContentSummary {
            resource,
            stage,
            frame,
            bytes,
            source_samples,
            samples
        } if resource == ObjectId::from_raw(4)
            && stage == ContentStage::Start
            && frame == 9
            && bytes == 2048
            && source_samples == 1
            && samples == ContentSamples::Single
    ));
    assert_eq!(record.chunk_id(), ids::CONTENT_SUMMARY);
}

#[test]
fn content_summary_sampled_round_trip_preserves_fields() {
    let record = Record::ContentSummary {
        resource: ObjectId::from_raw(6),
        stage: ContentStage::End,
        frame: 2,
        bytes: 8192,
        source_samples: 4,
        samples: ContentSamples::Sampled { samples: 2 },
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::ContentSummary { samples, .. }
            if samples == ContentSamples::Sampled { samples: 2 }
    ));
}

#[test]
fn shader_group_handles_round_trip_preserves_payload() {
    let record = Record::ShaderGroupHandles {
        pipeline: ObjectId::from_raw(31),
        first: 2,
        groups: 3,
        data: vec![0xDE, 0xAD, 0xBE, 0xEF],
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::ShaderGroupHandles { pipeline, first, groups, ref data }
            if pipeline == ObjectId::from_raw(31)
                && first == 2
                && groups == 3
                && data == &vec![0xDE, 0xAD, 0xBE, 0xEF]
    ));
    assert_eq!(record.chunk_id(), ids::SHADER_GROUP_HANDLES);
}

#[test]
fn query_pool_reset_round_trip_preserves_fields() {
    let record = Record::QueryPoolReset(QueryPoolReset {
        sequence: 77,
        pool: ObjectId::from_raw(12),
        frame_index: 5,
        first: 3,
        count: 8,
    });
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::QueryPoolReset(reset)
            if reset.sequence == 77
                && reset.pool == ObjectId::from_raw(12)
                && reset.frame_index == 5
                && reset.first == 3
                && reset.count == 8
    ));
    assert_eq!(record.chunk_id(), ids::QUERY_POOL_RESET);
}

#[test]
fn capture_info_round_trip_preserves_fields() {
    let record = Record::CaptureInfo(CaptureInfo {
        tool_version: "0.1.0".to_owned(),
        api_version: 0x0042_0000,
        app_name: "sample app".to_owned(),
        app_version: 7,
        engine_name: "sample engine".to_owned(),
        engine_version: 9,
        started_unix_seconds: 1_700_000_000,
        process_id: 4242,
        executable: "/bin/sample".to_owned(),
    });
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::CaptureInfo(ref info)
            if info.tool_version == "0.1.0"
                && info.api_version == 0x0042_0000
                && info.app_name == "sample app"
                && info.app_version == 7
                && info.engine_name == "sample engine"
                && info.engine_version == 9
                && info.started_unix_seconds == 1_700_000_000
                && info.process_id == 4242
                && info.executable == "/bin/sample"
    ));
    assert!(!record.encode().unwrap().is_empty());
    assert_eq!(record.chunk_id(), ids::CAPTURE_INFO);
}

#[test]
fn instance_round_trip_preserves_layers_and_extensions() {
    let record = Record::Instance(InstanceInfo {
        api_version: 0x0042_0000,
        enabled_layers: vec!["VK_LAYER_KHRONOS_validation".to_owned()],
        enabled_extensions: vec![
            "VK_KHR_swapchain".to_owned(),
            "VK_EXT_debug_utils".to_owned(),
        ],
    });
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::Instance(ref info)
            if info.api_version == 0x0042_0000
                && info.enabled_layers == vec!["VK_LAYER_KHRONOS_validation".to_owned()]
                && info.enabled_extensions.len() == 2
    ));
    assert_eq!(record.chunk_id(), ids::INSTANCE);
}

#[test]
fn queue_round_trip_preserves_fields() {
    let record = Record::Queue(QueueInfo {
        id: 3,
        device: 1,
        family: 2,
        index: 5,
    });
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::Queue(ref info)
            if info.id == 3 && info.device == 1 && info.family == 2 && info.index == 5
    ));
    assert_eq!(record.chunk_id(), ids::QUEUE);
}

#[test]
fn physical_device_round_trip_preserves_fields() {
    let record = Record::PhysicalDevice(PhysicalDeviceInfo {
        index: 0,
        name: "Test GPU".to_owned(),
        vendor_id: 0x10DE,
        device_id: 0x1234,
        driver_version: 55,
        device_type: 2,
        api_version: 0x0042_0000,
        driver_name: "test driver".to_owned(),
        driver_info: "1.0".to_owned(),
        memory_heaps: Vec::new(),
        memory_types: Vec::new(),
        queue_families: Vec::new(),
        noncoherent_atom: 256,
        timestamp_period: 1.5,
        device_uuid: [7_u8; 16],
        driver_uuid: [9_u8; 16],
    });
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::PhysicalDevice(ref info)
            if info.name == "Test GPU"
                && info.vendor_id == 0x10DE
                && info.device_uuid == [7_u8; 16]
                && info.driver_uuid == [9_u8; 16]
                && info.timestamp_period == 1.5
    ));
}

#[test]
fn command_buffer_round_trip_preserves_begin() {
    let record = Record::CommandBuffer {
        id: ObjectId::from_raw(8),
        recording: 14,
        level: 1,
        begin: RecordingBegin {
            usage: 2,
            inheritance: None,
        },
    };
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::CommandBuffer { id, recording, level, ref begin }
            if id == ObjectId::from_raw(8)
                && recording == 14
                && level == 1
                && begin.usage == 2
                && begin.inheritance.is_none()
    ));
    assert_eq!(record.chunk_id(), ids::COMMAND_BUFFER);
    assert_eq!(record.category(), Category::Command);
}

#[test]
fn capture_overhead_round_trip_preserves_fields() {
    let record = Record::CaptureOverhead(lampas_model::vulkan::CaptureOverhead {
        session_nanos: 100,
        content_nanos: 200,
        content_snapshots: 3,
        readback_bytes: 4096,
        copied_bytes: 1024,
        copy_full_bytes: 512,
        stitch_bytes: 64,
        record_nanos: 300,
        record_commands: 40,
        drain_nanos: 50,
        gate_nanos: 60,
        join_nanos: 70,
        finalize_nanos: 80,
    });
    let decoded = round_trip(&record);
    assert!(matches!(
        decoded,
        Record::CaptureOverhead(ref overhead)
            if overhead.session_nanos == 100
                && overhead.content_snapshots == 3
                && overhead.readback_bytes == 4096
                && overhead.record_commands == 40
                && overhead.finalize_nanos == 80
    ));
    assert_eq!(record.chunk_id(), ids::CAPTURE_OVERHEAD);
}

#[test]
fn decode_rejects_unknown_chunk_id() {
    let error = Record::decode(ChunkId::from_raw(0xFFFF_FFFF), &[0_u8; 4]).unwrap_err();
    assert!(matches!(error, Error::UnknownChunk(_)));
}

#[test]
fn decode_rejects_truncated_payload() {
    assert!(Record::decode(ids::FRAME_BEGIN, &[1_u8, 2]).is_err());
    assert!(Record::decode(ids::OBJECT_NAMED, &[1_u8; 4]).is_err());
}

#[test]
fn decode_rejects_trailing_bytes() {
    let mut payload = 7_u32.to_le_bytes().to_vec();
    payload.push(1);
    assert!(Record::decode(ids::FRAME_BEGIN, &payload).is_err());
}

#[test]
fn simple_records_carry_metadata_category() {
    assert_eq!(Record::FrameBegin(0).category(), Category::Metadata);
    assert_eq!(
        Record::Warning(String::new()).category(),
        Category::Metadata
    );
    assert_eq!(
        Record::ObjectDestroyed(ObjectId::NONE).category(),
        Category::Metadata
    );
}
