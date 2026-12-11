use lampas_core::{GraphicsApi, ObjectId, ObjectKind};
use lampas_frame::Capture;
use lampas_frame::capture::{ContentSummary, ObjectTable, ResourceContent};
use lampas_model::vulkan::{
    AccelerationStructure, Buffer, Completeness, Content, ContentSamples, ContentSnapshot,
    ContentStage, MemoryBinding, Object,
};

fn id(raw: u32) -> ObjectId {
    ObjectId::from_raw(raw)
}

fn buffer_snapshot(stage: ContentStage, buffer: ObjectId, data: &[u8]) -> ContentSnapshot {
    ContentSnapshot {
        stage,
        layouts: Vec::new(),
        content: Content::Buffer {
            buffer,
            data: data.to_vec(),
        },
        completeness: Completeness::complete(),
    }
}

#[test]
fn blank_capture_has_no_frames_objects_or_content() {
    let capture = Capture::blank(GraphicsApi::Vulkan);
    assert_eq!(capture.api, GraphicsApi::Vulkan);
    assert!(capture.frames.is_empty());
    assert_eq!(capture.selected_frame(None), None);
    assert_eq!(capture.selected_frame(Some(0)), None);
    assert!(capture.objects.is_empty());
    assert_eq!(capture.objects.len(), 0);
    assert!(capture.content_at(0, id(1), ContentStage::Start).is_none());
    assert!(capture.resource_content(0, id(1)).is_none());
    assert!(capture.content(0, id(1)).is_none());
    assert_eq!(capture.presented_image(0), None);
}

#[test]
fn blank_capture_reads_inserted_content_at_its_stage() {
    let mut capture = Capture::blank(GraphicsApi::Vulkan);
    let mut content = ResourceContent::default();
    content.insert(buffer_snapshot(ContentStage::Start, id(7), b"start-bytes"));
    capture.contents.insert((3, id(7)), content);

    let snapshot = capture.content_at(3, id(7), ContentStage::Start).unwrap();
    let Content::Buffer { buffer, data } = &snapshot.content else {
        panic!("expected buffer content");
    };
    assert_eq!(*buffer, id(7));
    assert_eq!(data, b"start-bytes");
    assert!(capture.content_at(3, id(7), ContentStage::End).is_none());
    assert!(capture.content_at(4, id(7), ContentStage::Start).is_none());
    let preferred = capture.content(3, id(7)).unwrap();
    let Content::Buffer { data, .. } = preferred else {
        panic!("expected buffer content");
    };
    assert_eq!(data, b"start-bytes");
}

#[test]
fn resource_content_insert_replaces_stage_and_preferred_prefers_end() {
    let mut content = ResourceContent::default();
    assert!(content.preferred().is_none());
    content.insert(buffer_snapshot(ContentStage::Start, id(7), b"first"));
    content.insert(buffer_snapshot(ContentStage::Start, id(7), b"second"));
    let Content::Buffer { data, .. } = &content.at(ContentStage::Start).unwrap().content else {
        panic!("expected buffer content");
    };
    assert_eq!(data, b"second");

    content.insert(buffer_snapshot(ContentStage::End, id(7), b"final"));
    let preferred = content.preferred().unwrap();
    let Content::Buffer { data, .. } = &preferred.content else {
        panic!("expected buffer content");
    };
    assert_eq!(data, b"final");
    assert_eq!(preferred.stage, ContentStage::End);
}

#[test]
fn object_table_insert_rename_destroy_and_count() {
    let mut table = ObjectTable::default();
    table.insert(
        id(11),
        None,
        "mesh".to_owned(),
        Object::AccelerationStructure(AccelerationStructure {
            device_address: 0x1000,
            ..Default::default()
        }),
    );
    table.insert(
        id(12),
        Some(2),
        String::new(),
        Object::Buffer(Buffer {
            size: 64,
            usage: 0,
            flags: 0,
            sharing_mode: 0,
            queue_families: Vec::new(),
            memory: MemoryBinding::default(),
        }),
    );
    assert_eq!(table.len(), 2);
    assert_eq!(table.name_of(id(11)), Some("mesh"));
    assert_eq!(table.name_of(id(99)), None);
    assert_eq!(table.count_of(ObjectKind::AccelerationStructure), 1);
    assert_eq!(table.count_of(ObjectKind::Buffer), 1);
    assert_eq!(table.count_of(ObjectKind::Image), 0);
    assert!(!table.get(id(11)).unwrap().destroyed);

    table.rename(id(11), "renamed".to_owned());
    assert_eq!(table.name_of(id(11)), Some("renamed"));
    table.rename(id(99), "ghost".to_owned());
    assert_eq!(table.name_of(id(99)), None);

    table.mark_destroyed(id(12));
    assert!(table.get(id(12)).unwrap().destroyed);
    assert_eq!(table.get(id(12)).unwrap().device, Some(2));
    table.mark_destroyed(id(99));
}

#[test]
fn object_table_set_memory_reaches_buffer_objects_only() {
    let mut table = ObjectTable::default();
    table.insert(
        id(12),
        None,
        String::new(),
        Object::Buffer(Buffer {
            size: 64,
            usage: 0,
            flags: 0,
            sharing_mode: 0,
            queue_families: Vec::new(),
            memory: MemoryBinding::default(),
        }),
    );
    table.insert(
        id(11),
        None,
        String::new(),
        Object::AccelerationStructure(AccelerationStructure::default()),
    );
    let binding = MemoryBinding {
        memory: Some(id(5)),
        offset: 128,
        size: 64,
    };
    table.set_memory(id(12), binding);
    let stored = table.get(id(12)).unwrap().object.memory().unwrap();
    assert_eq!(stored.memory, Some(id(5)));
    assert_eq!(stored.offset, 128);
    assert_eq!(stored.size, 64);
    table.set_memory(id(11), binding);
    assert!(table.get(id(11)).unwrap().object.memory().is_none());
}

#[test]
fn content_summary_lossy_compares_stored_against_source_samples() {
    let single = ContentSummary {
        bytes: 16,
        source_samples: 1,
        samples: ContentSamples::Single,
    };
    assert!(!single.lossy());
    let reduced = ContentSummary {
        bytes: 16,
        source_samples: 4,
        samples: ContentSamples::Sampled { samples: 2 },
    };
    assert!(reduced.lossy());
    let kept = ContentSummary {
        bytes: 16,
        source_samples: 4,
        samples: ContentSamples::Sampled { samples: 4 },
    };
    assert!(!kept.lossy());
}
