use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};
use lampas_format::policy::Category;
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::{
    Completeness, Content, ContentGap, ContentLayer, ContentSamples, ContentSnapshot, ContentStage,
    ContentVerifier, MemoryContentRange,
};

#[test]
fn stage_codes_cover_every_variant() {
    for stage in [ContentStage::Start, ContentStage::End] {
        assert_eq!(ContentStage::from_code(stage.code()), Some(stage));
    }
    assert_eq!(ContentStage::Start.code(), 0);
    assert_eq!(ContentStage::End.code(), 1);
    assert_eq!(ContentStage::Start.name(), "start");
    assert_eq!(ContentStage::End.name(), "end");
    assert_eq!(ContentStage::Start.to_string(), "start");
    assert_eq!(ContentStage::End.to_string(), "end");
    assert_eq!(ContentStage::from_code(2), None);
    assert_eq!(ContentStage::from_code(u8::MAX), None);
}

#[test]
fn stage_encode_decode_round_trip() {
    for stage in [ContentStage::Start, ContentStage::End] {
        let mut writer = Writer::new();
        stage.encode(&mut writer);
        let bytes = writer.finish();
        assert_eq!(bytes, vec![stage.code()]);
        let mut reader = Reader::new(&bytes);
        assert_eq!(ContentStage::decode(&mut reader).unwrap(), stage);
        reader.finish().unwrap();
    }
}

#[test]
fn stage_decode_rejects_unknown_code() {
    let mut reader = Reader::new(&[7_u8]);
    assert!(ContentStage::decode(&mut reader).is_err());
}

#[test]
fn samples_stored_count_and_description() {
    assert_eq!(ContentSamples::Single.stored_samples(), 1);
    assert_eq!(ContentSamples::Sampled { samples: 3 }.stored_samples(), 3);
    assert_eq!(ContentSamples::Single.describe(4), "4 sample image");
    assert_eq!(
        ContentSamples::Sampled { samples: 2 }.describe(4),
        "2 of 4 samples"
    );
}

#[test]
fn samples_encode_decode_round_trip() {
    let mut writer = Writer::new();
    ContentSamples::Single.encode(&mut writer);
    ContentSamples::Sampled { samples: 2 }.encode(&mut writer);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(
        ContentSamples::decode(&mut reader, 4).unwrap(),
        ContentSamples::Single
    );
    assert_eq!(
        ContentSamples::decode(&mut reader, 4).unwrap(),
        ContentSamples::Sampled { samples: 2 }
    );
    reader.finish().unwrap();
}

#[test]
fn samples_decode_rejects_zero_and_excess_counts() {
    let mut writer = Writer::new();
    writer.u8(1);
    writer.u32(0);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert!(ContentSamples::decode(&mut reader, 4).is_err());

    let mut writer = Writer::new();
    writer.u8(1);
    writer.u32(5);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert!(ContentSamples::decode(&mut reader, 4).is_err());
}

#[test]
fn samples_decode_rejects_unknown_tag() {
    let mut reader = Reader::new(&[9_u8]);
    assert!(ContentSamples::decode(&mut reader, 4).is_err());
}

#[test]
fn gap_codes_cover_every_variant() {
    assert_eq!(ContentGap::ALL.len(), 10);
    for (index, gap) in ContentGap::ALL.iter().enumerate() {
        assert_eq!(gap.code(), index as u8);
        assert_eq!(ContentGap::from_code(gap.code()), Some(*gap));
        assert!(!gap.describe().is_empty());
    }
    assert_eq!(ContentGap::from_code(10), None);
    assert_eq!(ContentGap::from_code(u8::MAX), None);
    assert_eq!(
        ContentGap::Unexplained.describe(),
        "its content misses bytes the capture cannot attribute to a known cause"
    );
}

#[test]
fn completeness_round_trip_preserves_gaps() {
    let completeness = Completeness {
        gaps: vec![ContentGap::UnsampledMsaa, ContentGap::Unexplained],
    };
    assert!(!completeness.is_complete());
    let mut writer = Writer::new();
    completeness.encode(&mut writer).unwrap();
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(
        Completeness::decode(&mut reader).unwrap().gaps,
        completeness.gaps
    );
    reader.finish().unwrap();
}

#[test]
fn completeness_of_empty_gap_list_is_complete() {
    let completeness = Completeness::complete();
    assert!(completeness.is_complete());
    let mut writer = Writer::new();
    completeness.encode(&mut writer).unwrap();
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert!(Completeness::decode(&mut reader).unwrap().is_complete());
}

#[test]
fn completeness_decode_rejects_unknown_gap() {
    let mut writer = Writer::new();
    writer.u32(1);
    writer.u8(99);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert!(Completeness::decode(&mut reader).is_err());
}

fn buffer_snapshot() -> ContentSnapshot {
    ContentSnapshot {
        stage: ContentStage::Start,
        layouts: Vec::new(),
        content: Content::Buffer {
            buffer: ObjectId::from_raw(15),
            data: vec![1, 2, 3, 4, 5],
        },
        completeness: Completeness::complete(),
    }
}

#[test]
fn buffer_snapshot_round_trip_preserves_payload() {
    let snapshot = buffer_snapshot();
    let bytes = snapshot.encode().unwrap();
    let mut reader = Reader::new(&bytes);
    let decoded = ContentSnapshot::decode(&mut reader).unwrap();
    reader.finish().unwrap();
    assert_eq!(decoded.stage, ContentStage::Start);
    assert_eq!(decoded.resource(), ObjectId::from_raw(15));
    assert_eq!(decoded.byte_len(), 5);
    assert!(decoded.is_complete());
    assert!(matches!(
        decoded.content,
        Content::Buffer { buffer, ref data }
            if buffer == ObjectId::from_raw(15) && data == &vec![1, 2, 3, 4, 5]
    ));
}

#[test]
fn image_snapshot_round_trip_preserves_layers() {
    let snapshot = ContentSnapshot {
        stage: ContentStage::End,
        layouts: Vec::new(),
        content: Content::Image {
            image: ObjectId::from_raw(21),
            format: PixelFormat::R8G8B8A8Unorm,
            extent: [4, 2, 1],
            source_samples: 1,
            samples: ContentSamples::Single,
            layers: vec![ContentLayer {
                mip_level: 0,
                array_layer: 0,
                sample: 0,
                aspect: ImageAspect::Color,
                row_pitch: 16,
                data: vec![9_u8; 32],
            }],
        },
        completeness: Completeness {
            gaps: vec![ContentGap::ExtractorUnavailable],
        },
    };
    let bytes = snapshot.encode().unwrap();
    let mut reader = Reader::new(&bytes);
    let decoded = ContentSnapshot::decode(&mut reader).unwrap();
    reader.finish().unwrap();
    assert_eq!(decoded.stage, ContentStage::End);
    assert!(!decoded.is_complete());
    assert_eq!(decoded.byte_len(), 32);
    let layer = decoded.content.layer(0, 0).expect("layer zero exists");
    assert_eq!(layer.aspect, ImageAspect::Color);
    assert_eq!(layer.row_pitch, 16);
    assert_eq!(layer.data.len(), 32);
    assert!(matches!(
        decoded.content,
        Content::Image { format, extent, .. }
            if format == PixelFormat::R8G8B8A8Unorm && extent == [4, 2, 1]
    ));
}

#[test]
fn memory_snapshot_round_trip_preserves_ranges() {
    let snapshot = ContentSnapshot {
        stage: ContentStage::Start,
        layouts: Vec::new(),
        content: Content::Memory {
            memory: ObjectId::from_raw(30),
            ranges: vec![
                MemoryContentRange {
                    offset: 128,
                    data: vec![1, 2],
                },
                MemoryContentRange {
                    offset: 1024,
                    data: vec![3],
                },
            ],
        },
        completeness: Completeness::complete(),
    };
    let bytes = snapshot.encode().unwrap();
    let mut reader = Reader::new(&bytes);
    let decoded = ContentSnapshot::decode(&mut reader).unwrap();
    reader.finish().unwrap();
    assert_eq!(decoded.byte_len(), 3);
    assert_eq!(decoded.resource(), ObjectId::from_raw(30));
    assert!(matches!(
        decoded.content,
        Content::Memory { ref ranges, .. }
            if ranges.len() == 2 && ranges[0].offset == 128 && ranges[1].offset == 1024
    ));
}

#[test]
fn content_accessors_report_samples_and_loss() {
    let single = Content::Buffer {
        buffer: ObjectId::NONE,
        data: Vec::new(),
    };
    assert_eq!(single.source_samples(), 1);
    assert_eq!(single.samples(), ContentSamples::Single);
    assert!(!single.lossy());
    assert_eq!(single.multi(), None);
    assert_eq!(single.category(), Category::Geometry);

    let multisampled = Content::Image {
        image: ObjectId::NONE,
        format: PixelFormat::R8G8B8A8Unorm,
        extent: [1, 1, 1],
        source_samples: 4,
        samples: ContentSamples::Sampled { samples: 2 },
        layers: Vec::new(),
    };
    assert!(multisampled.lossy());
    assert_eq!(
        multisampled.multi(),
        Some((4, ContentSamples::Sampled { samples: 2 }))
    );
    assert_eq!(multisampled.category(), Category::Texture);

    let full = Content::Image {
        image: ObjectId::NONE,
        format: PixelFormat::R8G8B8A8Unorm,
        extent: [1, 1, 1],
        source_samples: 4,
        samples: ContentSamples::Sampled { samples: 4 },
        layers: Vec::new(),
    };
    assert!(!full.lossy());
}

#[test]
fn content_layer_lookup_matches_sample_and_aspect() {
    let content = Content::Image {
        image: ObjectId::from_raw(2),
        format: PixelFormat::D24UnormS8Uint,
        extent: [2, 2, 1],
        source_samples: 1,
        samples: ContentSamples::Single,
        layers: vec![
            ContentLayer {
                mip_level: 1,
                array_layer: 0,
                sample: 0,
                aspect: ImageAspect::Depth,
                row_pitch: 8,
                data: vec![1],
            },
            ContentLayer {
                mip_level: 1,
                array_layer: 0,
                sample: 0,
                aspect: ImageAspect::Stencil,
                row_pitch: 2,
                data: vec![2],
            },
        ],
    };
    assert_eq!(
        content
            .layer_with_aspect(1, 0, 0, ImageAspect::Stencil)
            .unwrap()
            .row_pitch,
        2
    );
    assert_eq!(content.aspects(1, 0).len(), 2);
    assert!(content.layer(0, 0).is_none());
    assert!(
        content
            .layer_with_aspect(1, 0, 1, ImageAspect::Depth)
            .is_none()
    );
}

#[test]
fn verifier_accepts_encoded_buffer_snapshot() {
    let bytes = buffer_snapshot().encode().unwrap();
    let mut verifier = ContentVerifier::new();
    verifier.feed(&bytes);
    let (stage, resource) = verifier.finish().unwrap();
    assert_eq!(stage, ContentStage::Start);
    assert_eq!(resource, ObjectId::from_raw(15));
}

#[test]
fn verifier_accepts_byte_at_a_time_feed() {
    let bytes = buffer_snapshot().encode().unwrap();
    let mut verifier = ContentVerifier::new();
    for byte in &bytes {
        verifier.feed(&[*byte]);
    }
    assert_eq!(verifier.finish().unwrap().1, ObjectId::from_raw(15));
}

#[test]
fn verifier_rejects_truncated_snapshot() {
    let bytes = buffer_snapshot().encode().unwrap();
    let mut verifier = ContentVerifier::new();
    verifier.feed(&bytes[..bytes.len() - 2]);
    assert!(verifier.finish().is_err());
}

#[test]
fn verifier_rejects_unknown_pixel_format() {
    let snapshot = ContentSnapshot {
        stage: ContentStage::Start,
        layouts: Vec::new(),
        content: Content::Image {
            image: ObjectId::from_raw(3),
            format: PixelFormat::R8G8B8A8Unorm,
            extent: [1, 1, 1],
            source_samples: 1,
            samples: ContentSamples::Single,
            layers: Vec::new(),
        },
        completeness: Completeness::complete(),
    };
    let mut bytes = snapshot.encode().unwrap();
    bytes[14] = 0xFF;
    bytes[15] = 0xFF;
    bytes[16] = 0xFF;
    bytes[17] = 0xFF;
    let mut verifier = ContentVerifier::new();
    verifier.feed(&bytes);
    assert!(verifier.finish().is_err());
}

#[test]
fn verifier_rejects_trailing_bytes() {
    let mut bytes = buffer_snapshot().encode().unwrap();
    bytes.push(1);
    let mut verifier = ContentVerifier::new();
    verifier.feed(&bytes);
    assert!(verifier.finish().is_err());
}

#[test]
fn image_content_decode_rejects_unknown_format_code() {
    let mut writer = Writer::new();
    writer.u8(1);
    writer.u32(5);
    writer.u32(0);
    put_extent(&mut writer);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert!(Content::decode(&mut reader).is_err());
}

fn put_extent(writer: &mut Writer) {
    writer.u32(1);
    writer.u32(1);
    writer.u32(1);
}
