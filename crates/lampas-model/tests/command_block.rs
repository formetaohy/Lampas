use lampas_core::binary::{Reader, Writer};
use lampas_model::record::CommandRun;
use lampas_model::vulkan::Command;
use lampas_model::vulkan::command::tag;
use lampas_model::{CommandBlockDecoder, CommandBlockEncoder, CommandBlockScanner, Error};

fn encoded_block() -> Vec<u8> {
    let mut encoder = CommandBlockEncoder::new(7);
    encoder.emit(|writer| {
        writer.u8(tag::DRAW);
        writer.u32(3);
        writer.u32(1);
        writer.u32(0);
        writer.u32(2);
    });
    encoder.emit(|writer| {
        writer.u8(tag::DISPATCH);
        writer.u32(8);
        writer.u32(4);
        writer.u32(2);
    });
    encoder.emit(|writer| {
        writer.u8(tag::END_RENDER_PASS);
    });
    encoder.finish()
}

#[test]
fn encoder_writes_recording_header_and_count() {
    let bytes = encoded_block();
    assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 7);
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
    assert_eq!(CommandBlockEncoder::HEADER_BYTES, 8);
}

#[test]
fn encoder_tracks_commands_and_payload_bytes() {
    let mut encoder = CommandBlockEncoder::new(1);
    assert_eq!(encoder.commands(), 0);
    assert_eq!(encoder.bytes(), 0);
    let returned = encoder.emit(|writer| {
        writer.u8(tag::MARKER_END);
        41_u32
    });
    assert_eq!(returned, 41);
    assert_eq!(encoder.commands(), 1);
    assert_eq!(encoder.bytes(), 1);
    let bytes = encoder.finish();
    assert_eq!(bytes.len(), 8 + 4 + 1);
    assert_eq!(u32::from_le_bytes(bytes[8..12].try_into().unwrap()), 1);
}

#[test]
fn encoder_with_capacity_keeps_recording() {
    let encoder = CommandBlockEncoder::with_capacity(99, 4096);
    let bytes = encoder.finish();
    assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), 99);
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 0);
}

#[test]
fn decoder_yields_commands_in_emission_order() {
    let decoder = CommandBlockDecoder::new(encoded_block()).unwrap();
    assert_eq!(decoder.recording(), 7);
    assert_eq!(decoder.remaining(), 3);
    assert_eq!(decoder.len(), 3);
    let commands: Vec<Command> = decoder.map(|item| item.unwrap()).collect();
    assert!(matches!(
        commands[0],
        Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 2
        }
    ));
    assert!(matches!(
        commands[1],
        Command::Dispatch { x: 8, y: 4, z: 2 }
    ));
    assert!(matches!(commands[2], Command::EndRenderPass));
}

#[test]
fn decoder_reports_remaining_after_each_step() {
    let mut decoder = CommandBlockDecoder::new(encoded_block()).unwrap();
    assert!(decoder.next().is_some());
    assert_eq!(decoder.remaining(), 2);
    assert_eq!(decoder.size_hint(), (2, Some(2)));
    assert!(decoder.next().is_some());
    assert_eq!(decoder.remaining(), 1);
    assert!(decoder.next().is_some());
    assert_eq!(decoder.remaining(), 0);
    assert!(decoder.next().is_none());
}

#[test]
fn decoder_of_empty_block_yields_nothing() {
    let bytes = CommandBlockEncoder::new(3).finish();
    let decoder = CommandBlockDecoder::new(bytes).unwrap();
    assert_eq!(decoder.recording(), 3);
    assert_eq!(decoder.remaining(), 0);
    assert_eq!(decoder.count(), 0);
}

#[test]
fn decoder_rejects_truncated_header() {
    assert!(CommandBlockDecoder::new(Vec::new()).is_err());
    assert!(CommandBlockDecoder::new(vec![1_u8, 2, 3]).is_err());
    assert!(CommandBlockDecoder::new(vec![1_u8; 7]).is_err());
}

#[test]
fn decoder_rejects_unknown_command_tag() {
    let mut encoder = CommandBlockEncoder::new(1);
    encoder.emit(|writer| {
        writer.u8(250);
    });
    let bytes = encoder.finish();
    let mut decoder = CommandBlockDecoder::new(bytes).unwrap();
    let error = decoder.next().unwrap().unwrap_err();
    assert!(matches!(
        error,
        Error::UnknownTag {
            kind: "command",
            value: 250
        }
    ));
}

#[test]
fn decoder_rejects_truncated_command_body() {
    let mut encoder = CommandBlockEncoder::new(1);
    encoder.emit(|writer| {
        writer.u8(tag::DRAW);
        writer.u32(3);
    });
    let bytes = encoder.finish();
    let mut decoder = CommandBlockDecoder::new(bytes).unwrap();
    assert!(decoder.next().unwrap().is_err());
}

#[test]
fn decoder_decodes_marker_and_label_commands() {
    let mut encoder = CommandBlockEncoder::new(2);
    encoder.emit(|writer| {
        writer.u8(tag::MARKER_BEGIN);
        writer.string("pass one").unwrap();
        writer.f32(1.0);
        writer.f32(0.5);
        writer.f32(0.25);
        writer.f32(0.0);
    });
    encoder.emit(|writer| {
        writer.u8(tag::INSERT_LABEL);
        writer.string("checkpoint").unwrap();
    });
    encoder.emit(|writer| {
        writer.u8(tag::MARKER_END);
    });
    let bytes = encoder.finish();
    let commands: Vec<Command> = CommandBlockDecoder::new(bytes)
        .unwrap()
        .map(|item| item.unwrap())
        .collect();
    assert!(matches!(
        commands[0],
        Command::MarkerBegin { ref name, color } if name == "pass one" && color == [1.0, 0.5, 0.25, 0.0]
    ));
    assert!(matches!(
        commands[1],
        Command::InsertLabel { ref name } if name == "checkpoint"
    ));
    assert!(matches!(commands[2], Command::MarkerEnd));
}

#[test]
fn scanner_reports_recording_and_entry_count() {
    let bytes = encoded_block();
    let (scanner, recording) = CommandBlockScanner::new(&bytes).unwrap();
    assert_eq!(recording, 7);
    assert_eq!(scanner.entries(), 3);
    assert_eq!(scanner.len(), 3);
}

#[test]
fn scanner_entries_concatenate_to_payload_after_header() {
    let bytes = encoded_block();
    let (mut scanner, _recording) = CommandBlockScanner::new(&bytes).unwrap();
    let mut joined = Vec::new();
    for entry in scanner.by_ref() {
        joined.extend_from_slice(entry.unwrap());
    }
    assert_eq!(joined.as_slice(), &bytes[8..]);
    assert_eq!(scanner.entries(), 0);
}

#[test]
fn scanner_rejects_truncated_header() {
    assert!(CommandBlockScanner::new(&[]).is_err());
    assert!(CommandBlockScanner::new(&[1_u8, 2, 3]).is_err());
}

#[test]
fn scanner_yields_error_for_truncated_entry() {
    let mut bytes = encoded_block();
    bytes.truncate(bytes.len() - 3);
    let (mut scanner, _recording) = CommandBlockScanner::new(&bytes).unwrap();
    let results: Vec<_> = scanner.by_ref().collect();
    assert!(results.iter().any(|item| item.is_err()));
    assert_eq!(scanner.entries(), 0);
}

#[test]
fn scanner_of_empty_block_yields_nothing() {
    let bytes = CommandBlockEncoder::new(5).finish();
    let (scanner, recording) = CommandBlockScanner::new(&bytes).unwrap();
    assert_eq!(recording, 5);
    assert_eq!(scanner.entries(), 0);
    assert_eq!(scanner.count(), 0);
}

#[test]
fn command_run_round_trip_preserves_fields() {
    let run = CommandRun {
        recording: 12,
        offset: 65_536,
        commands: 900,
    };
    let mut writer = Writer::new();
    run.encode(&mut writer);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    let decoded = CommandRun::decode(&mut reader).unwrap();
    assert_eq!(decoded.recording, 12);
    assert_eq!(decoded.offset, 65_536);
    assert_eq!(decoded.commands, 900);
    reader.finish().unwrap();
}

#[test]
fn command_run_decode_rejects_truncated_payload() {
    let mut reader = Reader::new(&[1_u8, 0, 0]);
    assert!(CommandRun::decode(&mut reader).is_err());
}

#[test]
fn target_block_size_matches_quarter_mebibyte() {
    assert_eq!(lampas_model::COMMAND_BLOCK_TARGET_BYTES, 256 << 10);
}
