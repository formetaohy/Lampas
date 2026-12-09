use lampas_model::vulkan::command::tag;

use crate::emit::emit_command;
use crate::state::tables;

pub fn marker_begin(entry: &crate::state::RecordingEntry, name: String, color: [f32; 4]) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |_state, writer| {
        writer.u8(tag::MARKER_BEGIN);
        writer
            .string(&name)
            .expect("lampas marker name fits the capture format");
        for value in color {
            writer.f32(value);
        }
    });
}

pub fn marker_end(entry: &crate::state::RecordingEntry) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |_state, writer| {
        writer.u8(tag::MARKER_END);
    });
}

pub fn insert_label(entry: &crate::state::RecordingEntry, name: String) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |_state, writer| {
        writer.u8(tag::INSERT_LABEL);
        writer
            .string(&name)
            .expect("lampas marker name fits the capture format");
    });
}
