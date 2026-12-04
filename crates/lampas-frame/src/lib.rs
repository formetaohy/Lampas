pub mod capture;
pub mod frame;

pub use capture::{Capture, Error, FrameOp, ObjectEntry, ObjectTable, RecordingInfo};
pub use frame::{
    DescriptorSlotState, DrawState, Event, EventAttachment, EventKind, Frame, FrameStats,
    IndexBindingState, ResolvedBinding, VertexBindingState,
};
