pub mod capture;
pub mod frame;

pub use capture::{Capture, Error, FrameOp, ObjectEntry, ObjectTable};
pub use frame::{
    DescriptorSlotState, DrawState, Event, EventKind, Frame, FrameStats, IndexBindingState,
    ResolvedBinding, VertexBindingState,
};
