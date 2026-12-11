use ash::vk;
use lampas_core::ObjectId;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("loader: {0}")]
    Loader(String),
    #[error("{call}: {source}")]
    Vulkan {
        call: &'static str,
        #[source]
        source: vk::Result,
    },
    #[error("submit {sequence} q{queue}: {source}")]
    Submission {
        sequence: u64,
        queue: u32,
        source: vk::Result,
    },
    #[error("unsupported: {0}")]
    MissingExtension(&'static str),
    #[error(
        "the captured device enabled {0}, which this device does not offer, so replay would not run the same device"
    )]
    MissingDeviceExtension(String),
    #[error(
        "the captured instance enabled {0}, which this loader does not offer, so replay would not run the same instance"
    )]
    MissingInstanceExtension(String),
    #[error(
        "the capture created its device as Vulkan {captured}, but this device only supports {available}"
    )]
    CaptureApiVersion { captured: String, available: String },
    #[error("validation was requested but the loader offers no VK_LAYER_KHRONOS_validation layer")]
    MissingValidationLayer,
    #[error(
        "validation was requested but the loader offers no VK_EXT_debug_utils extension to receive its messages"
    )]
    MissingDebugUtils,
    #[error("vulkan {available} < required {required}")]
    VulkanVersion { required: String, available: String },
    #[error("{0:?} is not a valid Vulkan name because it contains a NUL byte")]
    InvalidName(String),
    #[error("this device does not support features the captured device enabled: {features}")]
    UnsupportedFeatures { features: String },
    #[error("no Vulkan device")]
    NoDevice,
    #[error(
        "the capture spans {count} logical devices, but replay supports a single device; replaying it would need a multi-device replay that this build does not implement"
    )]
    MultipleDevices { count: usize },
    #[error("no physical device matches the captured device")]
    NoPhysicalDevice,
    #[error("the captured queue family {0} is not available")]
    MissingQueueFamily(u32),
    #[error("the captured queue {0} is not available")]
    MissingQueue(u32),
    #[error(
        "capture object {0} carries no device attribution, so replay cannot place it on the device that owns it"
    )]
    UnattributedObject(ObjectId),
    #[error(
        "capture object {object} belongs to captured device {device}, but replay created only {realms} device realm(s), so no realm can own it"
    )]
    DeviceOutOfRange {
        object: ObjectId,
        device: u32,
        realms: usize,
    },
    #[error(
        "capture queue {queue} belongs to captured device {device}, but replay created only {realms} device realm(s), so no realm can own it"
    )]
    QueueDeviceOutOfRange {
        queue: u32,
        device: u32,
        realms: usize,
    },
    #[error("replay holds no device owner for capture object {0}")]
    MissingOwner(ObjectId),
    #[error("no replay queue")]
    NoQueue,
    #[error("the capture contains no descriptor set snapshot for set {0}")]
    MissingDescriptorSnapshot(ObjectId),
    #[error("capture object {0} is missing for replay")]
    MissingObject(u32),
    #[error(
        "buffer {id} holds {limit} bytes, but a captured texel descriptor reads {size} bytes from offset {offset}"
    )]
    DescriptorRange {
        id: u32,
        offset: u64,
        size: u64,
        limit: u64,
    },
    #[error("no event {0}")]
    MissingEvent(u32),
    #[error("event {event} sits at depth {expected} but the boundary claims depth {given}")]
    BoundaryDepth {
        event: u32,
        expected: u32,
        given: u32,
    },
    #[error("the capture carries no frame {frame}")]
    MissingFrame { frame: u32 },
    #[error("the capture carries no frame")]
    NoFrames,
    #[error("profiling is unavailable: {0}")]
    ProfileUnsupported(String),
    #[error("replay raised {count} Vulkan validation error(s)")]
    Validation { count: usize },
    #[error(
        "buffer {id} holds {limit} bytes, but replay was asked to read {size} bytes from offset {offset}"
    )]
    BufferRange {
        id: u32,
        offset: u64,
        size: u64,
        limit: u64,
    },
    #[error("object {id} has an unsupported kind for {operation}")]
    UnsupportedObject { id: u32, operation: &'static str },
    #[error("no presented image")]
    NoPresentedImage,
    #[error(
        "image {id} mip {mip_level} layer {array_layer} {aspect} content does not match the geometry its format defines, so the capture and replay disagree about it"
    )]
    ContentGeometry {
        id: ObjectId,
        mip_level: u32,
        array_layer: u32,
        aspect: &'static str,
    },
    #[error("image {0} has no end content")]
    MissingContent(ObjectId),
    #[error("image {0} was captured with incomplete content")]
    IncompleteContent(ObjectId),
    #[error(
        "resource {resource} carries {captured} captured bytes but replay only allocated {available}"
    )]
    OverflowingContent {
        resource: u32,
        captured: u64,
        available: u64,
    },
    #[error(
        "memory {memory} content reaches byte {end} but its allocation only holds {allocation}"
    )]
    MemoryContentOverflow {
        memory: u32,
        end: u64,
        allocation: u64,
    },
    #[error(
        "memory {memory} content at offset {offset} cannot be uploaded because no dense transfer buffer can alias that range"
    )]
    UnaliasableMemoryRange { memory: u32, offset: u64 },
    #[error("pipeline {0} has no shader stages")]
    MissingShaderStages(ObjectId),
    #[error("shader {0} has no SPIR-V code")]
    MissingShaderCode(ObjectId),
    #[error("image {id} uses format {format}, which replay cannot read")]
    UnreadableFormat { id: ObjectId, format: &'static str },
    #[error(
        "image {id} uses format {format}, whose {aspect} aspect replay cannot extract per sample"
    )]
    UnreadableSample {
        id: ObjectId,
        format: &'static str,
        aspect: &'static str,
    },
    #[error("replay cannot execute command {0}")]
    UnsupportedCommand(&'static str),
    #[error("this capture cannot be replayed: {0}")]
    UnsupportedCapture(String),
    #[error("buffer {0} has no device address because the capture did not record one")]
    MissingBufferAddress(ObjectId),
    #[error(
        "buffer {buffer} holds a device address 0x{address:x} that no captured buffer owns, so replay cannot relocate it"
    )]
    UnresolvedBufferAddress { buffer: ObjectId, address: u64 },
    #[error(
        "the shader binding table entry at buffer {buffer} offset {offset} carries no captured shader group handle, so replay cannot rewrite it"
    )]
    UnpatchedShaderGroupHandle { buffer: ObjectId, offset: u64 },
    #[error("buffer {buffer} at offset {offset} cannot hold an indirect ray tracing dispatch")]
    Indirect2Overflow { buffer: ObjectId, offset: u64 },
    #[error(
        "buffer {buffer} holds {available} bytes, but the indirect ray tracing dispatch at offset {offset} needs {needed}"
    )]
    Indirect2Short {
        buffer: ObjectId,
        offset: u64,
        needed: u64,
        available: u64,
    },
    #[error("this device cannot report buffer device addresses, which the capture needs")]
    MissingDeviceAddress,
    #[error(
        "this device exposes no timeline semaphore entry points, which replay needs to pipeline its transfers"
    )]
    MissingTimeline,
    #[error("ray tracing pipeline {0} has no captured shader group handles")]
    MissingShaderGroupHandles(ObjectId),
    #[error("acceleration structure {0} carries no size and no captured build to size it from")]
    MissingAccelerationStructureSize(ObjectId),
    #[error("replay holds no acceleration structure scratch buffer")]
    MissingScratch,
    #[error(
        "an acceleration structure build needs {needed} scratch bytes but replay reserved only {available}"
    )]
    ScratchTooSmall { needed: u64, available: u64 },
    #[error("the capture records no descriptor count for binding {0}")]
    MissingDescriptorCount(u32),
    #[error("descriptor type {0} is not supported by replay")]
    UnsupportedDescriptorType(u32),
    #[error("no compatible memory type for a replay resource")]
    MemoryType,
    #[error(
        "the captured memory type {index} of memory {memory} does not exist on this device, which has {available} types"
    )]
    MemoryTypeIndex {
        memory: u32,
        index: u32,
        available: u32,
    },
    #[error("image {0} is multisampled and replay cannot read it back")]
    MultisampledReadback(ObjectId),
    #[error("image {0} cannot be read pixel by pixel")]
    UnreadablePixel(ObjectId),
    #[error("image {id} cannot be read at this pixel: {source}")]
    PixelWindow {
        id: ObjectId,
        #[source]
        source: lampas_image::Error,
    },
    #[error("pixel history failed: {0}")]
    History(#[from] lampas_frame::history::Error),
    #[error("multisample restore: {0}")]
    MultisampleRestore(String),
    #[error(
        "image {image} is a render pass attachment and replay cannot transition it to layout {layout} while the pass records"
    )]
    AttachmentLayout { image: u32, layout: u32 },
    #[error(
        "image {image} has to reach layout {layout} inside a dynamic rendering instance, which Vulkan forbids without dynamicRenderingLocalRead; the capture and the replayed state disagree about that image"
    )]
    RenderingLayout { image: u32, layout: u32 },
    #[error("replay cannot emulate push descriptors because descriptor set {0} is missing")]
    MissingPushDescriptorSet(u32),
    #[error(
        "the capture records a command between a suspended and a resumed render pass instance, which Vulkan forbids"
    )]
    SuspendedSequence,
    #[error(
        "the capture suspends a render pass instance and does not resume it within its submission, which Vulkan forbids"
    )]
    UnresumedRendering,
    #[error("the capture resumes a render pass instance that it never suspended")]
    ResumeWithoutSuspension,
    #[error(
        "the capture resumes a render pass instance with attachments or state the suspended instance does not carry, which Vulkan forbids"
    )]
    RenderingMismatch,
    #[error(
        "the boundary lies between a suspended and a resumed render pass instance, where Vulkan forbids every command, so no readback exists there"
    )]
    SuspendedBoundary,
    #[error(
        "sparse image {image} needs {replay}, but the capture recorded {captured}; replay would bind blocks of a different geometry"
    )]
    SparseGeometry {
        image: ObjectId,
        captured: String,
        replay: String,
    },
    #[error(
        "sparse image {0} carries no captured block geometry, so no device can be proven to reproduce it"
    )]
    MissingSparseGeometry(ObjectId),
    #[error("the captured submissions wait on each other in a cycle")]
    SubmissionCycle,
    #[error("frame analysis failure: {0}")]
    Frame(#[from] lampas_frame::Error),
    #[error("capture format failure: {0}")]
    Format(#[from] lampas_format::Error),
    #[error("capture model failure: {0}")]
    Model(#[from] lampas_model::Error),
    #[error("io failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("image encoding failure: {0}")]
    Image(#[from] lampas_image::Error),
}

pub fn check<T>(call: &'static str, result: Result<T, vk::Result>) -> Result<T, Error> {
    result.map_err(|source| Error::Vulkan { call, source })
}
