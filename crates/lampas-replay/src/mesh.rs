use std::collections::BTreeMap;

use ash::vk;
use lampas_core::ObjectId;
use lampas_model::vulkan::{GraphicsPipeline, Object, PipelineStage, SpecializationConstant};

use crate::error::{Error, check};
use crate::replay::{Boundary, Options};

const STAGE_MESH_EXT: u32 = 0x40;
const STAGE_TASK_EXT: u32 = 0x80;

#[derive(Clone, Debug)]
pub struct MeshDraw {
    pub groups: [u32; 3],
}

impl MeshDraw {
    pub fn meshlets(&self) -> u64 {
        u64::from(self.groups[0])
            .saturating_mul(u64::from(self.groups[1]))
            .saturating_mul(u64::from(self.groups[2]))
    }
}

#[derive(Clone, Debug)]
pub struct MeshExtraction {
    pub mesh_output: Option<lampas_shader::meshout::MeshOutput>,
    pub task_output: Option<lampas_shader::meshout::TaskOutput>,
    pub bytes: Vec<u8>,
    pub meshlets: u64,
}

pub struct InstrumentedModule {
    pub pipeline: ObjectId,
    pub stage: u32,
    pub module: ObjectId,
    pub original: ObjectId,
    pub spirv: Vec<u32>,
    pub spec_id: u32,
}

pub struct MeshInstrumentation {
    pub modules: Vec<InstrumentedModule>,
    pub size: u64,
    pub mesh_output: Option<lampas_shader::meshout::MeshOutput>,
    pub task_output: Option<lampas_shader::meshout::TaskOutput>,
    pub slots: u64,
}

pub(crate) struct ExtractionState {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub bytes: u64,
}

pub(crate) fn instrument_pipeline(
    capture: &lampas_frame::Capture,
    pipeline_id: ObjectId,
    slots: u64,
    task_only: bool,
) -> Result<Option<MeshInstrumentation>, Error> {
    let Some(entry) = capture.objects.get(pipeline_id) else {
        return Err(Error::MissingObject(pipeline_id.raw()));
    };
    let Object::GraphicsPipeline(pipeline) = &entry.object else {
        return Err(Error::MissingObject(pipeline_id.raw()));
    };
    let task = pipeline
        .stages
        .iter()
        .find(|stage| stage.stage == STAGE_TASK_EXT);
    let mesh = pipeline
        .stages
        .iter()
        .find(|stage| stage.stage == STAGE_MESH_EXT);
    let target = match task_only {
        true => task,
        false => mesh.or(task),
    };
    let Some(stage) = target else {
        return Ok(None);
    };
    let Some(shader_entry) = capture.objects.get(stage.module) else {
        return Err(Error::MissingObject(stage.module.raw()));
    };
    let Object::Shader(shader) = &shader_entry.object else {
        return Err(Error::MissingObject(stage.module.raw()));
    };
    let mut spec_value = Vec::new();
    for constant in &stage.specialization.constants {
        if constant.size == 4
            && let Some(bytes) = stage
                .specialization
                .data
                .get(constant.offset as usize..constant.offset as usize + 4)
        {
            spec_value.push((
                constant.id,
                u32::from_le_bytes(bytes.try_into().expect("four bytes")),
            ));
        }
    }
    let instrumented = lampas_shader::meshout::instrument(
        &shader.code,
        &lampas_shader::meshout::InstrumentConfig {
            spec_id: None,
            spec_value,
        },
    )
    .map_err(|error| Error::UnsupportedCapture(format!("mesh instrumentation: {error}")))?;
    let module = ObjectId::from_raw(0x7fff_0000 + pipeline_id.raw());
    let (mesh_output, task_output) = (
        instrumented.mesh_output.clone(),
        instrumented.task_output.clone(),
    );
    let size = mesh_output
        .as_ref()
        .map(|output| slots.saturating_mul(u64::from(output.meshlet_stride)))
        .unwrap_or(0)
        .max(
            task_output
                .as_ref()
                .map(|output| slots.saturating_mul(u64::from(output.slot_stride)))
                .unwrap_or(0),
        );
    Ok(Some(MeshInstrumentation {
        modules: vec![InstrumentedModule {
            pipeline: pipeline_id,
            stage: stage.stage,
            module,
            original: stage.module,
            spirv: instrumented.spirv,
            spec_id: mesh_output
                .as_ref()
                .map(|output| output.spec_id)
                .or_else(|| task_output.as_ref().map(|output| output.spec_id))
                .unwrap_or(lampas_shader::meshout::DEFAULT_SPEC_ID),
        }],
        size: size.max(1),
        mesh_output,
        task_output,
        slots,
    }))
}

pub(crate) fn apply_instrumentation(
    scene: &mut crate::object::Scene,
    context: &crate::context::Context,
    capture: &lampas_frame::Capture,
    instrumentation: &MeshInstrumentation,
) -> Result<ExtractionState, Error> {
    let state = allocate_output(context, instrumentation.size)?;
    let info = vk::BufferDeviceAddressInfo::default().buffer(state.buffer);
    let address = context.buffer_address(&info)?;
    for module in &instrumentation.modules {
        let create = vk::ShaderModuleCreateInfo::default().code(&module.spirv);
        let handle = check("vkCreateShaderModule", unsafe {
            context.device.create_shader_module(&create, None)
        })?;
        scene.shaders.insert(module.module, handle);
        let Some(entry) = capture.objects.get(module.pipeline) else {
            return Err(Error::MissingObject(module.pipeline.raw()));
        };
        let Object::GraphicsPipeline(pipeline) = &entry.object else {
            return Err(Error::MissingObject(module.pipeline.raw()));
        };
        let mut patched: GraphicsPipeline = pipeline.as_ref().clone();
        for stage in patched.stages.iter_mut() {
            if stage.stage != module.stage || stage.module != module.original {
                continue;
            }
            stage.module = module.module;
            merge_spec_constant(stage, module.spec_id, address);
        }
        let previous = scene.graphics_pipelines.get(&module.pipeline).copied();
        scene.create_graphics_pipeline(context, module.pipeline, &patched)?;
        if let Some(previous) = previous
            && Some(previous) != scene.graphics_pipelines.get(&module.pipeline).copied()
        {
            unsafe { context.device.destroy_pipeline(previous, None) };
        }
    }
    Ok(state)
}

fn merge_spec_constant(stage: &mut PipelineStage, spec_id: u32, address: u64) {
    let offset = stage.specialization.data.len() as u32;
    stage
        .specialization
        .data
        .extend_from_slice(&address.to_le_bytes());
    stage
        .specialization
        .constants
        .retain(|constant| constant.id != spec_id);
    stage.specialization.constants.push(SpecializationConstant {
        id: spec_id,
        offset,
        size: 8,
    });
}

fn allocate_output(context: &crate::context::Context, size: u64) -> Result<ExtractionState, Error> {
    let info = vk::BufferCreateInfo::default()
        .size(size.max(1))
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = check("vkCreateBuffer", unsafe {
        context.device.create_buffer(&info, None)
    })?;
    let requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let memory_type = context
        .find_memory_type(
            requirements.memory_type_bits,
            visible,
            vk::MemoryPropertyFlags::empty(),
        )
        .ok_or(Error::UnsupportedCapture(
            "mesh extraction found no host visible memory for its output buffer".to_owned(),
        ))?;
    let mut address_info =
        vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(1))
        .memory_type_index(memory_type)
        .push_next(&mut address_info);
    let memory = check("vkAllocateMemory", unsafe {
        context.device.allocate_memory(&allocate, None)
    })?;
    check("vkBindBufferMemory", unsafe {
        context.device.bind_buffer_memory(buffer, memory, 0)
    })?;
    Ok(ExtractionState {
        buffer,
        memory,
        bytes: requirements.size.max(1),
    })
}

pub(crate) fn read_output(
    context: &crate::context::Context,
    state: &ExtractionState,
    size: u64,
) -> Result<Vec<u8>, Error> {
    let size = size.min(state.bytes).max(1);
    let pointer = check("vkMapMemory", unsafe {
        context
            .device
            .map_memory(state.memory, 0, size, vk::MemoryMapFlags::empty())
    })?;
    let bytes = unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), size as usize) }.to_vec();
    unsafe {
        context.device.unmap_memory(state.memory);
    }
    Ok(bytes)
}

pub(crate) fn destroy_output(context: &crate::context::Context, state: ExtractionState) {
    unsafe {
        context.device.destroy_buffer(state.buffer, None);
        context.device.free_memory(state.memory, None);
    }
}

pub struct MeshPatch {
    pub writes: Vec<MeshPatchWrite>,
}

pub struct MeshPatchWrite {
    pub buffer: ObjectId,
    pub offset: u64,
    pub bytes: Vec<u8>,
}

pub fn extract(
    capture: &lampas_frame::Capture,
    event: u32,
    depth: u32,
    frame: u32,
    validate: bool,
    slots: u64,
    patch: Option<&MeshPatch>,
) -> Result<MeshExtraction, Error> {
    let (pipeline, has_task) = mesh_pipeline(capture, frame, event)?;
    if !has_task {
        let mut instrumentation = match instrument_pipeline(capture, pipeline, slots, false)? {
            Some(instrumentation) => instrumentation,
            None => {
                return Err(Error::UnsupportedCapture(
                    "mesh extraction found no mesh shader stage to instrument".to_owned(),
                ));
            }
        };
        let bytes = run_pass(
            capture,
            event,
            depth,
            frame,
            validate,
            &instrumentation,
            patch,
        )?;
        return Ok(MeshExtraction {
            mesh_output: instrumentation.mesh_output.take(),
            task_output: None,
            bytes,
            meshlets: slots,
        });
    }
    let task_instrumentation = instrument_pipeline(capture, pipeline, slots, true)?
        .expect("a task mesh pipeline carries a task stage");
    let task_bytes = run_pass(
        capture,
        event,
        depth,
        frame,
        validate,
        &task_instrumentation,
        patch,
    )?;
    let emitted = meshlets_of(&task_instrumentation, &task_bytes).unwrap_or(slots);
    let mut instrumentation = match instrument_pipeline(capture, pipeline, emitted, false)? {
        Some(instrumentation) => instrumentation,
        None => {
            return Err(Error::UnsupportedCapture(
                "mesh extraction found no mesh shader stage to instrument".to_owned(),
            ));
        }
    };
    let bytes = run_pass(
        capture,
        event,
        depth,
        frame,
        validate,
        &instrumentation,
        patch,
    )?;
    Ok(MeshExtraction {
        mesh_output: instrumentation.mesh_output.take(),
        task_output: task_instrumentation.task_output.clone(),
        bytes,
        meshlets: emitted,
    })
}

fn meshlets_of(instrumentation: &MeshInstrumentation, bytes: &[u8]) -> Option<u64> {
    let output = instrumentation.task_output.as_ref()?;
    let stride = u64::from(output.slot_stride);
    let mut total = 0u64;
    for slot in 0..instrumentation.slots {
        let base = slot.saturating_mul(stride) as usize + output.counts_offset as usize;
        let bytes = bytes.get(base..base + 12)?;
        let read = |index: usize| {
            u32::from_le_bytes(
                bytes[index * 4..index * 4 + 4]
                    .try_into()
                    .expect("four bytes"),
            )
        };
        total = total.saturating_add(
            u64::from(read(0))
                .saturating_mul(u64::from(read(1)))
                .saturating_mul(u64::from(read(2))),
        );
    }
    Some(total)
}

fn mesh_pipeline(
    capture: &lampas_frame::Capture,
    frame: u32,
    event: u32,
) -> Result<(ObjectId, bool), Error> {
    let model = lampas_frame::Frame::build(capture, frame)?;
    let entry = model
        .events
        .iter()
        .find(|candidate| candidate.id.raw() == event)
        .ok_or(Error::MissingEvent(event))?;
    let pipeline = entry.pipeline.ok_or(Error::MissingEvent(event))?;
    let Some(object) = capture.objects.get(pipeline) else {
        return Err(Error::MissingObject(pipeline.raw()));
    };
    let Object::GraphicsPipeline(graphics) = &object.object else {
        return Err(Error::MissingObject(pipeline.raw()));
    };
    let has_task = graphics
        .stages
        .iter()
        .any(|stage| stage.stage == STAGE_TASK_EXT);
    Ok((pipeline, has_task))
}

fn run_pass(
    capture: &lampas_frame::Capture,
    event: u32,
    depth: u32,
    frame: u32,
    validate: bool,
    instrumentation: &MeshInstrumentation,
    patch: Option<&MeshPatch>,
) -> Result<Vec<u8>, Error> {
    let options = Options {
        compare: false,
        validate,
        profile: false,
        boundary: Some(Boundary {
            event,
            depth,
            resource: None,
            probe: None,
        }),
        target: None,
        frame: Some(frame),
        variant: None,
    };
    crate::replay::execute_instrumented(capture, &options, instrumentation, patch)
}

pub fn mesh_draws(
    capture: &lampas_frame::Capture,
    frame: u32,
    event: u32,
    contents: &BTreeMap<ObjectId, Vec<u8>>,
) -> Result<Vec<MeshDraw>, Error> {
    let model = lampas_frame::Frame::build(capture, frame)?;
    let entry = model
        .events
        .iter()
        .find(|candidate| candidate.id.raw() == event)
        .ok_or(Error::MissingEvent(event))?;
    let call = entry.draw.clone().ok_or(Error::MissingEvent(event))?;
    use lampas_frame::DrawCall;
    let draws = match &call {
        DrawCall::MeshTasks { group_count } => vec![MeshDraw {
            groups: *group_count,
        }],
        DrawCall::MeshTasksIndirect {
            buffer,
            offset,
            draw_count,
            stride,
        } => expand_indirect(
            contents,
            *buffer,
            *offset,
            *draw_count,
            *draw_count,
            *stride,
        )?,
        DrawCall::MeshTasksIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        } => {
            let data = contents
                .get(count_buffer)
                .ok_or(Error::MissingObject(count_buffer.raw()))?;
            let end = *count_offset as usize + 4;
            if end > data.len() {
                return Err(Error::MissingObject(count_buffer.raw()));
            }
            let count = u32::from_le_bytes(
                data[*count_offset as usize..end]
                    .try_into()
                    .expect("four bytes"),
            )
            .min(*max_draw_count);
            expand_indirect(contents, *buffer, *offset, count, *max_draw_count, *stride)?
        }
        _ => {
            return Err(Error::UnsupportedCommand(
                "geometry extraction of a non mesh draw",
            ));
        }
    };
    Ok(draws)
}

fn expand_indirect(
    contents: &BTreeMap<ObjectId, Vec<u8>>,
    buffer: ObjectId,
    offset: u64,
    count: u32,
    _limit: u32,
    stride: u32,
) -> Result<Vec<MeshDraw>, Error> {
    let data = contents
        .get(&buffer)
        .ok_or(Error::MissingObject(buffer.raw()))?;
    let mut draws = Vec::new();
    for sub in 0..count {
        let base = offset as usize + sub as usize * stride.max(12) as usize;
        if base + 12 > data.len() {
            break;
        }
        let read = |field: usize| {
            u32::from_le_bytes(
                data[base + field * 4..base + field * 4 + 4]
                    .try_into()
                    .expect("four bytes"),
            )
        };
        draws.push(MeshDraw {
            groups: [read(0), read(1), read(2)],
        });
    }
    Ok(draws)
}
