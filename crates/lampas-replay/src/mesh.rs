use std::collections::BTreeMap;

use ash::vk;
use lampas_core::ObjectId;
use lampas_model::vulkan::{GraphicsPipeline, Object, PipelineStage, SpecializationConstant};

use crate::error::{Error, check};
use crate::replay::{Boundary, Options};

const STAGE_MESH_EXT: u32 = lampas_shader::ShaderStage::Mesh.vulkan_flag();
const STAGE_TASK_EXT: u32 = lampas_shader::ShaderStage::Task.vulkan_flag();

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
    pub prefixes: Vec<u64>,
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
    let relay_words = match (task, mesh) {
        (Some(task_stage), Some(_)) if !task_only => {
            let task_entry = capture
                .objects
                .get(task_stage.module)
                .ok_or(Error::MissingObject(task_stage.module.raw()))?;
            let Object::Shader(task_shader) = &task_entry.object else {
                return Err(Error::MissingObject(task_stage.module.raw()));
            };
            Some(task_shader.code.clone())
        }
        _ => None,
    };
    let relay_stage = match task_only {
        true => None,
        false => task,
    };
    let has_relay = relay_words.is_some();
    let instrumented = lampas_shader::meshout::instrument(
        &shader.code,
        &lampas_shader::meshout::InstrumentConfig {
            spec_id: None,
            spec_value,
            relay: relay_words,
            slots,
        },
    )
    .map_err(|error| Error::UnsupportedCapture(format!("mesh instrumentation: {error}")))?;
    let relay_module = match (has_relay, relay_stage) {
        (true, Some(task_stage)) => {
            let task_entry = capture
                .objects
                .get(task_stage.module)
                .ok_or(Error::MissingObject(task_stage.module.raw()))?;
            let Object::Shader(task_shader) = &task_entry.object else {
                return Err(Error::MissingObject(task_stage.module.raw()));
            };
            let relayed = lampas_shader::meshout::instrument(
                &task_shader.code,
                &lampas_shader::meshout::InstrumentConfig {
                    spec_id: None,
                    spec_value: Vec::new(),
                    relay: Some(shader.code.clone()),
                    slots,
                },
            )
            .map_err(|error| Error::UnsupportedCapture(format!("mesh instrumentation: {error}")))?;
            Some(InstrumentedModule {
                pipeline: pipeline_id,
                stage: task_stage.stage,
                module: ObjectId::from_raw(0x7fff_1000 + pipeline_id.raw()),
                original: task_stage.module,
                spirv: relayed.spirv,
                spec_id: relayed
                    .task_output
                    .as_ref()
                    .map(|output| output.spec_id)
                    .unwrap_or(lampas_shader::meshout::DEFAULT_SPEC_ID),
            })
        }
        _ => None,
    };
    let module = ObjectId::from_raw(0x7fff_0000 + pipeline_id.raw());
    let (mesh_output, task_output) = (
        instrumented.mesh_output.clone(),
        instrumented.task_output.clone(),
    );
    let prefix_bytes = (slots.saturating_add(1)).saturating_mul(4);
    let mesh_size = mesh_output
        .as_ref()
        .map(|output| slots.saturating_mul(u64::from(output.meshlet_stride)))
        .unwrap_or(0);
    let task_size = task_output
        .as_ref()
        .map(|output| slots.saturating_mul(u64::from(output.slot_stride)))
        .unwrap_or(0);
    let size = if relay_module.is_some() {
        mesh_size.saturating_add(prefix_bytes)
    } else {
        mesh_size.max(task_size).max(prefix_bytes)
    };
    let mut modules = vec![InstrumentedModule {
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
    }];
    if let Some(relay_module) = relay_module {
        modules.push(relay_module);
    }
    Ok(Some(MeshInstrumentation {
        modules,
        size: size.max(1),
        mesh_output,
        task_output,
        slots,
        prefixes: Vec::new(),
    }))
}

pub(crate) fn apply_instrumentation(
    scene: &mut crate::object::Scene,
    context: &crate::context::Context,
    capture: &lampas_frame::Capture,
    instrumentation: &MeshInstrumentation,
) -> Result<ExtractionState, Error> {
    let state = allocate_output(context, instrumentation.size)?;
    if !instrumentation.prefixes.is_empty()
        && let Some(output) = &instrumentation.mesh_output
    {
        let stride = u64::from(output.meshlet_stride);
        let mut bytes: Vec<u8> = Vec::new();
        for prefix in &instrumentation.prefixes {
            let offset = prefix
                .checked_mul(stride)
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| {
                    Error::UnsupportedCapture(format!(
                        "meshlet prefix {prefix} at stride {stride} exceeds the offset range the extraction buffer can hold"
                    ))
                })?;
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        let length = bytes.len().min(state.bytes as usize) as u64;
        if length > 0 {
            let pointer = check("vkMapMemory", unsafe {
                context
                    .device
                    .map_memory(state.memory, 0, length, vk::MemoryMapFlags::empty())
            })?;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    pointer.cast::<u8>(),
                    length as usize,
                );
                context.device.unmap_memory(state.memory);
            }
        }
    }
    let info = vk::BufferDeviceAddressInfo::default().buffer(state.buffer);
    let address = context.buffer_address(&info)?;
    for module in &instrumentation.modules {
        let create = vk::ShaderModuleCreateInfo::default().code(&module.spirv);
        let handle = check("vkCreateShaderModule", unsafe {
            context.device.create_shader_module(&create, None)
        })?;
        scene.shaders.insert(module.module, handle);
        scene.register_owner(module.module, scene.owner(module.pipeline)?);
    }
    let mut by_pipeline: std::collections::BTreeMap<ObjectId, Vec<&InstrumentedModule>> =
        std::collections::BTreeMap::new();
    for module in &instrumentation.modules {
        by_pipeline.entry(module.pipeline).or_default().push(module);
    }
    for (pipeline_id, modules) in &by_pipeline {
        let Some(entry) = capture.objects.get(*pipeline_id) else {
            return Err(Error::MissingObject(pipeline_id.raw()));
        };
        let Object::GraphicsPipeline(pipeline) = &entry.object else {
            return Err(Error::MissingObject(pipeline_id.raw()));
        };
        let mut patched: GraphicsPipeline = pipeline.as_ref().clone();
        for module in modules {
            for stage in patched.stages.iter_mut() {
                let original_stage =
                    if stage.stage == module.stage && stage.module == module.original {
                        Some(stage.module)
                    } else {
                        None
                    };
                if original_stage.is_none() {
                    continue;
                }
                stage.module = module.module;
                merge_spec_constant(stage, module.spec_id, address);
            }
        }
        let previous = scene.graphics_pipelines.get(pipeline_id).copied();
        scene.create_graphics_pipeline(context, *pipeline_id, &patched)?;
        if let Some(previous) = previous
            && Some(previous) != scene.graphics_pipelines.get(pipeline_id).copied()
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
    instrumentation.prefixes = task_prefixes(&task_instrumentation, &task_bytes);
    let bytes = run_pass(
        capture,
        event,
        depth,
        frame,
        validate,
        &instrumentation,
        patch,
    )?;
    let table_bytes = emitted.saturating_add(1).saturating_mul(4) as usize;
    let bytes = if bytes.len() >= table_bytes {
        bytes[table_bytes..].to_vec()
    } else {
        bytes
    };
    Ok(MeshExtraction {
        mesh_output: instrumentation.mesh_output.take(),
        task_output: task_instrumentation.task_output.clone(),
        bytes,
        meshlets: emitted,
    })
}

fn task_prefixes(instrumentation: &MeshInstrumentation, bytes: &[u8]) -> Vec<u64> {
    let Some(output) = instrumentation.task_output.as_ref() else {
        return Vec::new();
    };
    let stride = u64::from(output.slot_stride);
    let mut prefixes = Vec::new();
    let mut total = 0u64;
    for slot in 0..instrumentation.slots {
        prefixes.push(total);
        let base = slot.saturating_mul(stride) as usize + output.counts_offset as usize;
        let Some(counts) = bytes.get(base..base + 12) else {
            continue;
        };
        let read = |index: usize| {
            u32::from_le_bytes(
                counts[index * 4..index * 4 + 4]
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
    prefixes.push(total);
    prefixes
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
            let Some(start) = usize::try_from(*count_offset)
                .ok()
                .filter(|start| start.checked_add(4).is_some_and(|end| end <= data.len()))
            else {
                return Err(Error::MissingObject(count_buffer.raw()));
            };
            let count = u32::from_le_bytes(data[start..start + 4].try_into().expect("four bytes"))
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
        let Some(base) = offset
            .checked_add(u64::from(sub) * u64::from(stride.max(12)))
            .and_then(|base| {
                base.checked_add(12)
                    .filter(|end| *end <= data.len() as u64)
                    .map(|_| base)
            })
        else {
            break;
        };
        let base = base as usize;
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
