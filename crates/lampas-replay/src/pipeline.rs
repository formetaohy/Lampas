use std::ffi::{CString, c_void};

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{
    DescriptorSetLayout, GraphicsPipeline, Object, PipelineLayout, PipelineStage, StencilOpState,
    pipeline_state,
};

use crate::context::{Context, c_string, raw_stage_flags};
use crate::error::{Error, check};
use crate::object::Scene;

#[derive(Clone)]
pub struct CompileTarget {
    pub device: ash::Device,
    pub pipeline_cache: vk::PipelineCache,
    pub ray_tracing: ash::khr::ray_tracing_pipeline::Device,
}

impl CompileTarget {
    pub fn of(context: &Context) -> Self {
        Self {
            device: context.device.clone(),
            pipeline_cache: context.pipeline_cache,
            ray_tracing: context.ray_tracing.clone(),
        }
    }
}

pub fn split_by_realm(
    inputs: PipelineInputs,
    scene: &Scene,
    realms: usize,
) -> Vec<(usize, PipelineInputs)> {
    let mut grouped: std::collections::BTreeMap<usize, PipelineInputs> =
        std::collections::BTreeMap::new();
    let tables = inputs.tables;
    for (id, pipeline) in inputs.graphics {
        grouped
            .entry(scene.owner(id).min(realms - 1))
            .or_insert_with(|| PipelineInputs {
                tables: PipelineTables::default(),
                graphics: Vec::new(),
                compute: Vec::new(),
                ray_tracing: Vec::new(),
            })
            .graphics
            .push((id, pipeline));
    }
    for (id, pipeline) in inputs.compute {
        grouped
            .entry(scene.owner(id).min(realms - 1))
            .or_insert_with(|| PipelineInputs {
                tables: PipelineTables::default(),
                graphics: Vec::new(),
                compute: Vec::new(),
                ray_tracing: Vec::new(),
            })
            .compute
            .push((id, pipeline));
    }
    for (id, pipeline) in inputs.ray_tracing {
        grouped
            .entry(scene.owner(id).min(realms - 1))
            .or_insert_with(|| PipelineInputs {
                tables: PipelineTables::default(),
                graphics: Vec::new(),
                compute: Vec::new(),
                ray_tracing: Vec::new(),
            })
            .ray_tracing
            .push((id, pipeline));
    }
    let mut result = Vec::new();
    for (realm, mut inputs) in grouped {
        inputs.tables = PipelineTables {
            shaders: tables
                .shaders
                .iter()
                .filter(|(id, _)| scene.owner(**id) == realm)
                .map(|(id, handle)| (*id, *handle))
                .collect(),
            pipeline_layouts: tables
                .pipeline_layouts
                .iter()
                .filter(|(id, _)| scene.owner(**id) == realm)
                .map(|(id, handle)| (*id, *handle))
                .collect(),
            render_passes: tables
                .render_passes
                .iter()
                .filter(|(id, _)| scene.owner(**id) == realm)
                .map(|(id, handle)| (*id, *handle))
                .collect(),
        };
        result.push((realm, inputs));
    }
    result
}

#[derive(Clone, Default)]
pub struct PipelineTables {
    pub shaders: std::collections::BTreeMap<ObjectId, vk::ShaderModule>,
    pub pipeline_layouts: std::collections::BTreeMap<ObjectId, vk::PipelineLayout>,
    pub render_passes: std::collections::BTreeMap<ObjectId, vk::RenderPass>,
}

fn replay_pipeline_flags(flags: u32) -> vk::PipelineCreateFlags {
    let descriptor_buffer = vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT.as_raw();
    vk::PipelineCreateFlags::from_raw(flags & !descriptor_buffer)
}

#[repr(C)]
struct ChainHeader {
    s_type: i32,
    p_next: *mut c_void,
}

fn chain_nodes(nodes: &mut [Option<*mut c_void>]) -> *mut c_void {
    let mut head: *mut c_void = std::ptr::null_mut();
    for node in nodes.iter_mut().rev().flatten() {
        unsafe { (*node.cast::<ChainHeader>()).p_next = head };
        head = *node;
    }
    head
}

#[derive(Clone)]
pub struct PipelineInputs {
    pub tables: PipelineTables,
    pub graphics: Vec<(ObjectId, GraphicsPipeline)>,
    pub compute: Vec<(ObjectId, lampas_model::vulkan::ComputePipeline)>,
    pub ray_tracing: Vec<(ObjectId, lampas_model::vulkan::RayTracingPipeline)>,
}

impl PipelineInputs {
    pub fn collect(scene: &Scene, capture: &Capture) -> Option<Self> {
        let mut graphics = Vec::new();
        let mut compute = Vec::new();
        let mut ray_tracing = Vec::new();
        for entry in capture.objects.iter() {
            match &entry.object {
                Object::GraphicsPipeline(pipeline) => {
                    graphics.push((entry.id, pipeline.as_ref().clone()))
                }
                Object::ComputePipeline(pipeline) => compute.push((entry.id, pipeline.clone())),
                Object::RayTracingPipeline(pipeline) => {
                    ray_tracing.push((entry.id, pipeline.clone()))
                }
                _ => {}
            }
        }
        if graphics.is_empty() && compute.is_empty() && ray_tracing.is_empty() {
            return None;
        }
        Some(Self {
            tables: PipelineTables {
                shaders: scene
                    .shaders
                    .iter()
                    .map(|(id, handle)| (*id, *handle))
                    .collect(),
                pipeline_layouts: scene
                    .pipeline_layouts
                    .iter()
                    .map(|(id, handle)| (*id, *handle))
                    .collect(),
                render_passes: scene
                    .render_passes
                    .iter()
                    .map(|(id, handle)| (*id, *handle))
                    .collect(),
            },
            graphics,
            compute,
            ray_tracing,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.graphics.is_empty() && self.compute.is_empty() && self.ray_tracing.is_empty()
    }
}

#[derive(Default)]
pub struct CompiledPipelines {
    pub graphics: std::collections::BTreeMap<ObjectId, vk::Pipeline>,
    pub compute: std::collections::BTreeMap<ObjectId, vk::Pipeline>,
    pub ray_tracing: std::collections::BTreeMap<ObjectId, vk::Pipeline>,
}

#[derive(Clone, Copy)]
enum CompileTask {
    Graphics(usize),
    Compute(usize),
    RayTracing(usize),
}

impl CompileTask {
    fn kind(self) -> usize {
        match self {
            Self::Graphics(_) => 0,
            Self::Compute(_) => 1,
            Self::RayTracing(_) => 2,
        }
    }

    fn position(self) -> usize {
        match self {
            Self::Graphics(position) | Self::Compute(position) | Self::RayTracing(position) => {
                position
            }
        }
    }
}

struct CompileOutcome {
    kind: usize,
    position: usize,
    result: Result<vk::Pipeline, Error>,
}

fn depths(ids: &[ObjectId], libraries: &[Vec<ObjectId>]) -> Vec<u32> {
    let positions: std::collections::HashMap<ObjectId, usize> = ids
        .iter()
        .enumerate()
        .map(|(position, id)| (*id, position))
        .collect();
    let mut depths = vec![0u32; ids.len()];
    for (position, libraries) in libraries.iter().enumerate() {
        let mut depth = 0u32;
        for library in libraries {
            if let Some(library) = positions.get(library).copied()
                && library < position
            {
                depth = depth.max(depths[library] + 1);
            }
        }
        depths[position] = depth;
    }
    depths
}

fn schedule(inputs: &PipelineInputs) -> Vec<Vec<CompileTask>> {
    let mut waves: std::collections::BTreeMap<u32, Vec<CompileTask>> =
        std::collections::BTreeMap::new();
    for position in 0..inputs.compute.len() {
        waves
            .entry(0)
            .or_default()
            .push(CompileTask::Compute(position));
    }
    let graphics_ids: Vec<ObjectId> = inputs.graphics.iter().map(|(id, _)| *id).collect();
    let graphics_libraries: Vec<Vec<ObjectId>> = inputs
        .graphics
        .iter()
        .map(|(_, pipeline)| pipeline.libraries.clone())
        .collect();
    for (position, depth) in depths(&graphics_ids, &graphics_libraries)
        .iter()
        .copied()
        .enumerate()
    {
        waves
            .entry(depth)
            .or_default()
            .push(CompileTask::Graphics(position));
    }
    let ray_tracing_ids: Vec<ObjectId> = inputs.ray_tracing.iter().map(|(id, _)| *id).collect();
    let ray_tracing_libraries: Vec<Vec<ObjectId>> = inputs
        .ray_tracing
        .iter()
        .map(|(_, pipeline)| pipeline.libraries.clone())
        .collect();
    for (position, depth) in depths(&ray_tracing_ids, &ray_tracing_libraries)
        .iter()
        .copied()
        .enumerate()
    {
        waves
            .entry(depth)
            .or_default()
            .push(CompileTask::RayTracing(position));
    }
    waves.into_values().collect()
}

type Linked = std::collections::BTreeMap<ObjectId, vk::Pipeline>;

struct CompileShares<'a> {
    inputs: &'a PipelineInputs,
    target: &'a CompileTarget,
    graphics_positions: std::collections::HashMap<ObjectId, usize>,
    ray_tracing_positions: std::collections::HashMap<ObjectId, usize>,
    graphics_linked: std::sync::RwLock<Linked>,
    ray_tracing_linked: std::sync::RwLock<Linked>,
}

impl CompileShares<'_> {
    fn compile(&self, task: CompileTask) -> Result<vk::Pipeline, Error> {
        match task {
            CompileTask::Graphics(position) => {
                let (id, pipeline) = &self.inputs.graphics[position];
                let linked: Linked = self
                    .graphics_linked
                    .read()
                    .expect("lampas pipeline compilation graphics links lock")
                    .iter()
                    .filter(|(id, _)| {
                        self.graphics_positions
                            .get(id)
                            .is_some_and(|earlier| *earlier < position)
                    })
                    .map(|(id, handle)| (*id, *handle))
                    .collect();
                compile_graphics(
                    &self.inputs.tables,
                    &linked,
                    self.target,
                    *id,
                    pipeline,
                    None,
                )
            }
            CompileTask::Compute(position) => {
                let (_, pipeline) = &self.inputs.compute[position];
                compile_compute(&self.inputs.tables, self.target, pipeline)
            }
            CompileTask::RayTracing(position) => {
                let (id, pipeline) = &self.inputs.ray_tracing[position];
                let linked: Linked = self
                    .ray_tracing_linked
                    .read()
                    .expect("lampas pipeline compilation ray tracing links lock")
                    .iter()
                    .filter(|(id, _)| {
                        self.ray_tracing_positions
                            .get(id)
                            .is_some_and(|earlier| *earlier < position)
                    })
                    .map(|(id, handle)| (*id, *handle))
                    .collect();
                compile_ray_tracing(&self.inputs.tables, &linked, self.target, *id, pipeline)
            }
        }
    }
}

fn run_wave(
    shares: &CompileShares,
    tasks: &[CompileTask],
    next: &std::sync::atomic::AtomicUsize,
    results: &std::sync::mpsc::Sender<CompileOutcome>,
) {
    loop {
        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let Some(task) = tasks.get(index).copied() else {
            break;
        };
        let result = shares.compile(task);
        results
            .send(CompileOutcome {
                kind: task.kind(),
                position: task.position(),
                result,
            })
            .expect("lampas pipeline compilation results channel is open");
    }
}

pub fn compile_pipelines(
    inputs: &PipelineInputs,
    target: &CompileTarget,
) -> Result<CompiledPipelines, Error> {
    let start = std::time::Instant::now();
    let waves = schedule(inputs);
    let total: usize = waves.iter().map(Vec::len).sum();
    crate::replay::trace(&format!(
        "pipeline compilation starts: {total} pipelines in {} waves",
        waves.len()
    ));
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(1)
        .min(total)
        .max(1);
    let mut graphics: Vec<Option<Result<vk::Pipeline, Error>>> =
        (0..inputs.graphics.len()).map(|_| None).collect();
    let mut compute: Vec<Option<Result<vk::Pipeline, Error>>> =
        (0..inputs.compute.len()).map(|_| None).collect();
    let mut ray_tracing: Vec<Option<Result<vk::Pipeline, Error>>> =
        (0..inputs.ray_tracing.len()).map(|_| None).collect();
    let mut graphics_compiled: Linked = Linked::new();
    let mut ray_tracing_compiled: Linked = Linked::new();
    let counters: Vec<std::sync::atomic::AtomicUsize> = waves
        .iter()
        .map(|_| std::sync::atomic::AtomicUsize::new(0))
        .collect();
    let (results_tx, results_rx) = std::sync::mpsc::channel::<CompileOutcome>();
    let shares = CompileShares {
        inputs,
        target,
        graphics_positions: inputs
            .graphics
            .iter()
            .enumerate()
            .map(|(position, (id, _))| (*id, position))
            .collect(),
        ray_tracing_positions: inputs
            .ray_tracing
            .iter()
            .enumerate()
            .map(|(position, (id, _))| (*id, position))
            .collect(),
        graphics_linked: std::sync::RwLock::new(Linked::new()),
        ray_tracing_linked: std::sync::RwLock::new(Linked::new()),
    };
    let barrier = std::sync::Barrier::new(workers);
    std::thread::scope(|scope| {
        let barrier = &barrier;
        let waves = &waves;
        let counters = &counters;
        let results_tx = &results_tx;
        let shares = &shares;
        for _ in 1..workers {
            std::thread::Builder::new()
                .name("lampas pipeline compilation".to_owned())
                .spawn_scoped(scope, move || {
                    for (wave, tasks) in waves.iter().enumerate() {
                        run_wave(shares, tasks, &counters[wave], results_tx);
                        barrier.wait();
                    }
                })
                .expect("lampas pipeline compilation worker spawns");
        }
        for (wave, tasks) in waves.iter().enumerate() {
            run_wave(shares, tasks, &counters[wave], results_tx);
            for _ in 0..tasks.len() {
                let outcome = results_rx
                    .recv()
                    .expect("lampas pipeline compilation workers report every task");
                if let Ok(handle) = outcome.result {
                    match outcome.kind {
                        0 => {
                            graphics_compiled.insert(inputs.graphics[outcome.position].0, handle);
                        }
                        2 => {
                            ray_tracing_compiled
                                .insert(inputs.ray_tracing[outcome.position].0, handle);
                        }
                        _ => {}
                    }
                }
                let slot = match outcome.kind {
                    0 => &mut graphics[outcome.position],
                    1 => &mut compute[outcome.position],
                    _ => &mut ray_tracing[outcome.position],
                };
                *slot = Some(outcome.result);
            }
            crate::replay::trace(&format!(
                "pipeline compilation wave {wave} finished ({} tasks)",
                tasks.len()
            ));
            if wave + 1 < waves.len() {
                *shares
                    .graphics_linked
                    .write()
                    .expect("lampas pipeline compilation graphics links lock") =
                    graphics_compiled.clone();
                *shares
                    .ray_tracing_linked
                    .write()
                    .expect("lampas pipeline compilation ray tracing links lock") =
                    ray_tracing_compiled.clone();
            }
            barrier.wait();
        }
    });
    crate::replay::trace(&format!(
        "compiled {total} pipelines in {}ms",
        start.elapsed().as_millis()
    ));
    for outcomes in [&mut graphics, &mut compute, &mut ray_tracing] {
        for outcome in outcomes.iter_mut() {
            if matches!(outcome, Some(Err(_)))
                && let Some(Err(error)) = outcome.take()
            {
                return Err(error);
            }
        }
    }
    let mut compiled = CompiledPipelines::default();
    for (position, outcome) in graphics.iter().enumerate() {
        if let Some(Ok(handle)) = outcome {
            compiled
                .graphics
                .insert(inputs.graphics[position].0, *handle);
        }
    }
    for (position, outcome) in compute.iter().enumerate() {
        if let Some(Ok(handle)) = outcome {
            compiled.compute.insert(inputs.compute[position].0, *handle);
        }
    }
    for (position, outcome) in ray_tracing.iter().enumerate() {
        if let Some(Ok(handle)) = outcome {
            compiled
                .ray_tracing
                .insert(inputs.ray_tracing[position].0, *handle);
        }
    }
    Ok(compiled)
}
impl Scene {
    pub fn adopt_pipelines(
        &mut self,
        compiled: &CompiledPipelines,
        capture: &Capture,
    ) -> Result<(), Error> {
        for (id, handle) in &compiled.graphics {
            self.graphics_pipelines.insert(*id, *handle);
        }
        for (id, handle) in &compiled.compute {
            self.compute_pipelines.insert(*id, *handle);
        }
        for (id, handle) in &compiled.ray_tracing {
            self.ray_tracing_pipelines.insert(*id, *handle);
        }
        for (id, handle) in &compiled.ray_tracing {
            let Some(entry) = capture.objects.get(*id) else {
                continue;
            };
            let Object::RayTracingPipeline(pipeline) = &entry.object else {
                continue;
            };
            let Some(captured) = capture.shader_group_handles(*id) else {
                continue;
            };
            let group_count = pipeline.groups.len();
            if group_count == 0 || captured.len() % group_count != 0 {
                return Err(Error::MissingShaderGroupHandles(*id));
            }
            let handle_size = captured.len() / group_count;
            let replay = unsafe {
                self.ray_tracing_loader(self.owner(*id))
                    .get_ray_tracing_shader_group_handles(
                        *handle,
                        0,
                        group_count as u32,
                        captured.len(),
                    )
            }
            .map_err(|source| Error::Vulkan {
                call: "vkGetRayTracingShaderGroupHandlesKHR",
                source,
            })?;
            if replay.len() != captured.len() {
                return Err(Error::MissingShaderGroupHandles(*id));
            }
            self.ray_tracing_handles.insert(
                *id,
                crate::object::RayTracingHandles {
                    captured,
                    replay,
                    handle_size,
                },
            );
        }
        Ok(())
    }

    pub fn create_set_layout(
        &mut self,
        context: &Context,
        id: ObjectId,
        layout: &DescriptorSetLayout,
    ) -> Result<(), Error> {
        if let Some(binding) = layout
            .bindings
            .iter()
            .find(|binding| crate::descriptor::descriptor_type(binding.descriptor_type).is_none())
        {
            return Err(Error::UnsupportedDescriptorType(binding.descriptor_type));
        }
        let immutable: Vec<Vec<vk::Sampler>> = layout
            .bindings
            .iter()
            .map(|binding| {
                binding
                    .immutable_samplers
                    .iter()
                    .map(|sampler| {
                        self.samplers
                            .get(sampler)
                            .copied()
                            .ok_or(Error::MissingObject(sampler.raw()))
                    })
                    .collect()
            })
            .collect::<Result<_, Error>>()?;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = layout
            .bindings
            .iter()
            .zip(immutable.iter())
            .map(|(binding, samplers)| {
                let binding = vk::DescriptorSetLayoutBinding::default()
                    .binding(binding.binding)
                    .descriptor_type(vk::DescriptorType::from_raw(binding.descriptor_type as i32))
                    .descriptor_count(binding.count)
                    .stage_flags(raw_stage_flags(binding.stages));
                if samplers.is_empty() {
                    binding
                } else {
                    binding.immutable_samplers(samplers)
                }
            })
            .collect();
        let mutable_types: Vec<Vec<vk::DescriptorType>> = layout
            .bindings
            .iter()
            .map(|binding| {
                binding
                    .mutable_types
                    .iter()
                    .map(|raw| vk::DescriptorType::from_raw(*raw as i32))
                    .collect()
            })
            .collect();
        let mutable_lists: Vec<vk::MutableDescriptorTypeListEXT> = mutable_types
            .iter()
            .map(|types| {
                vk::MutableDescriptorTypeListEXT::default().descriptor_types(types.as_slice())
            })
            .collect();
        let mut mutable_info = vk::MutableDescriptorTypeCreateInfoEXT::default()
            .mutable_descriptor_type_lists(&mutable_lists);
        let binding_flags: Vec<vk::DescriptorBindingFlags> = layout
            .bindings
            .iter()
            .map(|binding| vk::DescriptorBindingFlags::from_raw(binding.flags))
            .collect();
        let mut flag_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let descriptor_buffer_only = vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT
            .as_raw()
            | vk::DescriptorSetLayoutCreateFlags::EMBEDDED_IMMUTABLE_SAMPLERS_EXT.as_raw();
        let flags =
            vk::DescriptorSetLayoutCreateFlags::from_raw(layout.flags & !descriptor_buffer_only);
        let mut info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(flags)
            .bindings(&bindings);
        if layout
            .bindings
            .iter()
            .any(|binding| !binding.mutable_types.is_empty())
        {
            info = info.push_next(&mut mutable_info);
        }
        if binding_flags.iter().any(|flag| !flag.is_empty()) {
            info = info.push_next(&mut flag_info);
        }
        let handle = check("vkCreateDescriptorSetLayout", unsafe {
            context.device.create_descriptor_set_layout(&info, None)
        })?;
        self.set_layouts.insert(id, handle);
        Ok(())
    }

    pub fn create_pipeline_layout(
        &mut self,
        context: &Context,
        id: ObjectId,
        layout: &PipelineLayout,
    ) -> Result<(), Error> {
        let set_layouts: Vec<vk::DescriptorSetLayout> = layout
            .set_layouts
            .iter()
            .map(|set| {
                self.set_layouts
                    .get(set)
                    .copied()
                    .ok_or(Error::MissingObject(set.raw()))
            })
            .collect::<Result<_, _>>()?;
        let ranges: Vec<vk::PushConstantRange> = layout
            .push_constants
            .iter()
            .map(|range| {
                vk::PushConstantRange::default()
                    .stage_flags(raw_stage_flags(range.stages))
                    .offset(range.offset)
                    .size(range.size)
            })
            .collect();
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&ranges);
        let handle = check("vkCreatePipelineLayout", unsafe {
            context.device.create_pipeline_layout(&info, None)
        })?;
        self.pipeline_layouts.insert(id, handle);
        Ok(())
    }

    fn tables_view(&self) -> PipelineTables {
        PipelineTables {
            shaders: self
                .shaders
                .iter()
                .map(|(id, handle)| (*id, *handle))
                .collect(),
            pipeline_layouts: self
                .pipeline_layouts
                .iter()
                .map(|(id, handle)| (*id, *handle))
                .collect(),
            render_passes: self
                .render_passes
                .iter()
                .map(|(id, handle)| (*id, *handle))
                .collect(),
        }
    }

    pub fn create_graphics_pipeline(
        &mut self,
        context: &Context,
        id: ObjectId,
        pipeline: &GraphicsPipeline,
    ) -> Result<(), Error> {
        let tables = self.tables_view();
        let linked = self
            .graphics_pipelines
            .iter()
            .map(|(id, handle)| (*id, *handle))
            .collect();
        let handle = compile_graphics(
            &tables,
            &linked,
            &CompileTarget::of(context),
            id,
            pipeline,
            None,
        )?;
        self.graphics_pipelines.insert(id, handle);
        Ok(())
    }

    pub fn create_graphics_pipeline_variant(
        &mut self,
        context: &Context,
        capture: &lampas_frame::Capture,
        id: ObjectId,
        variant: lampas_frame::history::VariantKind,
    ) -> Result<Option<vk::Pipeline>, Error> {
        if let Some(handle) = self.graphics_pipeline_variants.get(&(id, variant)) {
            return Ok(Some(*handle));
        }
        let Some(entry) = capture.objects.get(id) else {
            return Err(Error::MissingObject(id.raw()));
        };
        let Object::GraphicsPipeline(pipeline) = &entry.object else {
            return Err(Error::MissingObject(id.raw()));
        };
        let state = match variant {
            lampas_frame::history::VariantKind::DepthTestDisabled
            | lampas_frame::history::VariantKind::StencilTestDisabled => {
                pipeline_state::DEPTH_STENCIL
            }
            lampas_frame::history::VariantKind::CullingDisabled
            | lampas_frame::history::VariantKind::RasterizerDiscardDisabled => {
                pipeline_state::RASTERIZATION
            }
            lampas_frame::history::VariantKind::WriteMaskDisabled { .. }
            | lampas_frame::history::VariantKind::BlendDisabled { .. } => {
                pipeline_state::COLOR_BLEND
            }
        };
        if !pipeline.has_state(state) {
            return Ok(None);
        }
        let tables = self.tables_view();
        let linked = self
            .graphics_pipelines
            .iter()
            .map(|(id, handle)| (*id, *handle))
            .collect();
        let handle = compile_graphics(
            &tables,
            &linked,
            &CompileTarget::of(context),
            id,
            pipeline,
            Some(variant),
        )?;
        self.graphics_pipeline_variants
            .insert((id, variant), handle);
        Ok(Some(handle))
    }
}

pub(crate) fn compile_graphics(
    tables: &PipelineTables,
    linked: &std::collections::BTreeMap<ObjectId, vk::Pipeline>,
    target: &CompileTarget,
    id: ObjectId,
    pipeline: &GraphicsPipeline,
    variant: Option<lampas_frame::history::VariantKind>,
) -> Result<vk::Pipeline, Error> {
    if pipeline.stages.is_empty() && !pipeline.links_libraries() && !pipeline.is_library() {
        return Err(Error::MissingShaderStages(id));
    }
    let entry_points: Vec<CString> = pipeline
        .stages
        .iter()
        .map(|stage| c_string(&stage.entry_point))
        .collect::<Result<_, Error>>()?;
    let specializations: Vec<SpecializationBuild> = pipeline
        .stages
        .iter()
        .map(SpecializationBuild::from)
        .collect();
    let specialization_infos: Vec<Option<vk::SpecializationInfo<'_>>> = specializations
        .iter()
        .map(SpecializationBuild::info)
        .collect();
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = pipeline
        .stages
        .iter()
        .zip(entry_points.iter())
        .zip(specialization_infos.iter())
        .map(|((stage, entry), specialization)| {
            let module = tables
                .shaders
                .get(&stage.module)
                .copied()
                .ok_or(Error::MissingObject(stage.module.raw()))?;
            let mut info = vk::PipelineShaderStageCreateInfo::default()
                .stage(raw_stage_flags(stage.stage))
                .module(module)
                .name(entry.as_c_str());
            if let Some(specialization) = specialization.as_ref() {
                info = info.specialization_info(specialization);
            }
            Ok(info)
        })
        .collect::<Result<_, Error>>()?;
    let bindings: Vec<vk::VertexInputBindingDescription> = pipeline
        .vertex_bindings
        .iter()
        .map(|binding| {
            vk::VertexInputBindingDescription::default()
                .binding(binding.binding)
                .stride(binding.stride)
                .input_rate(vk::VertexInputRate::from_raw(binding.input_rate as i32))
        })
        .collect();
    let attributes: Vec<vk::VertexInputAttributeDescription> = pipeline
        .vertex_attributes
        .iter()
        .map(|attribute| {
            vk::VertexInputAttributeDescription::default()
                .location(attribute.location)
                .binding(attribute.binding)
                .format(vk::Format::from_raw(attribute.format as i32))
                .offset(attribute.offset)
        })
        .collect();
    let divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = pipeline
        .vertex_bindings
        .iter()
        .filter(|binding| binding.divisor != 1)
        .map(|binding| vk::VertexInputBindingDivisorDescriptionKHR {
            binding: binding.binding,
            divisor: binding.divisor,
        })
        .collect();
    let mut divisor_state = vk::PipelineVertexInputDivisorStateCreateInfoKHR::default()
        .vertex_binding_divisors(&divisors);
    let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);
    if !divisors.is_empty() {
        vertex_input = vertex_input.push_next(&mut divisor_state);
    }
    let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::from_raw(pipeline.topology as i32))
        .primitive_restart_enable(pipeline.primitive_restart);
    let tessellation = tessellated(pipeline).then(|| {
        vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(pipeline.patch_control_points.max(1))
    });
    let viewports: Vec<vk::Viewport> = if pipeline.viewports.is_empty() {
        if pipeline
            .dynamic_states
            .contains(&DYNAMIC_VIEWPORT_WITH_COUNT)
        {
            Vec::new()
        } else {
            vec![vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 1.0,
                min_depth: 0.0,
                max_depth: 1.0,
            }]
        }
    } else {
        pipeline
            .viewports
            .iter()
            .map(|viewport| vk::Viewport {
                x: viewport.x,
                y: viewport.y,
                width: viewport.width,
                height: viewport.height,
                min_depth: viewport.min_depth,
                max_depth: viewport.max_depth,
            })
            .collect()
    };
    let scissors: Vec<vk::Rect2D> = if pipeline.scissors.is_empty() {
        if pipeline
            .dynamic_states
            .contains(&DYNAMIC_SCISSOR_WITH_COUNT)
        {
            Vec::new()
        } else {
            vec![vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 1,
                    height: 1,
                },
            }]
        }
    } else {
        pipeline
            .scissors
            .iter()
            .map(|scissor| vk::Rect2D {
                offset: vk::Offset2D {
                    x: scissor.offset[0],
                    y: scissor.offset[1],
                },
                extent: vk::Extent2D {
                    width: scissor.extent[0],
                    height: scissor.extent[1],
                },
            })
            .collect()
    };
    let mut viewport = vk::PipelineViewportStateCreateInfo::default()
        .viewports(&viewports)
        .scissors(&scissors);
    let scaling_tables: Vec<vk::ViewportWScalingNV> = pipeline
        .viewport_w_scaling
        .as_ref()
        .map(|scaling| {
            scaling
                .scalings
                .iter()
                .map(|entry| vk::ViewportWScalingNV {
                    xcoeff: entry.xcoeff,
                    ycoeff: entry.ycoeff,
                })
                .collect()
        })
        .unwrap_or_default();
    let mut viewport_w_scaling = pipeline.viewport_w_scaling.as_ref().map(|scaling| {
        vk::PipelineViewportWScalingStateCreateInfoNV::default()
            .viewport_w_scaling_enable(scaling.enable)
            .viewport_w_scalings(&scaling_tables)
    });
    let order_locations: Vec<Vec<vk::CoarseSampleLocationNV>> = pipeline
        .coarse_sample_order
        .as_ref()
        .map(|order| {
            order
                .customs
                .iter()
                .map(|custom| {
                    custom
                        .locations
                        .iter()
                        .map(|location| vk::CoarseSampleLocationNV {
                            pixel_x: location.pixel_x,
                            pixel_y: location.pixel_y,
                            sample: location.sample,
                        })
                        .collect()
                })
                .collect()
        })
        .unwrap_or_default();
    let order_customs: Vec<vk::CoarseSampleOrderCustomNV<'_>> = pipeline
        .coarse_sample_order
        .as_ref()
        .map(|order| {
            order
                .customs
                .iter()
                .zip(order_locations.iter())
                .map(|(custom, locations)| vk::CoarseSampleOrderCustomNV {
                    shading_rate: vk::ShadingRatePaletteEntryNV::from_raw(
                        custom.shading_rate as i32,
                    ),
                    sample_count: custom.sample_count,
                    sample_location_count: locations.len() as u32,
                    p_sample_locations: locations.as_ptr(),
                    _marker: std::marker::PhantomData,
                })
                .collect()
        })
        .unwrap_or_default();
    let mut coarse_sample_order = pipeline.coarse_sample_order.as_ref().map(|order| {
        vk::PipelineViewportCoarseSampleOrderStateCreateInfoNV::default()
            .sample_order_type(vk::CoarseSampleOrderTypeNV::from_raw(
                order.order_type as i32,
            ))
            .custom_sample_orders(&order_customs)
    });
    viewport.p_next = chain_nodes(&mut [
        viewport_w_scaling
            .as_mut()
            .map(|node| std::ptr::from_mut(node).cast()),
        coarse_sample_order
            .as_mut()
            .map(|node| std::ptr::from_mut(node).cast()),
    ]);
    let mut provoking = vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default()
        .provoking_vertex_mode(vk::ProvokingVertexModeEXT::from_raw(
            pipeline.provoking_vertex_mode as i32,
        ));
    let mut line_state = vk::PipelineRasterizationLineStateCreateInfoKHR::default()
        .line_rasterization_mode(vk::LineRasterizationModeKHR::from_raw(
            pipeline.line_rasterization_mode as i32,
        ))
        .stippled_line_enable(pipeline.line_stipple_enable)
        .line_stipple_factor(pipeline.line_stipple_factor.max(1))
        .line_stipple_pattern(pipeline.line_stipple_pattern as u16);
    let mut rasterization = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(pipeline.depth_clamp)
        .rasterizer_discard_enable(pipeline.rasterizer_discard)
        .polygon_mode(vk::PolygonMode::from_raw(pipeline.polygon_mode as i32))
        .cull_mode(vk::CullModeFlags::from_raw(pipeline.cull_mode))
        .front_face(vk::FrontFace::from_raw(pipeline.front_face as i32))
        .depth_bias_enable(pipeline.depth_bias_enable)
        .depth_bias_constant_factor(pipeline.depth_bias[0])
        .depth_bias_clamp(pipeline.depth_bias[1])
        .depth_bias_slope_factor(pipeline.depth_bias[2])
        .line_width(pipeline.line_width);
    let mut conservative = pipeline.conservative.map(|conservative| {
        vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
            .conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::from_raw(
                conservative.mode as i32,
            ))
            .extra_primitive_overestimation_size(conservative.overestimation)
    });
    let mut depth_clip = pipeline.depth_clip_enable.map(|enabled| {
        vk::PipelineRasterizationDepthClipStateCreateInfoEXT::default().depth_clip_enable(enabled)
    });
    if let Some(conservative) = conservative.as_mut() {
        rasterization = rasterization.push_next(conservative);
    }
    if let Some(depth_clip) = depth_clip.as_mut() {
        rasterization = rasterization.push_next(depth_clip);
    }
    if pipeline.provoking_vertex_mode != 0 {
        rasterization = rasterization.push_next(&mut provoking);
    }
    if pipeline.line_rasterization_mode != 0
        || pipeline.line_stipple_enable
        || pipeline.line_stipple_factor > 1
        || pipeline.line_stipple_pattern != 0
    {
        rasterization = rasterization.push_next(&mut line_state);
    }
    let mut multisample = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::from_raw(pipeline.samples))
        .sample_shading_enable(pipeline.sample_shading)
        .min_sample_shading(pipeline.min_sample_shading)
        .sample_mask(&pipeline.sample_mask)
        .alpha_to_coverage_enable(pipeline.alpha_to_coverage)
        .alpha_to_one_enable(pipeline.alpha_to_one);
    let coverage = pipeline.coverage.as_ref();
    let mut coverage_modulation = coverage.map(|coverage| {
        vk::PipelineCoverageModulationStateCreateInfoNV::default()
            .coverage_modulation_mode(vk::CoverageModulationModeNV::from_raw(
                coverage.modulation_mode as i32,
            ))
            .coverage_modulation_table_enable(coverage.modulation_table_enable)
            .coverage_modulation_table(&coverage.modulation_table)
    });
    let mut coverage_reduction = coverage.map(|coverage| {
        vk::PipelineCoverageReductionStateCreateInfoNV::default().coverage_reduction_mode(
            vk::CoverageReductionModeNV::from_raw(coverage.reduction_mode as i32),
        )
    });
    multisample.p_next = chain_nodes(&mut [
        coverage_modulation
            .as_mut()
            .map(|node| std::ptr::from_mut(node).cast()),
        coverage_reduction
            .as_mut()
            .map(|node| std::ptr::from_mut(node).cast()),
    ]);
    let mut depth_stencil = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(pipeline.depth_test)
        .depth_write_enable(pipeline.depth_write)
        .depth_compare_op(vk::CompareOp::from_raw(pipeline.depth_compare as i32))
        .depth_bounds_test_enable(pipeline.depth_bounds_test)
        .min_depth_bounds(pipeline.depth_bounds[0])
        .max_depth_bounds(pipeline.depth_bounds[1])
        .stencil_test_enable(pipeline.stencil_test)
        .front(stencil_state(&pipeline.stencil_front))
        .back(stencil_state(&pipeline.stencil_back));
    if let Some(variant) = variant {
        use lampas_frame::history::VariantKind;
        match variant {
            VariantKind::DepthTestDisabled | VariantKind::StencilTestDisabled => {
                if !pipeline.has_state(pipeline_state::DEPTH_STENCIL) {
                    return Err(Error::UnsupportedObject {
                        id: id.raw(),
                        operation: "a depth test variant of a pipeline that carries no depth stencil state",
                    });
                }
                depth_stencil = match variant {
                    VariantKind::DepthTestDisabled => depth_stencil
                        .depth_test_enable(false)
                        .depth_bounds_test_enable(false),
                    VariantKind::StencilTestDisabled => depth_stencil.stencil_test_enable(false),
                    _ => unreachable!(
                        "lampas only derives depth variants from depth and stencil variants"
                    ),
                };
            }
            VariantKind::CullingDisabled | VariantKind::RasterizerDiscardDisabled => {
                if !pipeline.has_state(pipeline_state::RASTERIZATION) {
                    return Err(Error::UnsupportedObject {
                        id: id.raw(),
                        operation: "a rasterization variant of a pipeline that carries no rasterization state",
                    });
                }
                rasterization = match variant {
                    VariantKind::CullingDisabled => {
                        rasterization.cull_mode(vk::CullModeFlags::NONE)
                    }
                    VariantKind::RasterizerDiscardDisabled => {
                        rasterization.rasterizer_discard_enable(false)
                    }
                    _ => unreachable!(
                        "lampas only derives rasterization variants from rasterization overrides"
                    ),
                };
            }
            VariantKind::WriteMaskDisabled { .. } | VariantKind::BlendDisabled { .. } => {}
        }
    }
    let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = pipeline
        .color_attachments
        .iter()
        .enumerate()
        .map(|(index, attachment)| {
            let (blend_enable, write_mask) = match variant {
                Some(lampas_frame::history::VariantKind::WriteMaskDisabled { slot })
                    if slot as usize == index =>
                {
                    (attachment.blend_enable, 0xF)
                }
                Some(lampas_frame::history::VariantKind::BlendDisabled { slot })
                    if slot as usize == index =>
                {
                    (false, attachment.write_mask)
                }
                _ => (attachment.blend_enable, attachment.write_mask),
            };
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(blend_enable)
                .src_color_blend_factor(vk::BlendFactor::from_raw(attachment.source_color as i32))
                .dst_color_blend_factor(vk::BlendFactor::from_raw(
                    attachment.destination_color as i32,
                ))
                .color_blend_op(vk::BlendOp::from_raw(attachment.color_op as i32))
                .src_alpha_blend_factor(vk::BlendFactor::from_raw(attachment.source_alpha as i32))
                .dst_alpha_blend_factor(vk::BlendFactor::from_raw(
                    attachment.destination_alpha as i32,
                ))
                .alpha_blend_op(vk::BlendOp::from_raw(attachment.alpha_op as i32))
                .color_write_mask(vk::ColorComponentFlags::from_raw(write_mask))
        })
        .collect();
    let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
        .logic_op_enable(pipeline.logic_op_enable)
        .logic_op(vk::LogicOp::from_raw(pipeline.logic_op as i32))
        .attachments(&blend_attachments)
        .blend_constants(pipeline.blend_constants);
    let dynamic_states: Vec<vk::DynamicState> = pipeline
        .dynamic_states
        .iter()
        .map(|state| vk::DynamicState::from_raw(*state as i32))
        .collect();
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let layout = tables
        .pipeline_layouts
        .get(&pipeline.layout)
        .copied()
        .ok_or(Error::MissingObject(pipeline.layout.raw()))?;
    let render_pass = match pipeline.render_pass {
        Some(render_pass) => tables
            .render_passes
            .get(&render_pass)
            .copied()
            .ok_or(Error::MissingObject(render_pass.raw()))?,
        None => vk::RenderPass::null(),
    };
    let color_formats: Vec<vk::Format> = pipeline
        .rendering_color_formats
        .iter()
        .map(|format| vk::Format::from_raw(*format as i32))
        .collect();
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .view_mask(pipeline.rendering_view_mask)
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(vk::Format::from_raw(pipeline.rendering_depth_format as i32))
        .stencil_attachment_format(vk::Format::from_raw(
            pipeline.rendering_stencil_format as i32,
        ));
    let library_handles = pipeline
        .libraries
        .iter()
        .map(|library| {
            linked
                .get(library)
                .copied()
                .ok_or(Error::MissingObject(library.raw()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut library_chain = vk::PipelineLibraryCreateInfoKHR::default();
    let mut fragment_shading_rate = pipeline.fragment_shading_rate.map(|rate| {
        vk::PipelineFragmentShadingRateStateCreateInfoKHR::default()
            .fragment_size(vk::Extent2D {
                width: rate.extent[0],
                height: rate.extent[1],
            })
            .combiner_ops([
                vk::FragmentShadingRateCombinerOpKHR::from_raw(rate.combiner_ops[0] as i32),
                vk::FragmentShadingRateCombinerOpKHR::from_raw(rate.combiner_ops[1] as i32),
            ])
    });
    let location_table: Vec<vk::SampleLocationEXT> = pipeline
        .sample_locations
        .as_ref()
        .map(|locations| {
            locations
                .locations
                .iter()
                .map(|location| vk::SampleLocationEXT {
                    x: location.x,
                    y: location.y,
                })
                .collect()
        })
        .unwrap_or_default();
    let mut sample_locations = pipeline.sample_locations.as_ref().map(|locations| {
        vk::PipelineSampleLocationsStateCreateInfoEXT::default()
            .sample_locations_enable(locations.enable)
            .sample_locations_info(
                vk::SampleLocationsInfoEXT::default()
                    .sample_locations_per_pixel(vk::SampleCountFlags::from_raw(locations.samples))
                    .sample_location_grid_size(vk::Extent2D {
                        width: locations.grid[0],
                        height: locations.grid[1],
                    })
                    .sample_locations(&location_table),
            )
    });
    if let Some(locations) = sample_locations.as_mut() {
        multisample = multisample.push_next(locations);
    }
    let mut library_flags = vk::GraphicsPipelineLibraryCreateInfoEXT::default().flags(
        vk::GraphicsPipelineLibraryFlagsEXT::from_raw(pipeline.library_flags),
    );
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(replay_pipeline_flags(pipeline.flags))
        .layout(layout)
        .render_pass(render_pass)
        .subpass(pipeline.subpass);
    if !stages.is_empty() {
        info = info.stages(&stages);
    }
    if pipeline.has_state(pipeline_state::VERTEX_INPUT) && !mesh_shaded(pipeline) {
        info = info.vertex_input_state(&vertex_input);
    }
    if pipeline.has_state(pipeline_state::INPUT_ASSEMBLY) && !mesh_shaded(pipeline) {
        info = info.input_assembly_state(&input_assembly);
    }
    if pipeline.has_state(pipeline_state::VIEWPORT) {
        info = info.viewport_state(&viewport);
    }
    if pipeline.has_state(pipeline_state::RASTERIZATION) {
        info = info.rasterization_state(&rasterization);
    }
    if pipeline.has_state(pipeline_state::MULTISAMPLE) {
        info = info.multisample_state(&multisample);
    }
    if pipeline.has_state(pipeline_state::DEPTH_STENCIL) {
        info = info.depth_stencil_state(&depth_stencil);
    }
    if pipeline.has_state(pipeline_state::COLOR_BLEND) {
        info = info.color_blend_state(&color_blend);
    }
    if pipeline.has_state(pipeline_state::DYNAMIC) {
        info = info.dynamic_state(&dynamic);
    }
    if let Some(tessellation) = tessellation.as_ref() {
        info = info.tessellation_state(tessellation);
    }
    if pipeline.has_state(pipeline_state::RENDERING) {
        info = info.push_next(&mut rendering_info);
    }
    if !library_handles.is_empty() {
        library_chain = library_chain.libraries(&library_handles);
        info = info.push_next(&mut library_chain);
    }
    if pipeline.library_flags != 0 {
        info = info.push_next(&mut library_flags);
    }
    if let Some(rate) = fragment_shading_rate.as_mut() {
        info = info.push_next(rate);
    }
    let discard_tables: Vec<vk::Rect2D> = pipeline
        .discard_rectangles
        .as_ref()
        .map(|discard| {
            discard
                .rectangles
                .iter()
                .map(|rectangle| vk::Rect2D {
                    offset: vk::Offset2D {
                        x: rectangle.offset[0],
                        y: rectangle.offset[1],
                    },
                    extent: vk::Extent2D {
                        width: rectangle.extent[0],
                        height: rectangle.extent[1],
                    },
                })
                .collect()
        })
        .unwrap_or_default();
    let mut discard_rectangles = pipeline.discard_rectangles.as_ref().map(|discard| {
        vk::PipelineDiscardRectangleStateCreateInfoEXT::default()
            .discard_rectangle_mode(vk::DiscardRectangleModeEXT::from_raw(discard.mode as i32))
            .discard_rectangles(&discard_tables)
    });
    if let Some(discard) = discard_rectangles.as_mut() {
        info = info.push_next(discard);
    }
    let pipelines = unsafe {
        target.device.create_graphics_pipelines(
            target.pipeline_cache,
            std::slice::from_ref(&info),
            None,
        )
    }
    .map_err(|(_, source)| Error::Vulkan {
        call: "vkCreateGraphicsPipelines",
        source,
    })?;
    Ok(pipelines[0])
}

fn compile_ray_tracing(
    tables: &PipelineTables,
    linked: &std::collections::BTreeMap<ObjectId, vk::Pipeline>,
    target: &CompileTarget,
    id: ObjectId,
    pipeline: &lampas_model::vulkan::RayTracingPipeline,
) -> Result<vk::Pipeline, Error> {
    if pipeline.stages.is_empty() && pipeline.libraries.is_empty() {
        return Err(Error::MissingShaderStages(id));
    }
    let entry_points: Vec<CString> = pipeline
        .stages
        .iter()
        .map(|stage| c_string(&stage.entry_point))
        .collect::<Result<_, Error>>()?;
    let specializations: Vec<SpecializationBuild> = pipeline
        .stages
        .iter()
        .map(SpecializationBuild::from)
        .collect();
    let specialization_infos: Vec<Option<vk::SpecializationInfo<'_>>> = specializations
        .iter()
        .map(SpecializationBuild::info)
        .collect();
    let stages: Vec<vk::PipelineShaderStageCreateInfo> = pipeline
        .stages
        .iter()
        .zip(entry_points.iter())
        .zip(specialization_infos.iter())
        .map(|((stage, entry), specialization)| {
            let module = tables
                .shaders
                .get(&stage.module)
                .copied()
                .ok_or(Error::MissingObject(stage.module.raw()))?;
            let mut info = vk::PipelineShaderStageCreateInfo::default()
                .stage(raw_stage_flags(stage.stage))
                .module(module)
                .name(entry.as_c_str());
            if let Some(specialization) = specialization.as_ref() {
                info = info.specialization_info(specialization);
            }
            Ok(info)
        })
        .collect::<Result<_, Error>>()?;
    let groups: Vec<vk::RayTracingShaderGroupCreateInfoKHR> = pipeline
        .groups
        .iter()
        .map(|group| {
            vk::RayTracingShaderGroupCreateInfoKHR::default()
                .ty(vk::RayTracingShaderGroupTypeKHR::from_raw(
                    group.kind as i32,
                ))
                .general_shader(group.general)
                .closest_hit_shader(group.closest_hit)
                .any_hit_shader(group.any_hit)
                .intersection_shader(group.intersection)
        })
        .collect();
    let dynamic_states: Vec<vk::DynamicState> = pipeline
        .dynamic_states
        .iter()
        .map(|state| vk::DynamicState::from_raw(*state as i32))
        .collect();
    let mut dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
    let library_handles = pipeline
        .libraries
        .iter()
        .map(|library| {
            linked
                .get(library)
                .copied()
                .ok_or(Error::MissingObject(library.raw()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut library_chain = vk::PipelineLibraryCreateInfoKHR::default();
    let layout = tables
        .pipeline_layouts
        .get(&pipeline.layout)
        .copied()
        .ok_or(Error::MissingObject(pipeline.layout.raw()))?;
    let mut info = vk::RayTracingPipelineCreateInfoKHR::default()
        .flags(replay_pipeline_flags(pipeline.flags))
        .stages(&stages)
        .groups(&groups)
        .max_pipeline_ray_recursion_depth(pipeline.max_recursion_depth)
        .layout(layout);
    let mut chain: *const std::ffi::c_void = std::ptr::null();
    if !dynamic_states.is_empty() {
        dynamic.p_next = chain;
        chain = (&dynamic as *const vk::PipelineDynamicStateCreateInfo<'_>).cast();
    }
    if !library_handles.is_empty() {
        library_chain = library_chain.libraries(&library_handles);
        library_chain.p_next = chain;
        chain = (&library_chain as *const vk::PipelineLibraryCreateInfoKHR<'_>).cast();
    }
    info.p_next = chain;
    let pipelines = unsafe {
        target.ray_tracing.create_ray_tracing_pipelines(
            vk::DeferredOperationKHR::null(),
            target.pipeline_cache,
            std::slice::from_ref(&info),
            None,
        )
    }
    .map_err(|(_, source)| Error::Vulkan {
        call: "vkCreateRayTracingPipelinesKHR",
        source,
    })?;
    Ok(pipelines[0])
}

fn compile_compute(
    tables: &PipelineTables,
    target: &CompileTarget,
    pipeline: &lampas_model::vulkan::ComputePipeline,
) -> Result<vk::Pipeline, Error> {
    let module = tables
        .shaders
        .get(&pipeline.stage.module)
        .copied()
        .ok_or(Error::MissingObject(pipeline.stage.module.raw()))?;
    let layout = tables
        .pipeline_layouts
        .get(&pipeline.layout)
        .copied()
        .ok_or(Error::MissingObject(pipeline.layout.raw()))?;
    let entry = c_string(&pipeline.stage.entry_point)?;
    let specialization = SpecializationBuild::from(&pipeline.stage);
    let specialization_info = specialization.info();
    let mut info = vk::ComputePipelineCreateInfo::default()
        .flags(replay_pipeline_flags(pipeline.flags))
        .stage(
            vk::PipelineShaderStageCreateInfo::default()
                .stage(raw_stage_flags(pipeline.stage.stage))
                .module(module)
                .name(entry.as_c_str()),
        )
        .layout(layout);
    if let Some(specialization) = specialization_info.as_ref() {
        info = info.stage(info.stage.specialization_info(specialization));
    }
    let pipelines = unsafe {
        target.device.create_compute_pipelines(
            target.pipeline_cache,
            std::slice::from_ref(&info),
            None,
        )
    }
    .map_err(|(_, source)| Error::Vulkan {
        call: "vkCreateComputePipelines",
        source,
    })?;
    Ok(pipelines[0])
}

struct SpecializationBuild {
    entries: Vec<vk::SpecializationMapEntry>,
    data: Vec<u8>,
}

impl SpecializationBuild {
    fn from(stage: &PipelineStage) -> Self {
        Self {
            entries: stage
                .specialization
                .constants
                .iter()
                .map(|constant| vk::SpecializationMapEntry {
                    constant_id: constant.id,
                    offset: constant.offset,
                    size: constant.size as usize,
                })
                .collect(),
            data: stage.specialization.data.clone(),
        }
    }

    fn info(&self) -> Option<vk::SpecializationInfo<'_>> {
        if self.entries.is_empty() {
            return None;
        }
        Some(
            vk::SpecializationInfo::default()
                .map_entries(&self.entries)
                .data(&self.data),
        )
    }
}

const DYNAMIC_VIEWPORT_WITH_COUNT: u32 = 1_000_267_003;
const DYNAMIC_SCISSOR_WITH_COUNT: u32 = 1_000_267_004;

fn tessellated(pipeline: &GraphicsPipeline) -> bool {
    let tessellation =
        vk::ShaderStageFlags::TESSELLATION_CONTROL | vk::ShaderStageFlags::TESSELLATION_EVALUATION;
    pipeline
        .stages
        .iter()
        .any(|stage| tessellation.as_raw() & stage.stage != 0)
}

fn mesh_shaded(pipeline: &GraphicsPipeline) -> bool {
    let mesh = vk::ShaderStageFlags::TASK_EXT.as_raw() | vk::ShaderStageFlags::MESH_EXT.as_raw();
    pipeline.stages.iter().any(|stage| mesh & stage.stage != 0)
}

fn stencil_state(state: &StencilOpState) -> vk::StencilOpState {
    vk::StencilOpState::default()
        .fail_op(vk::StencilOp::from_raw(state.fail_op as i32))
        .pass_op(vk::StencilOp::from_raw(state.pass_op as i32))
        .depth_fail_op(vk::StencilOp::from_raw(state.depth_fail_op as i32))
        .compare_op(vk::CompareOp::from_raw(state.compare_op as i32))
        .compare_mask(state.compare_mask)
        .write_mask(state.write_mask)
        .reference(state.reference)
}
