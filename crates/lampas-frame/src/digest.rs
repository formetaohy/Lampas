use std::collections::{BTreeMap, BTreeSet};

use lampas_core::{ObjectId, ObjectKind};
use lampas_model::vulkan::{Content, ContentStage, Object};
use xxhash_rust::xxh3::xxh3_64;

use crate::capture::Capture;
use crate::frame::{DrawCall, EventAttachment, EventKind, Frame, ResourceEdge};

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct ResourceKey {
    kind: ObjectKind,
    name: String,
    occurrence: u32,
    presented: bool,
}

impl ResourceKey {
    pub fn label(&self) -> String {
        if self.presented {
            return format!("{} (presented this frame)", self.kind.name());
        }
        if self.name.is_empty() {
            format!("{}#{}", self.kind.name(), self.occurrence)
        } else {
            format!("{}:\"{}\"#{}", self.kind.name(), self.name, self.occurrence)
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Catalog {
    keys: BTreeMap<ObjectId, ResourceKey>,
}

impl Catalog {
    fn for_frame(capture: &Capture, presented: Option<ObjectId>) -> Self {
        Self::build(capture, presented)
    }

    fn build(capture: &Capture, presented: Option<ObjectId>) -> Self {
        let mut keys = BTreeMap::new();
        let mut occurrences: BTreeMap<(ObjectKind, String), u32> = BTreeMap::new();
        for entry in capture.objects.iter() {
            if Some(entry.id) == presented {
                continue;
            }
            let kind = entry.object.kind();
            let occurrence = occurrences.entry((kind, entry.name.clone())).or_insert(0);
            keys.insert(
                entry.id,
                ResourceKey {
                    kind,
                    name: entry.name.clone(),
                    occurrence: *occurrence,
                    presented: false,
                },
            );
            *occurrence = occurrence.saturating_add(1);
        }
        if let Some(presented) = presented
            && let Some(entry) = capture.objects.get(presented)
        {
            keys.insert(
                presented,
                ResourceKey {
                    kind: entry.object.kind(),
                    name: String::new(),
                    occurrence: 0,
                    presented: true,
                },
            );
        }
        Self { keys }
    }

    pub fn key(&self, id: ObjectId) -> Option<&ResourceKey> {
        self.keys.get(&id)
    }

    pub fn label(&self, id: ObjectId) -> String {
        if id.is_none() {
            return "none".to_owned();
        }
        match self.keys.get(&id) {
            Some(key) => key.label(),
            None => format!("unknown#{}", id.raw()),
        }
    }

    fn canonical(&self, text: &str) -> String {
        let text = rewrite_ids(text, |raw| self.label(ObjectId::from_raw(raw)));
        rewrite_hashes(&text, |raw| {
            let id = ObjectId::from_raw(raw);
            self.keys.get(&id).map(|_| self.label(id))
        })
    }
}

fn rewrite_hashes(text: &str, replace: impl Fn(u32) -> Option<String>) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'#' && index + 1 < bytes.len() && bytes[index + 1].is_ascii_digit() {
            let start = index + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if let Ok(raw) = text[start..end].parse::<u32>()
                && let Some(replacement) = replace(raw)
            {
                out.push_str(&replacement);
                index = end;
                continue;
            }
        }
        let character = text[index..]
            .chars()
            .next()
            .expect("lampas text keeps a character at every boundary");
        out.push(character);
        index += character.len_utf8();
    }
    out
}

fn rewrite_ids(text: &str, mut replace: impl FnMut(u32) -> String) -> String {
    const PREFIX: &str = "ObjectId(";
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index..].starts_with(PREFIX.as_bytes()) {
            let start = index + PREFIX.len();
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start
                && end < bytes.len()
                && bytes[end] == b')'
                && let Ok(raw) = text[start..end].parse::<u32>()
            {
                out.push_str(&replace(raw));
                index = end + 1;
                continue;
            }
        }
        let character = text[index..]
            .chars()
            .next()
            .expect("lampas text keeps a character at every boundary");
        out.push(character);
        index += character.len_utf8();
    }
    out
}

fn strip_timing(label: &str) -> &str {
    let Some(index) = label.rfind(" at ") else {
        return label;
    };
    let Some(number) = label[index + 4..].strip_suffix(" ns") else {
        return label;
    };
    if number.parse::<f64>().is_ok() {
        &label[..index]
    } else {
        label
    }
}

#[derive(Clone, Debug)]
pub struct ContentSegment {
    pub slot: ContentSlot,
    pub bytes: u64,
    pub hash: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum ContentSlot {
    Buffer,
    Image {
        aspect: lampas_image::ImageAspect,
        mip_level: u32,
        array_layer: u32,
        sample: u32,
    },
    Memory {
        offset: u64,
    },
}

impl ContentSlot {
    pub fn label(&self) -> String {
        match self {
            Self::Buffer => "buffer".to_owned(),
            Self::Image {
                aspect,
                mip_level,
                array_layer,
                sample,
            } => format!(
                "{} mip={mip_level} layer={array_layer} sample={sample}",
                aspect.name()
            ),
            Self::Memory { offset } => format!("memory offset={offset}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContentDigest {
    pub stage: ContentStage,
    pub segments: Vec<ContentSegment>,
}

#[derive(Clone, Debug)]
pub struct EventDigest {
    pub id: u32,
    pub label: String,
    pub fields: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct ResourceDigest {
    pub id: ObjectId,
    pub key: ResourceKey,
    pub fields: Vec<(String, String)>,
    pub content: Vec<ContentDigest>,
}

#[derive(Clone, Debug)]
pub struct FrameDigest {
    pub frame: u32,
    pub catalog: Catalog,
    pub events: Vec<EventDigest>,
    pub resources: Vec<ResourceDigest>,
    pub operations: usize,
}

struct Builder<'a> {
    capture: &'a Capture,
    frame: u32,
    catalog: Catalog,
    operation_index: BTreeMap<u64, usize>,
    states: BTreeMap<usize, String>,
    referenced: BTreeSet<ObjectId>,
}

impl FrameDigest {
    pub fn build(capture: &Capture, frame: &Frame) -> Self {
        let mut operation_index = BTreeMap::new();
        for (index, operation) in capture.frame_ops_for(frame.frame).enumerate() {
            operation_index.insert(operation.sequence(), index);
        }
        let mut builder = Builder {
            capture,
            frame: frame.frame,
            catalog: Catalog::for_frame(capture, capture.presented_image(frame.frame)),
            operation_index,
            states: BTreeMap::new(),
            referenced: BTreeSet::new(),
        };
        let events = frame
            .events
            .iter()
            .map(|event| builder.event(event))
            .collect();
        let resources = {
            let ids: Vec<ObjectId> = builder.catalog.keys.keys().copied().collect();
            ids.into_iter().map(|id| builder.resource(id)).collect()
        };
        Self {
            frame: frame.frame,
            catalog: builder.catalog,
            events,
            resources,
            operations: builder.operation_index.len(),
        }
    }
}

impl Builder<'_> {
    fn reproducible_label(&self, event: &crate::frame::Event) -> String {
        match event.kind {
            EventKind::Acquire | EventKind::Present => {
                let resources = event
                    .edges
                    .iter()
                    .map(|edge| self.catalog.label(edge.resource))
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{} {resources}", event.kind.name())
            }
            EventKind::Query => self.catalog.canonical(strip_timing(&event.label)),
            _ => self.catalog.canonical(&event.label),
        }
    }
    fn event(&mut self, event: &crate::frame::Event) -> EventDigest {
        self.referenced.extend(event.targets.iter().copied());
        if let Some(depth) = event.depth_target {
            self.referenced.insert(depth);
        }
        for edge in &event.edges {
            self.referenced.insert(edge.resource);
        }
        for point in &event.syncs {
            self.referenced.insert(point.resource);
        }
        for attachment in &event.attachments {
            self.referenced.insert(attachment.image);
            self.referenced.insert(attachment.view);
        }
        if let Some(pipeline) = event.pipeline {
            self.referenced.insert(pipeline);
        }
        let mut fields = BTreeMap::new();
        let mut insert = |name: &str, value: String| {
            fields.insert(name.to_owned(), value);
        };
        insert("kind", event.kind.name().to_owned());
        insert("depth", event.depth.to_string());
        insert("queue", event.queue.to_string());
        insert(
            "operation",
            self.operation_index
                .get(&event.submission)
                .map(usize::to_string)
                .unwrap_or_else(|| "none".to_owned()),
        );
        insert("label", self.reproducible_label(event));
        insert("renderArea", format!("{:?}", event.render_area));
        insert("viewMask", event.view_mask.to_string());
        insert("layerCount", event.layer_count.to_string());
        insert("inSecondary", event.in_secondary.to_string());
        insert("commandEnd", event.command_end.to_string());
        insert(
            "pipeline",
            event
                .pipeline
                .map(|pipeline| self.catalog.label(pipeline))
                .unwrap_or_else(|| "none".to_owned()),
        );
        insert(
            "targets",
            event
                .targets
                .iter()
                .map(|target| self.catalog.label(*target))
                .collect::<Vec<_>>()
                .join(","),
        );
        insert(
            "depthTarget",
            event
                .depth_target
                .map(|target| self.catalog.label(target))
                .unwrap_or_else(|| "none".to_owned()),
        );
        if let Some(draw) = event.draw.as_ref() {
            insert("draw", self.draw(draw));
        }
        for (index, attachment) in event.attachments.iter().enumerate() {
            insert(
                &format!("attachments[{index}]"),
                self.attachment(attachment),
            );
        }
        for (index, edge) in event.edges.iter().enumerate() {
            insert(&format!("edges[{index}]"), self.edge(edge));
        }
        for (index, point) in event.syncs.iter().enumerate() {
            insert(&format!("syncs[{index}]"), self.sync(point));
        }
        let descriptors = event.descriptors(self.capture);
        for binding in &descriptors {
            if let Some(resource) = binding.resource {
                self.referenced.insert(resource);
            }
            if let Some(secondary) = binding.secondary {
                self.referenced.insert(secondary);
            }
        }
        for (index, binding) in descriptors.iter().enumerate() {
            let resource = binding
                .resource
                .map(|resource| self.catalog.label(resource))
                .unwrap_or_else(|| "none".to_owned());
            let secondary = binding
                .secondary
                .map(|secondary| self.catalog.label(secondary))
                .unwrap_or_else(|| "none".to_owned());
            insert(
                &format!("descriptors[{index}]"),
                format!(
                    "slot={} binding={} array={} resource={resource} secondary={secondary} offset={} size={:?}",
                    binding.slot,
                    binding.binding,
                    binding.array_index,
                    binding.offset,
                    binding.size
                ),
            );
        }
        if let Some(query) = &event.query {
            insert(
                "query",
                format!(
                    "pool={} query={} kind={:?} phase={:?}",
                    self.catalog.label(query.pool),
                    query.query,
                    query.kind,
                    query.phase
                ),
            );
        }
        if let Some(state) = &event.state {
            let pointer = std::sync::Arc::as_ptr(state) as *const () as usize;
            if !self.states.contains_key(&pointer) {
                let text = self.catalog.canonical(&format!("{state:#?}"));
                self.states.insert(pointer, text);
            }
            if let Some(text) = self.states.get(&pointer) {
                insert("state", text.clone());
            }
        }
        EventDigest {
            id: event.id.raw(),
            label: event.label.clone(),
            fields: fields.into_iter().collect(),
        }
    }

    fn draw(&self, draw: &DrawCall) -> String {
        match draw {
            DrawCall::Vertices {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => format!(
                "vertices(vertexCount={vertex_count} instanceCount={instance_count} firstVertex={first_vertex} firstInstance={first_instance})"
            ),
            DrawCall::Indexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => format!(
                "indexed(indexCount={index_count} instanceCount={instance_count} firstIndex={first_index} vertexOffset={vertex_offset} firstInstance={first_instance})"
            ),
            DrawCall::Indirect {
                buffer,
                offset,
                draw_count,
                stride,
                indexed,
            } => format!(
                "indirect(buffer={} offset={offset} drawCount={draw_count} stride={stride} indexed={indexed})",
                self.catalog.label(*buffer)
            ),
            DrawCall::IndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                indexed,
            } => format!(
                "indirectCount(buffer={} offset={offset} countBuffer={} countOffset={count_offset} maxDrawCount={max_draw_count} stride={stride} indexed={indexed})",
                self.catalog.label(*buffer),
                self.catalog.label(*count_buffer)
            ),
            DrawCall::Multi {
                segments,
                instances,
                first_instance,
                indexed,
            } => format!(
                "multi(draws={} instances={instances} firstInstance={first_instance} indexed={indexed} segments={})",
                segments.len(),
                segments
                    .iter()
                    .map(|segment| format!(
                        "{}:{}:{}",
                        segment.first, segment.count, segment.vertex_offset
                    ))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
            DrawCall::MeshTasks { group_count } => {
                format!("meshTasks(groups={group_count:?})")
            }
            DrawCall::MeshTasksNv {
                task_count,
                first_task,
            } => format!("meshTasksNv(tasks={task_count} firstTask={first_task})"),
            DrawCall::MeshTasksIndirect {
                buffer,
                offset,
                draw_count,
                stride,
            } => format!(
                "meshTasksIndirect(buffer={} offset={offset} drawCount={draw_count} stride={stride})",
                self.catalog.label(*buffer)
            ),
            DrawCall::MeshTasksIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            } => format!(
                "meshTasksIndirectCount(buffer={} offset={offset} countBuffer={} countOffset={count_offset} maxDrawCount={max_draw_count} stride={stride})",
                self.catalog.label(*buffer),
                self.catalog.label(*count_buffer)
            ),
        }
    }

    fn attachment(&self, attachment: &EventAttachment) -> String {
        format!(
            "index={} color={:?} view={} image={} resolve={} resolveMode={:?} format={:?} usage={} layout={} initial={} final={} load={} store={} stencilLoad={} stencilStore={} clear={:?}",
            attachment.index,
            attachment.color_index,
            self.catalog.label(attachment.view),
            self.catalog.label(attachment.image),
            attachment
                .resolve
                .map(|resolve| self.catalog.label(resolve))
                .unwrap_or_else(|| "none".to_owned()),
            attachment.resolve_mode,
            attachment.format,
            attachment.usage.name(),
            attachment.layout,
            attachment.initial_layout,
            attachment.final_layout,
            attachment.load_op,
            attachment.store_op,
            attachment.stencil_load_op,
            attachment.stencil_store_op,
            attachment.clear
        )
    }

    fn edge(&self, edge: &ResourceEdge) -> String {
        format!(
            "resource={} access={} span={}",
            self.catalog.label(edge.resource),
            edge.access.name(),
            edge.span.describe()
        )
    }

    fn sync(&self, point: &crate::frame::SyncPoint) -> String {
        let transition = match point.transition {
            Some(transition) => format!("{}>{}", transition.previous, transition.next),
            None => "none".to_owned(),
        };
        format!(
            "resource={} span={} transition={transition}",
            self.catalog.label(point.resource),
            point.span.describe()
        )
    }

    fn resource(&mut self, id: ObjectId) -> ResourceDigest {
        let mut fields = BTreeMap::new();
        let Some(entry) = self.capture.objects.get(id) else {
            return ResourceDigest {
                id,
                key: self.catalog.key(id).cloned().unwrap_or(ResourceKey {
                    kind: ObjectKind::Buffer,
                    name: String::new(),
                    occurrence: 0,
                    presented: false,
                }),
                fields: vec![("missing".to_owned(), "true".to_owned())],
                content: Vec::new(),
            };
        };
        fields.insert("kind".to_owned(), entry.object.kind().name().to_owned());
        fields.insert("name".to_owned(), entry.name.clone());
        fields.insert("destroyed".to_owned(), entry.destroyed.to_string());
        match &entry.object {
            Object::Shader(shader) => {
                let mut bytes = Vec::with_capacity(shader.code.len() * 4);
                for word in &shader.code {
                    bytes.extend_from_slice(&word.to_le_bytes());
                }
                fields.insert("code.words".to_owned(), shader.code.len().to_string());
                fields.insert("code.hash".to_owned(), format!("{:016x}", xxh3_64(&bytes)));
            }
            Object::ShaderObject(shader) => {
                fields.insert("code.bytes".to_owned(), shader.code.len().to_string());
                fields.insert(
                    "code.hash".to_owned(),
                    format!("{:016x}", xxh3_64(&shader.code)),
                );
                let mut rest = shader.clone();
                rest.code.clear();
                fields.insert(
                    "object".to_owned(),
                    self.catalog.canonical(&format!("{rest:#?}")),
                );
            }
            object => {
                fields.insert(
                    "object".to_owned(),
                    self.catalog.canonical(&format!("{object:#?}")),
                );
            }
        }
        let layouts = if self.referenced.contains(&id) {
            self.capture.image_layouts(id)
        } else {
            &[]
        };
        if !layouts.is_empty() {
            fields.insert(
                "layouts".to_owned(),
                layouts
                    .iter()
                    .map(|range| format!("{range:?}"))
                    .collect::<Vec<_>>()
                    .join(";"),
            );
        }
        if let Some(linear) = self
            .capture
            .linear_image(id)
            .filter(|_| self.referenced.contains(&id))
        {
            fields.insert(
                "linear".to_owned(),
                self.catalog.canonical(&format!("{linear:?}")),
            );
        }
        let content = self.content(id);
        ResourceDigest {
            id,
            key: self
                .catalog
                .key(id)
                .cloned()
                .expect("lampas catalog covers every captured object"),
            fields: fields.into_iter().collect(),
            content,
        }
    }

    fn content(&self, id: ObjectId) -> Vec<ContentDigest> {
        let Some(content) = self.capture.resource_content(self.frame, id) else {
            return Vec::new();
        };
        let mut digests = Vec::new();
        for (stage, snapshot) in [
            (ContentStage::Start, content.start.as_ref()),
            (ContentStage::End, content.end.as_ref()),
        ] {
            let Some(snapshot) = snapshot else {
                continue;
            };
            let mut segments = Vec::new();
            match &snapshot.content {
                Content::Buffer { data, .. } => segments.push(ContentSegment {
                    slot: ContentSlot::Buffer,
                    bytes: data.len() as u64,
                    hash: xxh3_64(data),
                }),
                Content::Image { layers, .. } => {
                    for layer in layers {
                        segments.push(ContentSegment {
                            slot: ContentSlot::Image {
                                aspect: layer.aspect,
                                mip_level: layer.mip_level,
                                array_layer: layer.array_layer,
                                sample: layer.sample,
                            },
                            bytes: layer.data.len() as u64,
                            hash: xxh3_64(&layer.data),
                        });
                    }
                }
                Content::Memory { ranges, .. } => {
                    for range in ranges {
                        segments.push(ContentSegment {
                            slot: ContentSlot::Memory {
                                offset: range.offset,
                            },
                            bytes: range.data.len() as u64,
                            hash: xxh3_64(&range.data),
                        });
                    }
                }
            }
            digests.push(ContentDigest { stage, segments });
        }
        digests
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Limits {
    pub divergences: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self { divergences: 16 }
    }
}

#[derive(Clone, Debug)]
pub struct FieldDifference {
    pub field: String,
    pub left: String,
    pub right: String,
}

#[derive(Clone, Debug)]
pub struct EventDivergence {
    pub index: usize,
    pub left: String,
    pub right: String,
    pub fields: Vec<FieldDifference>,
}

#[derive(Clone, Debug)]
pub struct ResourceDivergence {
    pub key: String,
    pub fields: Vec<FieldDifference>,
}

#[derive(Clone, Debug)]
pub struct ContentDivergence {
    pub key: String,
    pub stage: &'static str,
    pub slot: Option<String>,
    pub left: String,
    pub right: String,
    pub first_difference: Option<(u64, u8, u8)>,
}

#[derive(Clone, Debug, Default)]
pub struct Difference {
    pub identical: bool,
    pub left_frame: u32,
    pub right_frame: u32,
    pub events: (usize, usize),
    pub resources: (usize, usize),
    pub operations: (usize, usize),
    pub structure: Vec<String>,
    pub first_event: Option<EventDivergence>,
    pub event_count: usize,
    pub resource_divergences: Vec<ResourceDivergence>,
    pub resource_count: usize,
    pub content_divergences: Vec<ContentDivergence>,
    pub content_count: usize,
    pub only_left: Vec<String>,
    pub only_right: Vec<String>,
}

pub fn compare(
    left: &FrameDigest,
    right: &FrameDigest,
    left_capture: &Capture,
    right_capture: &Capture,
    limits: Limits,
) -> Difference {
    let mut difference = Difference {
        left_frame: left.frame,
        right_frame: right.frame,
        events: (left.events.len(), right.events.len()),
        resources: (left.resources.len(), right.resources.len()),
        operations: (left.operations, right.operations),
        ..Difference::default()
    };
    if left.events.len() != right.events.len() {
        difference.structure.push(format!(
            "events left={} right={}",
            left.events.len(),
            right.events.len()
        ));
    }
    if left.operations != right.operations {
        difference.structure.push(format!(
            "operations left={} right={}",
            left.operations, right.operations
        ));
    }
    for (index, (left_event, right_event)) in
        left.events.iter().zip(right.events.iter()).enumerate()
    {
        let fields = field_differences(&left_event.fields, &right_event.fields);
        if fields.is_empty() {
            continue;
        }
        difference.event_count += 1;
        if difference.first_event.is_none() {
            difference.first_event = Some(EventDivergence {
                index,
                left: left_event.label.clone(),
                right: right_event.label.clone(),
                fields: fields.into_iter().take(limits.divergences).collect(),
            });
        }
    }
    let left_resources: BTreeMap<String, &ResourceDigest> = left
        .resources
        .iter()
        .map(|resource| (resource.key.label(), resource))
        .collect();
    let right_resources: BTreeMap<String, &ResourceDigest> = right
        .resources
        .iter()
        .map(|resource| (resource.key.label(), resource))
        .collect();
    for (label, left_resource) in &left_resources {
        let Some(right_resource) = right_resources.get(label) else {
            difference.only_left.push(label.clone());
            continue;
        };
        let fields = field_differences(&left_resource.fields, &right_resource.fields);
        if !fields.is_empty() {
            difference.resource_count += 1;
            if difference.resource_divergences.len() < limits.divergences {
                difference.resource_divergences.push(ResourceDivergence {
                    key: label.clone(),
                    fields: fields.into_iter().take(limits.divergences).collect(),
                });
            }
        }
        for stage in [ContentStage::Start, ContentStage::End] {
            let left_stage = left_resource
                .content
                .iter()
                .find(|content| content.stage == stage);
            let right_stage = right_resource
                .content
                .iter()
                .find(|content| content.stage == stage);
            let (Some(left_stage), Some(right_stage)) = (left_stage, right_stage) else {
                if left_stage.is_some() != right_stage.is_some() {
                    difference.content_count += 1;
                    difference.content_divergences.push(ContentDivergence {
                        key: label.clone(),
                        stage: stage.name(),
                        slot: None,
                        left: left_stage
                            .map(|content| content.segments.len().to_string())
                            .unwrap_or_else(|| "absent".to_owned()),
                        right: right_stage
                            .map(|content| content.segments.len().to_string())
                            .unwrap_or_else(|| "absent".to_owned()),
                        first_difference: None,
                    });
                }
                continue;
            };
            for left_segment in &left_stage.segments {
                let Some(right_segment) = right_stage
                    .segments
                    .iter()
                    .find(|segment| segment.slot == left_segment.slot)
                else {
                    difference.content_count += 1;
                    difference.content_divergences.push(ContentDivergence {
                        key: label.clone(),
                        stage: stage.name(),
                        slot: Some(left_segment.slot.label()),
                        left: format!("{:016x}", left_segment.hash),
                        right: "missing".to_owned(),
                        first_difference: None,
                    });
                    continue;
                };
                if left_segment.hash == right_segment.hash {
                    continue;
                }
                difference.content_count += 1;
                let first = first_byte_difference(
                    left_capture,
                    left_resource.id,
                    left.frame,
                    right_capture,
                    right_resource.id,
                    right.frame,
                    stage,
                    left_segment.slot,
                );
                difference.content_divergences.push(ContentDivergence {
                    key: label.clone(),
                    stage: stage.name(),
                    slot: Some(left_segment.slot.label()),
                    left: format!("{:016x}", left_segment.hash),
                    right: format!("{:016x}", right_segment.hash),
                    first_difference: first,
                });
            }
            for right_segment in &right_stage.segments {
                if left_stage
                    .segments
                    .iter()
                    .any(|segment| segment.slot == right_segment.slot)
                {
                    continue;
                }
                difference.content_count += 1;
                difference.content_divergences.push(ContentDivergence {
                    key: label.clone(),
                    stage: stage.name(),
                    slot: Some(right_segment.slot.label()),
                    left: "missing".to_owned(),
                    right: format!("{:016x}", right_segment.hash),
                    first_difference: None,
                });
            }
        }
    }
    for label in right_resources.keys() {
        if !left_resources.contains_key(label) {
            difference.only_right.push(label.clone());
        }
    }
    difference.identical = difference.structure.is_empty()
        && difference.event_count == 0
        && difference.resource_count == 0
        && difference.content_count == 0
        && difference.only_left.is_empty()
        && difference.only_right.is_empty();
    difference
}

fn field_differences(
    left: &[(String, String)],
    right: &[(String, String)],
) -> Vec<FieldDifference> {
    let left: BTreeMap<&str, &str> = left
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    let right: BTreeMap<&str, &str> = right
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    let mut fields: BTreeMap<&str, Option<&str>> = BTreeMap::new();
    for name in left.keys() {
        if right.get(name) != left.get(name) {
            fields.insert(name, left.get(name).copied());
        }
    }
    for name in right.keys() {
        if !left.contains_key(name) {
            fields.insert(name, None);
        }
    }
    fields
        .into_iter()
        .map(|(field, left_value)| {
            let left = left_value.unwrap_or("<absent>");
            let right = right.get(field).copied().unwrap_or("<absent>");
            let (left, right) = first_line(left, right);
            FieldDifference {
                field: field.to_owned(),
                left,
                right,
            }
        })
        .collect()
}

fn first_line<'a>(left: &'a str, right: &'a str) -> (String, String) {
    if left.contains('\n') || right.contains('\n') {
        let mut left_lines = left.lines();
        let mut right_lines = right.lines();
        loop {
            match (left_lines.next(), right_lines.next()) {
                (Some(left), Some(right)) if left == right => continue,
                (Some(left), Some(right)) => {
                    return (format!("line {left:?}"), format!("line {right:?}"));
                }
                (Some(left), None) => return (format!("line {left:?}"), "<absent>".to_owned()),
                (None, Some(right)) => return ("<absent>".to_owned(), format!("line {right:?}")),
                (None, None) => return (String::new(), String::new()),
            }
        }
    }
    (left.to_owned(), right.to_owned())
}

#[allow(clippy::too_many_arguments)]
fn first_byte_difference(
    left: &Capture,
    left_id: ObjectId,
    left_frame: u32,
    right: &Capture,
    right_id: ObjectId,
    right_frame: u32,
    stage: ContentStage,
    slot: ContentSlot,
) -> Option<(u64, u8, u8)> {
    let left_bytes = segment_bytes(left, left_id, left_frame, stage, slot)?;
    let right_bytes = segment_bytes(right, right_id, right_frame, stage, slot)?;
    let index = left_bytes
        .iter()
        .zip(right_bytes.iter())
        .position(|(left, right)| left != right)?;
    Some((
        index as u64,
        *left_bytes.get(index)?,
        *right_bytes.get(index)?,
    ))
}

fn segment_bytes(
    capture: &Capture,
    id: ObjectId,
    frame: u32,
    stage: ContentStage,
    slot: ContentSlot,
) -> Option<&[u8]> {
    let snapshot = capture.resource_content(frame, id)?.at(stage)?;
    match (&snapshot.content, slot) {
        (Content::Buffer { data, .. }, ContentSlot::Buffer) => Some(data),
        (
            Content::Image { layers, .. },
            ContentSlot::Image {
                aspect,
                mip_level,
                array_layer,
                sample,
            },
        ) => layers
            .iter()
            .find(|layer| {
                layer.aspect == aspect
                    && layer.mip_level == mip_level
                    && layer.array_layer == array_layer
                    && layer.sample == sample
            })
            .map(|layer| layer.data.as_slice()),
        (Content::Memory { ranges, .. }, ContentSlot::Memory { offset }) => ranges
            .iter()
            .find(|range| range.offset == offset)
            .map(|range| range.data.as_slice()),
        _ => None,
    }
}
