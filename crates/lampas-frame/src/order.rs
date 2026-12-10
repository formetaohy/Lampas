use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_model::vulkan::{Object, Submission, SubresourceRange};

use crate::access;
use crate::capture::{Capture, FrameOp};
use crate::frame::{DeviceEvent, Event, HOST_QUEUE, ResourceEdge, SyncMasks};
use crate::span::ResourceSpan;

const ASPECT_SLOT: [u32; 6] = [1, 2, 4, 16, 32, 64];
const WARNING_LIMIT: usize = 3;
const EXTERNAL: u32 = u32::MAX;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnorderedSpan {
    pub resource: ObjectId,
    pub span: ResourceSpan,
}

impl UnorderedSpan {
    pub fn describe(self) -> String {
        format!("#{}@{}", self.resource.raw(), self.span.describe())
    }
}

#[derive(Clone, Copy, Debug)]
enum Space {
    Buffer {
        size: u64,
    },
    Image {
        mips: u64,
        layers: u64,
        aspects: u32,
    },
    Opaque,
}

impl Space {
    fn len(self) -> u64 {
        match self {
            Self::Buffer { size } => size.max(1),
            Self::Image {
                mips,
                layers,
                aspects,
            } => {
                let slots = u64::from(aspects.count_ones()).max(1);
                mips.max(1).saturating_mul(layers.max(1)) * slots
            }
            Self::Opaque => 1,
        }
    }

    fn image_slots(aspects: u32) -> Vec<(u64, u32)> {
        ASPECT_SLOT
            .iter()
            .enumerate()
            .filter(|(_, bit)| aspects & *bit != 0)
            .map(|(slot, bit)| (slot as u64, *bit))
            .collect()
    }

    fn intervals(self, span: ResourceSpan) -> Vec<(u64, u64)> {
        match (self, span) {
            (
                Self::Buffer { size },
                ResourceSpan::Bytes {
                    offset,
                    size: width,
                },
            ) => {
                let start = offset.min(size);
                let end = offset.saturating_add(width).min(size);
                match start < end {
                    true => vec![(start, end)],
                    false => Vec::new(),
                }
            }
            (
                Self::Image {
                    mips,
                    layers,
                    aspects,
                },
                ResourceSpan::Subresource(range),
            ) => {
                let mips = mips.max(1);
                let layers = layers.max(1);
                let cells = mips * layers;
                let base_mip = u64::from(range.base_mip_level).min(mips - 1);
                let last_mip =
                    (base_mip + u64::from(range.level_count.max(1))).clamp(base_mip + 1, mips);
                let base_layer = u64::from(range.base_array_layer).min(layers - 1);
                let last_layer = (base_layer + u64::from(range.layer_count.max(1)))
                    .clamp(base_layer + 1, layers);
                let slots = Self::image_slots(aspects);
                let effective = match slots.is_empty() {
                    true => vec![(0u64, 1u32)],
                    false => slots,
                };
                let mut intervals = Vec::new();
                for (slot, bit) in effective {
                    if range.aspect & bit == 0 {
                        continue;
                    }
                    for mip in base_mip..last_mip {
                        let start = slot * cells + mip * layers + base_layer;
                        intervals.push((start, start + (last_layer - base_layer)));
                    }
                }
                intervals
            }
            (_, ResourceSpan::Whole) | (Self::Opaque, _) => vec![(0, self.len())],
            (Self::Buffer { .. }, ResourceSpan::Subresource(_)) => vec![(0, self.len())],
            (Self::Image { .. }, ResourceSpan::Bytes { .. }) => vec![(0, self.len())],
        }
    }

    fn spans(self, start: u64, end: u64, out: &mut Vec<ResourceSpan>) {
        match self {
            Self::Buffer { .. } => out.push(ResourceSpan::bytes(start, end - start)),
            Self::Image {
                mips,
                layers,
                aspects,
            } => {
                let mips = mips.max(1);
                let layers = layers.max(1);
                let cells = mips * layers;
                let slots = match Self::image_slots(aspects).is_empty() {
                    true => vec![(0u64, 1u32)],
                    false => Self::image_slots(aspects),
                };
                let mut cursor = start;
                while cursor < end {
                    let slot_index = cursor / cells;
                    let offset = cursor % cells;
                    let mip = offset / layers;
                    let layer = offset % layers;
                    let run = (end - cursor).min(layers - layer).min(cells - offset);
                    let aspect = slots
                        .get(slot_index as usize)
                        .map(|(_, bit)| *bit)
                        .unwrap_or(0);
                    out.push(ResourceSpan::subresource(SubresourceRange {
                        aspect,
                        base_mip_level: u32::try_from(mip).unwrap_or(u32::MAX),
                        level_count: 1,
                        base_array_layer: u32::try_from(layer).unwrap_or(u32::MAX),
                        layer_count: u32::try_from(run).unwrap_or(u32::MAX),
                    }));
                    cursor += run;
                }
            }
            Self::Opaque => out.push(ResourceSpan::Whole),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Access {
    event: u32,
    index: usize,
    queue: u32,
    submission: u64,
    stage: u64,
    reads: u64,
    writes: u64,
    pass: Option<(usize, u32)>,
}

#[derive(Clone, Copy, Debug)]
struct Transfer {
    index: usize,
    queue: u32,
    start: u64,
    end: u64,
    source_family: u32,
    destination_family: u32,
}

#[derive(Clone, Copy, Debug)]
struct TransferPair {
    release: Transfer,
    acquire: Transfer,
}

#[derive(Clone, Debug)]
struct Cell {
    end: u64,
    writers: Vec<Access>,
    readers: Vec<Access>,
    ambiguous: bool,
}

struct Track {
    space: Space,
    cells: BTreeMap<u64, Cell>,
    transfers: Vec<Transfer>,
    pairs: Vec<TransferPair>,
}

#[derive(Clone, Copy, Debug)]
struct Conflict {
    resource: ObjectId,
    earlier: Access,
    later: Access,
    start: u64,
    end: u64,
    kind: ConflictKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConflictKind {
    SameQueue,
    CrossQueue,
    Host,
}

#[derive(Clone, Copy, Debug)]
struct EventSignal {
    set_index: usize,
    set_submission: u64,
    set_scope: u64,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    index: usize,
    submission: u64,
    masks: SyncMasks,
    resource: ObjectId,
    spans_start: u64,
    spans_end: u64,
    pass: Option<(usize, u32)>,
    event: Option<EventSignal>,
}

impl Link {
    fn covers(&self, resource: ObjectId, start: u64, end: u64) -> bool {
        if self.resource.is_none() {
            return true;
        }
        if self.resource != resource {
            return false;
        }
        self.spans_start <= start && end <= self.spans_end
    }

    fn scoped(&self, previous: Access, current: Access) -> bool {
        let Some(pass) = self.pass else {
            return true;
        };
        previous.pass == Some(pass) && current.pass == Some(pass)
    }
}

fn pass_attribution(events: &[Event], index: usize) -> Option<(usize, u32)> {
    let event = events.get(index)?;
    if let Some(pass) = event.pass {
        return Some(pass);
    }
    match event.kind == crate::frame::EventKind::Pass && event.render_pass.is_none() {
        true => Some((index, 0)),
        false => None,
    }
}

fn device_host_touched(events: &[Event], object: ObjectId) -> bool {
    events.iter().any(|event| {
        matches!(
            &event.device_event,
            Some(DeviceEvent::Host { event: host }) if *host == object
        )
    })
}

fn device_reset_between(events: &[Event], object: ObjectId, from: usize, to: usize) -> bool {
    events.iter().enumerate().any(|(index, event)| {
        index > from
            && index < to
            && matches!(
                &event.device_event,
                Some(DeviceEvent::Reset { event: reset, .. }) if *reset == object
            )
    })
}

fn event_pairings(events: &[Event]) -> BTreeMap<usize, Vec<EventSignal>> {
    let mut signals: BTreeMap<ObjectId, Vec<(usize, u64, u32, u64)>> = BTreeMap::new();
    let mut waits: Vec<(usize, u32, u64, Vec<ObjectId>)> = Vec::new();
    for (index, event) in events.iter().enumerate() {
        match &event.device_event {
            Some(DeviceEvent::Set {
                event: object,
                stage,
            }) => {
                signals.entry(*object).or_default().push((
                    index,
                    event.submission,
                    event.queue,
                    *stage,
                ));
            }
            Some(DeviceEvent::Wait { events: objects }) => {
                waits.push((index, event.queue, event.submission, objects.clone()));
            }
            _ => {}
        }
    }
    let mut pairings: BTreeMap<usize, Vec<EventSignal>> = BTreeMap::new();
    for (wait_index, wait_queue, wait_submission, objects) in waits {
        let mut matched = Vec::new();
        for object in objects {
            if device_host_touched(events, object) {
                continue;
            }
            let Some(candidates) = signals.get(&object) else {
                continue;
            };
            let mut best: Option<(usize, u64, u32, u64)> = None;
            for candidate in candidates {
                let (set_index, set_submission, set_queue, _) = *candidate;
                if set_queue != wait_queue {
                    continue;
                }
                let before = set_submission < wait_submission
                    || (set_submission == wait_submission && set_index < wait_index);
                if !before {
                    continue;
                }
                if device_reset_between(events, object, set_index, wait_index) {
                    continue;
                }
                let newer = best.is_none_or(|chosen| {
                    set_submission > chosen.1
                        || (set_submission == chosen.1 && set_index > chosen.0)
                });
                if newer {
                    best = Some(*candidate);
                }
            }
            if let Some((set_index, set_submission, _, stage)) = best {
                matched.push(EventSignal {
                    set_index,
                    set_submission,
                    set_scope: stage,
                });
            }
        }
        pairings.insert(wait_index, matched);
    }
    pairings
}

struct Barriers {
    links: BTreeMap<u32, Vec<Link>>,
}

impl Barriers {
    fn build(
        capture: &Capture,
        events: &[Event],
        pairings: &BTreeMap<usize, Vec<EventSignal>>,
    ) -> Self {
        let mut links: BTreeMap<u32, Vec<Link>> = BTreeMap::new();
        for (index, event) in events.iter().enumerate() {
            if event.syncs.is_empty() {
                continue;
            }
            let pass = pass_attribution(events, index);
            let mut signals: Vec<Option<EventSignal>> = pairings
                .get(&index)
                .map(|matches| matches.iter().copied().map(Some).collect())
                .unwrap_or_default();
            if signals.is_empty() {
                signals.push(None);
            }
            for point in &event.syncs {
                if point.resource.is_none() {
                    for signal in &signals {
                        links.entry(event.queue).or_default().push(Link {
                            index,
                            submission: event.submission,
                            masks: point.masks,
                            resource: ObjectId::NONE,
                            spans_start: 0,
                            spans_end: u64::MAX,
                            pass,
                            event: *signal,
                        });
                    }
                    continue;
                }
                let space = space_of(capture, point.resource);
                for (start, end) in space.intervals(point.span) {
                    for signal in &signals {
                        links.entry(event.queue).or_default().push(Link {
                            index,
                            submission: event.submission,
                            masks: point.masks,
                            resource: point.resource,
                            spans_start: start,
                            spans_end: end,
                            pass,
                            event: *signal,
                        });
                    }
                }
            }
        }
        Self { links }
    }

    fn proves(
        &self,
        resource: ObjectId,
        start: u64,
        end: u64,
        previous: Access,
        current: Access,
    ) -> bool {
        if previous.stage == access::stage::NONE || current.stage == access::stage::NONE {
            return false;
        }
        let Some(links) = self.links.get(&previous.queue) else {
            return false;
        };
        let needs_visibility = previous.writes != 0 && current.writes == 0;
        let relevant: Vec<Link> = links
            .iter()
            .filter(|link| link.index > previous.index && link.index < current.index)
            .filter(|link| link.covers(resource, start, end))
            .filter(|link| link.scoped(previous, current))
            .copied()
            .collect();
        if chain_proves(&relevant, previous, current, needs_visibility) {
            return true;
        }
        for link in links
            .iter()
            .filter(|link| link.covers(resource, start, end))
        {
            if let Some(signal) = link.event
                && event_proves(*link, signal, previous, current, needs_visibility)
            {
                return true;
            }
        }
        false
    }
}

fn chain_proves(links: &[Link], previous: Access, current: Access, needs_visibility: bool) -> bool {
    let mut live = false;
    let mut chain_stages = 0u64;
    let mut final_dst_stage = 0u64;
    let mut final_dst_access = 0u64;
    for link in links {
        if link.submission != previous.submission || link.submission != current.submission {
            continue;
        }
        let src_stage = link.masks.first_scope_stages();
        let src_access = link.masks.first_scope_writes();
        let fresh = src_stage & previous.stage == previous.stage
            && (!needs_visibility || src_access & previous.writes == previous.writes);
        let joins = live && src_stage & chain_stages != 0;
        if !fresh && !joins {
            continue;
        }
        live = true;
        chain_stages = link.masks.second_scope_stages();
        final_dst_stage = chain_stages;
        final_dst_access = link.masks.second_scope_accesses();
    }
    if !live {
        return false;
    }
    if final_dst_stage & current.stage != current.stage {
        return false;
    }
    if !needs_visibility {
        return true;
    }
    final_dst_access & (current.reads | current.writes) == (current.reads | current.writes)
}

fn event_proves(
    link: Link,
    signal: EventSignal,
    previous: Access,
    current: Access,
    needs_visibility: bool,
) -> bool {
    if signal.set_scope == access::stage::NONE {
        return false;
    }
    let first_stage = link.masks.first_scope_stages();
    if first_stage == access::stage::NONE {
        return false;
    }
    let set_scope = access::first_scope_stages(signal.set_scope);
    if set_scope & !first_stage != 0 {
        return false;
    }
    if previous.stage & set_scope != previous.stage {
        return false;
    }
    if previous.submission != signal.set_submission || previous.index > signal.set_index {
        return false;
    }
    if current.submission != link.submission || current.index <= link.index {
        return false;
    }
    let second_stage = link.masks.second_scope_stages();
    if second_stage & current.stage != current.stage {
        return false;
    }
    if !needs_visibility {
        return true;
    }
    let src_access = link.masks.first_scope_writes();
    if src_access & previous.writes != previous.writes {
        return false;
    }
    let dst_access = link.masks.second_scope_accesses();
    dst_access & current.reads == current.reads
}

#[derive(Clone, Copy, Debug)]
struct PassDependency {
    source: u32,
    destination: u32,
    masks: SyncMasks,
}

struct PassInstance {
    dependencies: Vec<PassDependency>,
    end: usize,
}

fn pass_dependency_masks(masks: SyncMasks) -> SyncMasks {
    let normalize = |mask: u64| match mask & access::stage::ALL_COMMANDS != 0 {
        true => (mask & !access::stage::ALL_COMMANDS) | access::stage::ALL_GRAPHICS,
        false => mask,
    };
    SyncMasks::of(
        normalize(masks.source_stage),
        masks.source_access,
        normalize(masks.destination_stage),
        masks.destination_access,
    )
}

fn dependency_scopes(masks: SyncMasks) -> (u64, u64, u64, u64) {
    let first = match masks.source_stage == access::stage::NONE {
        true => access::stage::DEVICE,
        false => masks.first_scope_stages(),
    };
    let second = match masks.destination_stage == access::stage::NONE {
        true => access::stage::DEVICE,
        false => masks.second_scope_stages(),
    };
    (
        first,
        masks.first_scope_writes(),
        second,
        masks.second_scope_accesses(),
    )
}

fn subpass_layout(
    pass: &lampas_model::vulkan::RenderPass,
    attachment: u32,
    subpass: u32,
) -> Option<u32> {
    let entry = pass.subpasses.get(subpass as usize)?;
    entry
        .input
        .iter()
        .chain(entry.colors.iter())
        .chain(entry.depth_stencil.iter())
        .chain(entry.resolves.iter())
        .chain(
            entry
                .depth_stencil_resolve
                .iter()
                .map(|resolve| &resolve.reference),
        )
        .find(|reference| reference.attachment == attachment)
        .map(|reference| reference.layout)
}

fn pass_instances(capture: &Capture, events: &[Event]) -> BTreeMap<usize, PassInstance> {
    let mut instances = BTreeMap::new();
    for (index, event) in events.iter().enumerate() {
        if event.kind != crate::frame::EventKind::Pass {
            continue;
        }
        let Some(render_pass) = event.render_pass else {
            continue;
        };
        let mut end = events.len();
        for position in (index + 1)..events.len() {
            match pass_attribution(events, position) {
                Some((owner, _)) if owner == index => {}
                _ => {
                    end = position;
                    break;
                }
            }
        }
        let mut dependencies: Vec<PassDependency> = Vec::new();
        if let Some(pass) = capture.render_pass(render_pass) {
            for dependency in &pass.dependencies {
                dependencies.push(PassDependency {
                    source: dependency.source_subpass,
                    destination: dependency.destination_subpass,
                    masks: pass_dependency_masks(SyncMasks::of(
                        dependency.source_stage,
                        dependency.source_access,
                        dependency.destination_stage,
                        dependency.destination_access,
                    )),
                });
            }
            for attachment_index in 0..pass.attachments.len() {
                let attachment_index = attachment_index as u32;
                let attachment = &pass.attachments[attachment_index as usize];
                let (first, last, _) = crate::frame::pass_attachment_usage(pass, attachment_index);
                if first == u32::MAX {
                    continue;
                }
                let first_layout = subpass_layout(pass, attachment_index, first).unwrap_or(0);
                let entry_transition = attachment.initial_layout != first_layout
                    || attachment
                        .stencil_initial_layout
                        .is_some_and(|layout| layout != first_layout);
                if entry_transition {
                    dependencies.push(PassDependency {
                        source: EXTERNAL,
                        destination: first,
                        masks: pass_dependency_masks(SyncMasks::of(
                            access::stage::DEVICE,
                            access::bits::NONE,
                            access::stage::DEVICE,
                            access::bits::ATTACHMENT_ACCESSES,
                        )),
                    });
                }
                let last_layout = subpass_layout(pass, attachment_index, last).unwrap_or(0);
                let exit_transition = attachment.final_layout != last_layout
                    || attachment
                        .stencil_final_layout
                        .is_some_and(|layout| layout != last_layout);
                if exit_transition {
                    dependencies.push(PassDependency {
                        source: last,
                        destination: EXTERNAL,
                        masks: pass_dependency_masks(SyncMasks::of(
                            access::stage::DEVICE,
                            access::bits::ATTACHMENT_ACCESSES,
                            access::stage::DEVICE,
                            access::bits::NONE,
                        )),
                    });
                }
            }
        }
        instances.insert(index, PassInstance { dependencies, end });
    }
    instances
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PassSide {
    Inside(u32),
    Before,
    After,
    Foreign,
}

fn pass_side(access: Access, pass: usize, end: usize) -> PassSide {
    if let Some((owner, subpass)) = access.pass {
        return match owner == pass {
            true => PassSide::Inside(subpass),
            false => PassSide::Foreign,
        };
    }
    if access.index < pass {
        return PassSide::Before;
    }
    if access.index >= end {
        return PassSide::After;
    }
    PassSide::Foreign
}

fn subpass_dependency_proves(
    instances: &BTreeMap<usize, PassInstance>,
    previous: Access,
    current: Access,
) -> bool {
    if previous.queue != current.queue || previous.submission != current.submission {
        return false;
    }
    let needs_visibility = previous.writes != 0 && current.writes == 0;
    let mut candidates: Vec<usize> = [previous.pass, current.pass]
        .into_iter()
        .flatten()
        .map(|(pass, _)| pass)
        .collect();
    if candidates.is_empty() {
        for (&pass, instance) in instances {
            let inside = (pass..instance.end).contains(&previous.index)
                || (pass..instance.end).contains(&current.index);
            if inside {
                candidates.push(pass);
            }
        }
    }
    candidates.sort_unstable();
    candidates.dedup();
    for pass in candidates {
        let Some(instance) = instances.get(&pass) else {
            continue;
        };
        if chain_in_pass(instance, pass, previous, current, needs_visibility) {
            return true;
        }
    }
    false
}

fn chain_in_pass(
    instance: &PassInstance,
    pass: usize,
    previous: Access,
    current: Access,
    needs_visibility: bool,
) -> bool {
    let producer = pass_side(previous, pass, instance.end);
    let consumer = pass_side(current, pass, instance.end);
    let start = match producer {
        PassSide::Inside(subpass) => subpass,
        PassSide::Before => EXTERNAL,
        _ => return false,
    };
    let goal = match consumer {
        PassSide::Inside(subpass) => subpass,
        PassSide::After => EXTERNAL,
        _ => return false,
    };
    if start == goal {
        return false;
    }
    let mut outgoing: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (position, dependency) in instance.dependencies.iter().enumerate() {
        outgoing
            .entry(dependency.source)
            .or_default()
            .push(position);
    }
    let mut pending: Vec<(u32, Vec<usize>)> = vec![(start, Vec::new())];
    while let Some((node, path)) = pending.pop() {
        if node == goal && !path.is_empty() {
            if dependency_chain_proves(
                instance,
                &path,
                producer,
                consumer,
                previous,
                current,
                needs_visibility,
            ) {
                return true;
            }
            continue;
        }
        if path.len() >= instance.dependencies.len() {
            continue;
        }
        let Some(next) = outgoing.get(&node) else {
            continue;
        };
        for &edge in next {
            if path.contains(&edge) {
                continue;
            }
            let mut extended = path.clone();
            extended.push(edge);
            pending.push((instance.dependencies[edge].destination, extended));
        }
    }
    false
}

fn dependency_chain_proves(
    instance: &PassInstance,
    path: &[usize],
    producer: PassSide,
    consumer: PassSide,
    previous: Access,
    current: Access,
    needs_visibility: bool,
) -> bool {
    let first = instance.dependencies[path[0]];
    let last = instance.dependencies[path[path.len() - 1]];
    for window in path.windows(2) {
        let (_, _, earlier_second, _) = dependency_scopes(instance.dependencies[window[0]].masks);
        let (later_first, _, _, _) = dependency_scopes(instance.dependencies[window[1]].masks);
        if earlier_second & later_first == 0 {
            return false;
        }
    }
    let (first_scope, first_access, _, _) = dependency_scopes(first.masks);
    let (_, _, second_scope, second_access) = dependency_scopes(last.masks);
    if producer != PassSide::Before && first_scope & previous.stage != previous.stage {
        return false;
    }
    if consumer != PassSide::After && second_scope & current.stage != current.stage {
        return false;
    }
    if !needs_visibility {
        return true;
    }
    let attachment_reads_only =
        current.reads != 0 && current.reads & access::bits::INPUT_ATTACHMENT_READ == current.reads;
    if attachment_reads_only {
        return true;
    }
    let touches_external = path.iter().any(|&edge| {
        instance.dependencies[edge].source == EXTERNAL
            || instance.dependencies[edge].destination == EXTERNAL
    });
    let domain = access::bits::ATTACHMENT_ACCESSES;
    let attachment_mediated =
        touches_external && (previous.writes & domain != 0 || current.reads & domain != 0);
    if attachment_mediated {
        return true;
    }
    if first_access & previous.writes != previous.writes {
        return false;
    }
    second_access & current.reads == current.reads
}

impl Track {
    fn new(space: Space) -> Self {
        let mut cells = BTreeMap::new();
        cells.insert(
            0,
            Cell {
                end: space.len(),
                writers: Vec::new(),
                readers: Vec::new(),
                ambiguous: false,
            },
        );
        Self {
            space,
            cells,
            transfers: Vec::new(),
            pairs: Vec::new(),
        }
    }

    fn sync(&mut self, index: usize, event: &Event, point: &crate::frame::SyncPoint) {
        if point.resource.is_none() {
            return;
        }
        if let Some(ownership) = point.ownership {
            for (start, end) in self.space.intervals(point.span) {
                self.transfers.push(Transfer {
                    index,
                    queue: event.queue,
                    start,
                    end,
                    source_family: ownership.source_family,
                    destination_family: ownership.destination_family,
                });
            }
        }
    }

    fn resolve_transfers(&mut self, families: &BTreeMap<u32, u32>) {
        let mut pairs = Vec::new();
        for acquire in &self.transfers {
            let Some(family) = families.get(&acquire.queue).copied() else {
                continue;
            };
            if family != acquire.destination_family {
                continue;
            }
            let mut releases = self
                .transfers
                .iter()
                .filter(|release| {
                    release.index < acquire.index
                        && release.source_family == acquire.source_family
                        && release.destination_family == acquire.destination_family
                        && release.start < acquire.end
                        && acquire.start < release.end
                        && families.get(&release.queue).copied() == Some(release.source_family)
                })
                .copied()
                .collect::<Vec<_>>();
            releases.sort_by_key(|release| release.index);
            if let Some(release) = releases.last() {
                pairs.push(TransferPair {
                    release: *release,
                    acquire: *acquire,
                });
            }
        }
        self.pairs = pairs;
    }

    fn access(
        &mut self,
        index: usize,
        event: &Event,
        edge: &ResourceEdge,
        order: &SubmissionOrder,
        barriers: &Barriers,
        families: &BTreeMap<u32, u32>,
        instances: &BTreeMap<usize, PassInstance>,
        conflicts: &mut Vec<Conflict>,
        seen: &mut std::collections::BTreeSet<(u32, u32, u32)>,
        resource: ObjectId,
        events: &[Event],
    ) {
        let access = Access {
            event: event.id.raw(),
            index,
            queue: event.queue,
            submission: event.submission,
            stage: access::expand_stage_mask(edge.detail.stage),
            reads: access::expand_access_mask(edge.detail.reads),
            writes: access::expand_access_mask(edge.detail.writes),
            pass: pass_attribution(events, index),
        };
        let writes = edge.access.writes();
        for (start, end) in self.space.intervals(edge.span) {
            self.align(start, end);
            let covered: Vec<u64> = self.cells.range(start..end).map(|(key, _)| *key).collect();
            for key in covered {
                let Some(cell) = self.cells.get(&key) else {
                    continue;
                };
                let stop = cell.end;
                let previous_writers = cell.writers.clone();
                let previous_readers = cell.readers.clone();
                let mut cell_unresolved = false;
                let mut racing_writers: Vec<Access> = Vec::new();
                let mut racing_readers: Vec<Access> = Vec::new();
                for previous in &previous_writers {
                    if self.unordered(
                        *previous, access, key, stop, order, barriers, families, instances,
                        resource,
                    ) {
                        cell_unresolved = true;
                        racing_writers.push(*previous);
                        if !seen.insert((resource.raw(), previous.event, access.event)) {
                            continue;
                        }
                        conflicts.push(Conflict {
                            resource,
                            earlier: *previous,
                            later: access,
                            start: key,
                            end: stop,
                            kind: match previous.queue == HOST_QUEUE || access.queue == HOST_QUEUE {
                                true => ConflictKind::Host,
                                false => match previous.queue == access.queue {
                                    true => ConflictKind::SameQueue,
                                    false => ConflictKind::CrossQueue,
                                },
                            },
                        });
                    }
                }
                if writes {
                    for previous in &previous_readers {
                        if self.unordered(
                            *previous, access, key, stop, order, barriers, families, instances,
                            resource,
                        ) {
                            cell_unresolved = true;
                            racing_readers.push(*previous);
                            if !seen.insert((resource.raw(), previous.event, access.event)) {
                                continue;
                            }
                            conflicts.push(Conflict {
                                resource,
                                earlier: *previous,
                                later: access,
                                start: key,
                                end: stop,
                                kind: match previous.queue == HOST_QUEUE
                                    || access.queue == HOST_QUEUE
                                {
                                    true => ConflictKind::Host,
                                    false => match previous.queue == access.queue {
                                        true => ConflictKind::SameQueue,
                                        false => ConflictKind::CrossQueue,
                                    },
                                },
                            });
                        }
                    }
                }
                if let Some(cell) = self.cells.get_mut(&key) {
                    if writes {
                        cell.writers = racing_writers;
                        cell.writers.push(access);
                        cell.readers = racing_readers;
                        cell.ambiguous = cell_unresolved;
                    } else {
                        cell.readers.push(access);
                        cell.ambiguous |= cell_unresolved;
                    }
                }
            }
        }
    }

    fn align(&mut self, start: u64, end: u64) {
        for boundary in [start, end] {
            if self.cells.contains_key(&boundary) {
                continue;
            }
            let Some((key, cell)) = self
                .cells
                .range(..boundary)
                .next_back()
                .map(|(key, cell)| (*key, cell.clone()))
            else {
                continue;
            };
            if boundary >= cell.end {
                continue;
            }
            if let Some(existing) = self.cells.get_mut(&key) {
                existing.end = boundary;
            }
            self.cells.insert(
                boundary,
                Cell {
                    end: cell.end,
                    writers: cell.writers,
                    readers: cell.readers,
                    ambiguous: cell.ambiguous,
                },
            );
        }
    }

    fn transfer_ordered(
        &self,
        previous: Access,
        current: Access,
        start: u64,
        end: u64,
        families: &BTreeMap<u32, u32>,
    ) -> bool {
        let (Some(previous_family), Some(current_family)) = (
            families.get(&previous.queue).copied(),
            families.get(&current.queue).copied(),
        ) else {
            return false;
        };
        self.pairs.iter().any(|pair| {
            pair.acquire.queue == current.queue
                && pair.acquire.source_family == previous_family
                && pair.acquire.destination_family == current_family
                && pair.release.queue == previous.queue
                && previous.index < pair.release.index
                && pair.release.index < pair.acquire.index
                && pair.acquire.index < current.index
                && pair.release.start <= start
                && end <= pair.release.end
                && pair.acquire.start <= start
                && end <= pair.acquire.end
        })
    }

    fn attachment_ordered(previous: Access, current: Access) -> bool {
        let domain = access::bits::ATTACHMENT_ACCESSES;
        let attachment_accesses =
            |access: Access| access.writes & domain != 0 || access.reads & domain != 0;
        previous.pass.is_some()
            && previous.pass == current.pass
            && attachment_accesses(previous)
            && attachment_accesses(current)
    }

    fn unordered(
        &self,
        previous: Access,
        current: Access,
        start: u64,
        end: u64,
        order: &SubmissionOrder,
        barriers: &Barriers,
        families: &BTreeMap<u32, u32>,
        instances: &BTreeMap<usize, PassInstance>,
        resource: ObjectId,
    ) -> bool {
        if previous.index == current.index {
            return false;
        }
        if Self::attachment_ordered(previous, current) {
            return false;
        }
        if previous.queue == HOST_QUEUE || current.queue == HOST_QUEUE {
            if previous.queue == HOST_QUEUE && current.queue == HOST_QUEUE {
                return false;
            }
            if previous.queue == HOST_QUEUE {
                return previous.submission >= current.submission;
            }
            return !order.ordered_after_wait(previous.submission, current.submission);
        }
        if order.ordered(previous.submission, current.submission)
            || order.ordered(current.submission, previous.submission)
        {
            return false;
        }
        if previous.queue != current.queue {
            return !self.transfer_ordered(previous, current, start, end, families);
        }
        if self.transfer_ordered(previous, current, start, end, families) {
            return false;
        }
        if barriers.proves(resource, start, end, previous, current) {
            return false;
        }
        !subpass_dependency_proves(instances, previous, current)
    }

    fn unproven(&self) -> Vec<(u64, u64)> {
        let mut intervals: Vec<(u64, u64)> = Vec::new();
        for (key, cell) in &self.cells {
            if !cell.ambiguous {
                continue;
            }
            match intervals.last_mut() {
                Some(last) if last.1 == *key => last.1 = cell.end,
                _ => intervals.push((*key, cell.end)),
            }
        }
        intervals
    }
}

pub fn analyze(
    capture: &Capture,
    frame: u32,
    events: &[Event],
    warnings: &mut Vec<String>,
) -> Vec<UnorderedSpan> {
    let order = SubmissionOrder::build(capture, frame);
    let pairings = event_pairings(events);
    let barriers = Barriers::build(capture, events, &pairings);
    let instances = pass_instances(capture, events);
    let families: BTreeMap<u32, u32> = capture
        .queues
        .values()
        .map(|info| (info.id, info.family))
        .collect();
    let mut tracks: BTreeMap<ObjectId, Track> = BTreeMap::new();
    for (index, event) in events.iter().enumerate() {
        for point in &event.syncs {
            if point.resource.is_none() {
                continue;
            }
            tracks
                .entry(point.resource)
                .or_insert_with(|| Track::new(space_of(capture, point.resource)))
                .sync(index, event, point);
        }
    }
    for track in tracks.values_mut() {
        track.resolve_transfers(&families);
    }
    let mut conflicts: Vec<Conflict> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (index, event) in events.iter().enumerate() {
        if matches!(
            event.kind,
            crate::frame::EventKind::Acquire | crate::frame::EventKind::Present
        ) {
            continue;
        }
        for edge in &event.edges {
            if edge.resource.is_none() {
                continue;
            }
            tracks
                .entry(edge.resource)
                .or_insert_with(|| Track::new(space_of(capture, edge.resource)))
                .access(
                    index,
                    event,
                    edge,
                    &order,
                    &barriers,
                    &families,
                    &instances,
                    &mut conflicts,
                    &mut seen,
                    edge.resource,
                    events,
                );
        }
    }
    let mut spans = Vec::new();
    let mut report: BTreeMap<ObjectId, Vec<String>> = BTreeMap::new();
    for (resource, track) in &tracks {
        let intervals = track.unproven();
        if intervals.is_empty() {
            continue;
        }
        let mut unproven = Vec::new();
        for (start, end) in intervals {
            track.space.spans(start, end, &mut unproven);
        }
        for span in unproven {
            spans.push(UnorderedSpan {
                resource: *resource,
                span,
            });
        }
        let lines = report.entry(*resource).or_default();
        for conflict in conflicts
            .iter()
            .filter(|conflict| conflict.resource == *resource)
            .take(WARNING_LIMIT)
        {
            let mut span = Vec::new();
            track.space.spans(conflict.start, conflict.end, &mut span);
            let place = span
                .iter()
                .map(|span| span.describe())
                .collect::<Vec<_>>()
                .join(",");
            lines.push(describe(conflict, *resource, &place));
        }
    }
    for lines in report.into_values() {
        for line in lines {
            if !warnings.contains(&line) {
                warnings.push(line);
            }
        }
    }
    spans.sort_unstable();
    spans.dedup();
    spans
}

fn describe(conflict: &Conflict, resource: ObjectId, place: &str) -> String {
    match conflict.kind {
        ConflictKind::SameQueue => format!(
            "event {} and event {} both access resource #{} at {place} on queue {} with no synchronization chain covering the access types between them, so the content there is undefined and replay cannot prove it",
            conflict.earlier.event,
            conflict.later.event,
            resource.raw(),
            conflict.later.queue
        ),
        ConflictKind::CrossQueue => format!(
            "event {} on queue {} and event {} on queue {} both access resource #{} at {place} with no semaphore chain ordering the two submissions, so the capture only reflects one possible interleaving and replay cannot prove it",
            conflict.earlier.event,
            conflict.earlier.queue,
            conflict.later.event,
            conflict.later.queue,
            resource.raw()
        ),
        ConflictKind::Host => {
            let (host, device) = match conflict.earlier.queue == HOST_QUEUE {
                true => (conflict.earlier, conflict.later),
                false => (conflict.later, conflict.earlier),
            };
            format!(
                "host event {} and event {} on queue {} both access resource #{} at {place} with no host synchronization recorded between them, so the capture only reflects one possible interleaving and replay cannot prove it",
                host.event,
                device.event,
                device.queue,
                resource.raw()
            )
        }
    }
}

fn space_of(capture: &Capture, resource: ObjectId) -> Space {
    match capture.objects.get(resource).map(|entry| &entry.object) {
        Some(Object::Buffer(buffer)) => Space::Buffer { size: buffer.size },
        Some(Object::Image(image)) => {
            let mut aspects = 0u32;
            if let Some(format) = lampas_image::PixelFormat::from_vulkan_raw(image.format) {
                if format
                    .aspect_bytes(lampas_image::ImageAspect::Color)
                    .is_some()
                    || (format
                        .aspect_bytes(lampas_image::ImageAspect::Depth)
                        .is_none()
                        && format
                            .aspect_bytes(lampas_image::ImageAspect::Stencil)
                            .is_none()
                        && format
                            .aspect_bytes(lampas_image::ImageAspect::Plane0)
                            .is_none())
                {
                    aspects |= lampas_model::vulkan::layout::ASPECT_COLOR;
                }
                if format
                    .aspect_bytes(lampas_image::ImageAspect::Depth)
                    .is_some()
                {
                    aspects |= lampas_model::vulkan::layout::ASPECT_DEPTH;
                }
                if format
                    .aspect_bytes(lampas_image::ImageAspect::Stencil)
                    .is_some()
                {
                    aspects |= lampas_model::vulkan::layout::ASPECT_STENCIL;
                }
                for (aspect, flag) in [
                    (
                        lampas_image::ImageAspect::Plane0,
                        lampas_model::vulkan::layout::ASPECT_PLANE_0,
                    ),
                    (
                        lampas_image::ImageAspect::Plane1,
                        lampas_model::vulkan::layout::ASPECT_PLANE_1,
                    ),
                    (
                        lampas_image::ImageAspect::Plane2,
                        lampas_model::vulkan::layout::ASPECT_PLANE_2,
                    ),
                ] {
                    if format.aspect_bytes(aspect).is_some() {
                        aspects |= flag;
                    }
                }
            }
            if aspects == 0 {
                aspects = lampas_model::vulkan::layout::ASPECT_COLOR;
            }
            Space::Image {
                mips: u64::from(image.mip_levels),
                layers: u64::from(image.array_layers),
                aspects,
            }
        }
        _ => Space::Opaque,
    }
}

struct SubmissionOrder {
    index_of: BTreeMap<u64, usize>,
    reachable: Vec<Vec<bool>>,
    host_coverage: BTreeMap<u64, u64>,
}

impl SubmissionOrder {
    fn build(capture: &Capture, frame: u32) -> Self {
        let mut host_coverage: BTreeMap<u64, u64> = BTreeMap::new();
        {
            let mut covers = |submission: u64, wait: u64| {
                host_coverage
                    .entry(submission)
                    .and_modify(|covered| *covered = (*covered).min(wait))
                    .or_insert(wait);
            };
            let submissions: Vec<&Submission> = capture
                .frame_ops_for(frame)
                .filter_map(|operation| match operation {
                    FrameOp::Submit(submission) => Some(submission),
                    _ => None,
                })
                .collect();
            for operation in capture.frame_ops_for(frame) {
                let FrameOp::HostEvent(event) = operation else {
                    continue;
                };
                match &event.kind {
                    lampas_model::vulkan::HostEventKind::QueueIdle { queue } => {
                        for submission in &submissions {
                            if submission.queue == *queue && submission.sequence < event.sequence {
                                covers(submission.sequence, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::FenceWait { fences, .. } => {
                        for fence in fences {
                            let latest = submissions
                                .iter()
                                .filter(|submission| {
                                    submission.fence == *fence
                                        && submission.sequence < event.sequence
                                })
                                .max_by_key(|submission| submission.sequence);
                            if let Some(submission) = latest {
                                covers(submission.sequence, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::SemaphoreWait { semaphores } => {
                        for (semaphore, value) in semaphores {
                            let timeline = capture.objects.iter().any(|entry| {
                                entry.id == *semaphore
                                    && matches!(&entry.object, Object::Semaphore(object) if object.timeline)
                            });
                            if !timeline {
                                continue;
                            }
                            let candidates: Vec<u64> = submissions
                                .iter()
                                .filter(|submission| {
                                    submission.sequence < event.sequence
                                        && submission.signals.iter().any(|signal| {
                                            signal.semaphore == *semaphore && signal.value >= *value
                                        })
                                })
                                .map(|submission| submission.sequence)
                                .collect();
                            if let [submission] = candidates.as_slice() {
                                covers(*submission, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::Event { .. } => {}
                    lampas_model::vulkan::HostEventKind::SemaphoreSignal { .. }
                    | lampas_model::vulkan::HostEventKind::FenceReset { .. } => {}
                }
            }
        }
        let timeline: std::collections::BTreeSet<ObjectId> = capture
            .objects
            .iter()
            .filter_map(|entry| match &entry.object {
                Object::Semaphore(semaphore) if semaphore.timeline => Some(entry.id),
                _ => None,
            })
            .collect();
        let mut nodes: Vec<u64> = capture
            .frame_ops_for(frame)
            .map(FrameOp::sequence)
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        let index_of: BTreeMap<u64, usize> = nodes
            .iter()
            .enumerate()
            .map(|(index, sequence)| (*sequence, index))
            .collect();
        let mut signals: BTreeMap<ObjectId, Vec<(u64, u64)>> = BTreeMap::new();
        let mut waits: Vec<(u64, ObjectId, u64)> = Vec::new();
        for operation in capture.frame_ops_for(frame) {
            match operation {
                FrameOp::Submit(submission) => {
                    for signal in &submission.signals {
                        signals
                            .entry(signal.semaphore)
                            .or_default()
                            .push((submission.sequence, signal.value));
                    }
                    for wait in &submission.waits {
                        waits.push((submission.sequence, wait.semaphore, wait.value));
                    }
                }
                FrameOp::Acquire(acquire) => {
                    if let Some(semaphore) = acquire.semaphore {
                        signals
                            .entry(semaphore)
                            .or_default()
                            .push((acquire.sequence, 0));
                    }
                }
                FrameOp::Present(present) => {
                    for wait in &present.waits {
                        waits.push((present.sequence, wait.semaphore, wait.value));
                    }
                }
                FrameOp::HostEvent(event) => {
                    if let lampas_model::vulkan::HostEventKind::SemaphoreSignal {
                        semaphore,
                        value,
                    } = &event.kind
                    {
                        signals
                            .entry(*semaphore)
                            .or_default()
                            .push((event.sequence, *value));
                    }
                }
                FrameOp::HostWrite(_)
                | FrameOp::HostImage(_)
                | FrameOp::QueryPoolReset(_)
                | FrameOp::SparseBind(_) => {}
            }
        }
        let mut successors: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for (consumer, semaphore, value) in waits {
            let Some(&consumer_index) = index_of.get(&consumer) else {
                continue;
            };
            let Some(candidates) = signals.get(&semaphore) else {
                continue;
            };
            for (producer, signal_value) in candidates {
                let Some(&producer_index) = index_of.get(producer) else {
                    continue;
                };
                if timeline.contains(&semaphore) {
                    if *signal_value < value {
                        continue;
                    }
                } else if producer >= &consumer {
                    continue;
                }
                successors[producer_index].push(consumer_index);
            }
        }
        let mut reachable = vec![vec![false; nodes.len()]; nodes.len()];
        for (start, row) in reachable.iter_mut().enumerate() {
            let mut pending: Vec<usize> = vec![start];
            while let Some(node) = pending.pop() {
                for successor in successors[node].iter().copied() {
                    if row[successor] {
                        continue;
                    }
                    row[successor] = true;
                    pending.push(successor);
                }
            }
        }
        Self {
            index_of,
            reachable,
            host_coverage,
        }
    }

    fn ordered_after_wait(&self, producer: u64, consumer: u64) -> bool {
        self.host_coverage
            .get(&producer)
            .is_some_and(|wait| *wait < consumer)
    }

    fn ordered(&self, producer: u64, consumer: u64) -> bool {
        if producer == consumer {
            return false;
        }
        match (self.index_of.get(&producer), self.index_of.get(&consumer)) {
            (Some(&from), Some(&to)) => self.reachable[from][to],
            _ => false,
        }
    }
}
