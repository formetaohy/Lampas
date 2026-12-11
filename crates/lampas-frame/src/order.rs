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
pub(crate) enum Space {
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
    pub(crate) fn image(mips: u64, layers: u64, aspects: u32) -> Space {
        let cells = mips.max(1).checked_mul(layers.max(1));
        match cells {
            Some(cells) if cells <= lampas_model::vulkan::object::MAX_IMAGE_SUBRESOURCES => {
                Space::Image {
                    mips: mips.max(1),
                    layers: layers.max(1),
                    aspects,
                }
            }
            _ => Space::Opaque,
        }
    }

    pub(crate) fn len(self) -> u64 {
        match self {
            Self::Buffer { size } => size.max(1),
            Self::Image {
                mips,
                layers,
                aspects,
            } => {
                let slots = u64::from(aspects.count_ones()).max(1);
                mips.max(1)
                    .saturating_mul(layers.max(1))
                    .saturating_mul(slots)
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

    pub(crate) fn intervals(self, span: ResourceSpan) -> Vec<(u64, u64)> {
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
struct QueuePos {
    queue: u32,
    sequence: u64,
    index: i64,
}

impl QueuePos {
    fn key(self) -> (u64, i64) {
        (self.sequence, self.index)
    }

    fn precedes(self, other: Self) -> bool {
        self.queue == other.queue && self.key() < other.key()
    }

    fn at_or_before(self, other: Self) -> bool {
        self.queue == other.queue && self.key() <= other.key()
    }
}

fn validate_queue_order(events: &[Event]) {
    let mut latest: BTreeMap<u32, u64> = BTreeMap::new();
    for event in events {
        if event.queue == HOST_QUEUE {
            continue;
        }
        if let Some(previous) = latest.get(&event.queue) {
            assert!(
                event.submission >= *previous,
                "lampas frame events on one queue must expand in submission order"
            );
        }
        latest.insert(event.queue, event.submission);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Access {
    event: u32,
    pos: QueuePos,
    stage: u64,
    reads: u64,
    writes: u64,
    pass: Option<(usize, u32)>,
}

impl Access {
    fn execution(pos: QueuePos) -> Self {
        Self {
            event: 0,
            pos,
            stage: access::stage::DEVICE,
            reads: access::bits::NONE,
            writes: access::bits::NONE,
            pass: None,
        }
    }
}

#[derive(Clone, Debug)]
struct TransferOp {
    pos: QueuePos,
    spans: Vec<(u64, u64)>,
    source_family: u32,
    destination_family: u32,
}

#[derive(Clone, Debug)]
struct TransferPair {
    release: TransferOp,
    acquire: TransferOp,
}

fn record_read(readers: &mut BTreeMap<u32, Vec<Access>>, access: Access) {
    readers.entry(access.pos.queue).or_default().push(access);
}

#[derive(Clone, Debug)]
struct Cell {
    end: u64,
    writers: Vec<Access>,
    readers: BTreeMap<u32, Vec<Access>>,
    ambiguous: bool,
    polluted: bool,
}

struct Track {
    space: Space,
    cells: BTreeMap<u64, Cell>,
    transfers: Vec<TransferOp>,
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
    set_index: i64,
    set_sequence: u64,
    set_scope: u64,
}

#[derive(Clone, Copy, Debug)]
struct Link {
    pos: QueuePos,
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

#[derive(Clone, Copy, Debug)]
enum EventProducer {
    Device {
        index: i64,
        queue: u32,
        submission: u64,
        stage: u64,
    },
    Host {
        index: i64,
        submission: u64,
    },
}

#[derive(Clone, Copy, Debug)]
enum EventReset {
    Device {
        index: i64,
        queue: u32,
        submission: u64,
    },
    Host {
        index: i64,
        submission: u64,
    },
}

fn event_pairings(
    events: &[Event],
    order: &SubmissionOrder,
    frontier: &Frontier,
) -> BTreeMap<usize, Vec<EventSignal>> {
    let mut sets: BTreeMap<ObjectId, Vec<EventProducer>> = BTreeMap::new();
    let mut resets: BTreeMap<ObjectId, Vec<EventReset>> = BTreeMap::new();
    let mut waits: Vec<(usize, u32, u64, Vec<ObjectId>)> = Vec::new();
    for (slot, state) in frontier.events.iter().enumerate() {
        let index = -(slot as i64) - 1;
        match state {
            FrontierEvent::DeviceSet {
                event,
                queue,
                submission,
                stage,
            } => {
                sets.entry(*event).or_default().push(EventProducer::Device {
                    index,
                    queue: *queue,
                    submission: *submission,
                    stage: *stage,
                });
            }
            FrontierEvent::HostSet { event, submission } => {
                sets.entry(*event).or_default().push(EventProducer::Host {
                    index,
                    submission: *submission,
                });
            }
            FrontierEvent::DeviceReset {
                event,
                queue,
                submission,
            } => {
                resets.entry(*event).or_default().push(EventReset::Device {
                    index,
                    queue: *queue,
                    submission: *submission,
                });
            }
            FrontierEvent::HostReset { event, submission } => {
                resets.entry(*event).or_default().push(EventReset::Host {
                    index,
                    submission: *submission,
                });
            }
        }
    }
    for (index, event) in events.iter().enumerate() {
        let position = index as i64;
        match &event.device_event {
            Some(DeviceEvent::Set {
                event: object,
                stage,
            }) => {
                sets.entry(*object)
                    .or_default()
                    .push(EventProducer::Device {
                        index: position,
                        queue: event.queue,
                        submission: event.submission,
                        stage: *stage,
                    });
            }
            Some(DeviceEvent::Wait { events: objects }) => {
                waits.push((index, event.queue, event.submission, objects.clone()));
            }
            Some(DeviceEvent::HostWait { event: object }) => {
                waits.push((index, HOST_QUEUE, event.submission, vec![*object]));
            }
            Some(DeviceEvent::Reset { event: object, .. }) => {
                resets.entry(*object).or_default().push(EventReset::Device {
                    index: position,
                    queue: event.queue,
                    submission: event.submission,
                });
            }
            Some(DeviceEvent::HostSet { event: object }) => {
                sets.entry(*object).or_default().push(EventProducer::Host {
                    index: position,
                    submission: event.submission,
                });
            }
            Some(DeviceEvent::HostReset { event: object }) => {
                resets.entry(*object).or_default().push(EventReset::Host {
                    index: position,
                    submission: event.submission,
                });
            }
            None => {}
        }
    }
    let reset_kills = |reset: &EventReset,
                       producer: &EventProducer,
                       wait_index: i64,
                       order: &SubmissionOrder|
     -> bool {
        if reset_index(reset) >= wait_index {
            return false;
        }
        if reset_key(reset) <= producer_key(producer) {
            return false;
        }
        match (reset, producer) {
            (
                EventReset::Device {
                    queue,
                    submission: reset_submission,
                    ..
                },
                EventProducer::Device {
                    queue: set_queue,
                    submission: set_submission,
                    ..
                },
            ) => {
                if queue == set_queue {
                    return true;
                }
                !order.ordered(*reset_submission, *set_submission)
            }
            (
                EventReset::Device {
                    submission: reset_submission,
                    ..
                },
                EventProducer::Host {
                    submission: set_submission,
                    ..
                },
            )
            | (
                EventReset::Host {
                    submission: reset_submission,
                    ..
                },
                EventProducer::Host {
                    submission: set_submission,
                    ..
                },
            ) => set_submission < reset_submission,
            (
                EventReset::Host {
                    submission: reset_submission,
                    ..
                },
                EventProducer::Device {
                    submission: set_submission,
                    ..
                },
            ) => set_submission < reset_submission,
        }
    };
    let mut pairings: BTreeMap<usize, Vec<EventSignal>> = BTreeMap::new();
    for (wait_index, wait_queue, wait_submission, objects) in waits {
        let mut matched: Vec<EventSignal> = Vec::new();
        for object in objects {
            let Some(candidates) = sets.get(&object) else {
                continue;
            };
            let invalidations = resets.get(&object);
            let surviving: Vec<EventProducer> = candidates
                .iter()
                .copied()
                .filter(|producer| producer_key(producer) < (wait_submission, wait_index as i64))
                .filter(|producer| {
                    !invalidations.is_some_and(|list| {
                        list.iter()
                            .any(|reset| reset_kills(reset, producer, wait_index as i64, order))
                    })
                })
                .collect();
            let mut provable: Vec<EventSignal> = Vec::new();
            let mut fallback: Vec<EventSignal> = Vec::new();
            for producer in surviving {
                match producer {
                    EventProducer::Device {
                        index,
                        queue,
                        submission,
                        stage,
                    } => {
                        let signal = EventSignal {
                            set_index: index,
                            set_sequence: submission,
                            set_scope: stage,
                        };
                        if queue == wait_queue || order.ordered(submission, wait_submission) {
                            provable.push(signal);
                        } else {
                            fallback.push(signal);
                        }
                    }
                    EventProducer::Host { index, submission } => {
                        if submission < wait_submission {
                            provable.push(EventSignal {
                                set_index: index,
                                set_sequence: submission,
                                set_scope: access::stage::HOST,
                            });
                        } else {
                            fallback.push(EventSignal {
                                set_index: index,
                                set_sequence: submission,
                                set_scope: access::stage::HOST,
                            });
                        }
                    }
                }
            }
            if provable.is_empty() && fallback.len() == 1 {
                provable.push(fallback[0]);
            }
            for signal in provable {
                if !matched.iter().any(|existing| {
                    existing.set_index == signal.set_index
                        && existing.set_sequence == signal.set_sequence
                }) {
                    matched.push(signal);
                }
            }
        }
        pairings.insert(wait_index, matched);
    }
    pairings
}

fn reset_index(reset: &EventReset) -> i64 {
    match reset {
        EventReset::Device { index, .. } | EventReset::Host { index, .. } => *index,
    }
}

fn producer_key(producer: &EventProducer) -> (u64, i64) {
    match producer {
        EventProducer::Device {
            index, submission, ..
        }
        | EventProducer::Host { index, submission } => (*submission, *index),
    }
}

fn reset_key(reset: &EventReset) -> (u64, i64) {
    match reset {
        EventReset::Device {
            index, submission, ..
        }
        | EventReset::Host { index, submission } => (*submission, *index),
    }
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
            let pos = QueuePos {
                queue: event.queue,
                sequence: event.submission,
                index: index as i64,
            };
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
                            pos,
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
                            pos,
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
        let Some(links) = self.links.get(&previous.pos.queue) else {
            return false;
        };
        let needs_visibility = previous.writes != 0 && current.writes == 0;
        let relevant: Vec<Link> = links
            .iter()
            .filter(|link| previous.pos.precedes(link.pos) && link.pos.precedes(current.pos))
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
            .filter(|link| link.scoped(previous, current))
        {
            if let Some(signal) = link.event
                && event_proves(*link, signal, previous, current, needs_visibility)
            {
                return true;
            }
        }
        false
    }

    fn execution_proves(&self, earlier: Access, later: Access) -> bool {
        let Some(links) = self.links.get(&earlier.pos.queue) else {
            return false;
        };
        let relevant: Vec<Link> = links
            .iter()
            .filter(|link| earlier.pos.precedes(link.pos) && link.pos.precedes(later.pos))
            .filter(|link| link.scoped(earlier, later))
            .copied()
            .collect();
        chain_proves(&relevant, earlier, later, false)
    }
}

#[derive(Clone, Copy)]
struct Hop {
    first_scope: u64,
    first_writes: u64,
    second_scope: u64,
    second_access: u64,
}

impl Hop {
    fn barrier(masks: SyncMasks) -> Self {
        Self {
            first_scope: masks.first_scope_stages(),
            first_writes: masks.first_scope_writes(),
            second_scope: masks.second_scope_stages(),
            second_access: masks.second_scope_accesses(),
        }
    }

    fn dependency(masks: SyncMasks) -> Self {
        let first_scope = match masks.source_stage == access::stage::NONE {
            true => access::stage::DEVICE,
            false => masks.first_scope_stages(),
        };
        let second_scope = match masks.destination_stage == access::stage::NONE {
            true => access::stage::DEVICE,
            false => masks.second_scope_stages(),
        };
        Self {
            first_scope,
            first_writes: masks.first_scope_writes(),
            second_scope,
            second_access: masks.second_scope_accesses(),
        }
    }

    fn connects(self, later: Self) -> bool {
        self.second_scope & later.first_scope != 0
    }

    fn covers_producer(self, stage: u64, writes: u64) -> bool {
        self.first_scope & stage == stage && self.first_writes & writes == writes
    }

    fn covers_consumer(self, stage: u64, accesses: u64, needs_visibility: bool) -> bool {
        self.second_scope & stage == stage
            && (!needs_visibility || self.second_access & accesses == accesses)
    }
}

fn chain_proves(links: &[Link], previous: Access, current: Access, needs_visibility: bool) -> bool {
    let hops: Vec<Hop> = links.iter().map(|link| Hop::barrier(link.masks)).collect();
    let accesses = current.reads | current.writes;
    let mut chains = vec![false; hops.len()];
    for (position, hop) in hops.iter().copied().enumerate() {
        let fresh = hop.covers_producer(previous.stage, previous.writes);
        let joins = (0..position).any(|earlier| chains[earlier] && hops[earlier].connects(hop));
        if !fresh && !joins {
            continue;
        }
        chains[position] = true;
        if hop.covers_consumer(current.stage, accesses, needs_visibility) {
            return true;
        }
    }
    false
}

fn logically_latest_graphics(mask: u64) -> Option<usize> {
    let mut latest: Option<usize> = None;
    for chain in [
        &access::stage::PRIMITIVE_CHAIN[..],
        &access::stage::MESH_CHAIN[..],
    ] {
        for (rank, stage) in chain.iter().enumerate() {
            if mask & stage == 0 {
                continue;
            }
            let position = rank + 1;
            if latest.is_none_or(|current| position > current) {
                latest = Some(position);
            }
        }
    }
    latest
}

fn event_inclusion_holds(set_stage: u64, wait_source_stage: u64) -> bool {
    let set_expanded = access::first_scope_stages(set_stage);
    let wait_expanded = access::first_scope_stages(wait_source_stage);
    if set_expanded & !wait_expanded == 0 {
        return true;
    }
    match (
        logically_latest_graphics(set_stage),
        logically_latest_graphics(wait_source_stage),
    ) {
        (Some(set_latest), Some(wait_latest)) => set_latest <= wait_latest,
        _ => false,
    }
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
    if !event_inclusion_holds(signal.set_scope, link.masks.source_stage) {
        return false;
    }
    let set_scope = access::first_scope_stages(signal.set_scope);
    let visibility_scope = set_scope & first_stage;
    if visibility_scope == access::stage::NONE {
        return false;
    }
    if previous.stage & visibility_scope != previous.stage {
        return false;
    }
    let set_pos = QueuePos {
        queue: previous.pos.queue,
        sequence: signal.set_sequence,
        index: signal.set_index,
    };
    if !previous.pos.at_or_before(set_pos) {
        return false;
    }
    if !link.pos.precedes(current.pos) {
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
    if access.pos.index < pass as i64 {
        return PassSide::Before;
    }
    if access.pos.index >= end as i64 {
        return PassSide::After;
    }
    PassSide::Foreign
}

fn subpass_dependency_proves(
    instances: &BTreeMap<usize, PassInstance>,
    previous: Access,
    current: Access,
) -> bool {
    if previous.pos.queue != current.pos.queue {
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
            let inside = (pass as i64..instance.end as i64).contains(&previous.pos.index)
                || (pass as i64..instance.end as i64).contains(&current.pos.index);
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
    let first = Hop::dependency(instance.dependencies[path[0]].masks);
    let last = Hop::dependency(instance.dependencies[path[path.len() - 1]].masks);
    for window in path.windows(2) {
        let earlier = Hop::dependency(instance.dependencies[window[0]].masks);
        let later = Hop::dependency(instance.dependencies[window[1]].masks);
        if !earlier.connects(later) {
            return false;
        }
    }
    if producer != PassSide::Before && first.first_scope & previous.stage != previous.stage {
        return false;
    }
    if consumer != PassSide::After && last.second_scope & current.stage != current.stage {
        return false;
    }
    if producer != PassSide::Before && first.first_writes & previous.writes != previous.writes {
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
    last.second_access & current.reads == current.reads
}

fn flow_inflow(
    tracks: &BTreeMap<ObjectId, Track>,
    flows: &[crate::frame::DataFlow],
    edge: &ResourceEdge,
) -> bool {
    let Some(destination) = tracks.get(&edge.resource) else {
        return false;
    };
    let destination_intervals = destination.space.intervals(edge.span);
    if destination_intervals.is_empty() {
        return false;
    }
    for flow in flows {
        if flow.destination != edge.resource {
            continue;
        }
        let Some(source) = tracks.get(&flow.source) else {
            continue;
        };
        if flow.bytewise {
            let flow_destination = destination.space.intervals(flow.destination_span);
            for &(start, end) in &destination_intervals {
                for &(flow_start, flow_end) in &flow_destination {
                    let overlap_start = start.max(flow_start);
                    let overlap_end = end.min(flow_end);
                    if overlap_start >= overlap_end {
                        continue;
                    }
                    let source_start =
                        flow.source_offset + (overlap_start - flow.destination_offset);
                    let source_end = flow.source_offset + (overlap_end - flow.destination_offset);
                    if source.pollution(source_start, source_end) {
                        return true;
                    }
                }
            }
        } else {
            let overlap = destination
                .space
                .intervals(flow.destination_span)
                .iter()
                .any(|&(flow_start, flow_end)| {
                    destination_intervals
                        .iter()
                        .any(|&(start, end)| start < flow_end && flow_start < end)
                });
            if !overlap {
                continue;
            }
            if source
                .space
                .intervals(flow.source_span)
                .iter()
                .any(|&(start, end)| source.pollution(start, end))
            {
                return true;
            }
        }
    }
    false
}

fn spans_cover(spans: &[(u64, u64)], start: u64, end: u64) -> bool {
    let mut cursor = start;
    for &(span_start, span_end) in spans {
        if span_end <= cursor {
            continue;
        }
        if span_start > cursor {
            return false;
        }
        cursor = cursor.max(span_end);
        if cursor >= end {
            return true;
        }
    }
    cursor >= end
}

impl Track {
    fn new(space: Space) -> Self {
        let mut cells = BTreeMap::new();
        cells.insert(
            0,
            Cell {
                end: space.len(),
                writers: Vec::new(),
                readers: BTreeMap::new(),
                ambiguous: false,
                polluted: false,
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
            let mut spans: Vec<(u64, u64)> = self.space.intervals(point.span);
            spans.sort_unstable();
            spans.dedup();
            if spans.is_empty() {
                return;
            }
            self.transfers.push(TransferOp {
                pos: QueuePos {
                    queue: event.queue,
                    sequence: event.submission,
                    index: index as i64,
                },
                spans,
                source_family: ownership.source_family,
                destination_family: ownership.destination_family,
            });
        }
    }

    fn resolve_transfers(
        &mut self,
        families: &BTreeMap<u32, u32>,
        dependency: &dyn Fn(&TransferOp, &TransferOp) -> bool,
    ) {
        let mut pairs = Vec::new();
        for acquire in &self.transfers {
            let Some(family) = families.get(&acquire.pos.queue).copied() else {
                continue;
            };
            if family != acquire.destination_family {
                continue;
            }
            let mut releases = self
                .transfers
                .iter()
                .filter(|release| {
                    release.pos.key() < acquire.pos.key()
                        && release.source_family == acquire.source_family
                        && release.destination_family == acquire.destination_family
                        && release.spans == acquire.spans
                        && families.get(&release.pos.queue).copied() == Some(release.source_family)
                })
                .collect::<Vec<_>>();
            releases.sort_by_key(|release| release.pos.key());
            let Some(release) = releases
                .iter()
                .rev()
                .find(|release| dependency(release, acquire))
            else {
                continue;
            };
            pairs.push(TransferPair {
                release: (**release).clone(),
                acquire: acquire.clone(),
            });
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
        inflow: bool,
    ) {
        let access = Access {
            event: event.id.raw(),
            pos: QueuePos {
                queue: event.queue,
                sequence: event.submission,
                index: index as i64,
            },
            stage: access::expand_stage_mask(edge.detail.stage),
            reads: access::expand_access_mask(edge.detail.reads),
            writes: access::expand_access_mask(edge.detail.writes),
            pass: pass_attribution(events, index),
        };
        let drained_read = event.kind == crate::frame::EventKind::Snapshot
            && event.queue != HOST_QUEUE
            && !edge.access.writes();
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
                let mut previous_readers: Vec<Access> = Vec::new();
                for readers in cell.readers.values() {
                    previous_readers.extend(readers.iter().copied());
                }
                let mut cell_unresolved = false;
                let mut racing_writers: Vec<Access> = Vec::new();
                let mut racing_readers: Vec<Access> = Vec::new();
                for previous in &previous_writers {
                    if drained_read {
                        continue;
                    }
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
                            kind: match previous.pos.queue == HOST_QUEUE
                                || access.pos.queue == HOST_QUEUE
                            {
                                true => ConflictKind::Host,
                                false => match previous.pos.queue == access.pos.queue {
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
                                kind: match previous.pos.queue == HOST_QUEUE
                                    || access.pos.queue == HOST_QUEUE
                                {
                                    true => ConflictKind::Host,
                                    false => match previous.pos.queue == access.pos.queue {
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
                        let mut survivors = BTreeMap::new();
                        for reader in racing_readers {
                            record_read(&mut survivors, reader);
                        }
                        cell.readers = survivors;
                        cell.ambiguous = cell_unresolved;
                        cell.polluted = match cell_unresolved {
                            true => true,
                            false => inflow,
                        };
                    } else {
                        record_read(&mut cell.readers, access);
                        cell.ambiguous |= cell_unresolved;
                    }
                }
            }
        }
    }

    fn pollution(&self, start: u64, end: u64) -> bool {
        self.cells
            .range(start..end)
            .any(|(_, cell)| cell.ambiguous || cell.polluted)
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
                    polluted: cell.polluted,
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
            families.get(&previous.pos.queue).copied(),
            families.get(&current.pos.queue).copied(),
        ) else {
            return false;
        };
        self.pairs.iter().any(|pair| {
            pair.acquire.pos.queue == current.pos.queue
                && pair.acquire.source_family == previous_family
                && pair.acquire.destination_family == current_family
                && pair.release.pos.queue == previous.pos.queue
                && previous.pos.precedes(pair.release.pos)
                && pair.release.pos.key() < pair.acquire.pos.key()
                && pair.acquire.pos.precedes(current.pos)
                && spans_cover(&pair.release.spans, start, end)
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
        if previous.pos.key() == current.pos.key() {
            return false;
        }
        if Self::attachment_ordered(previous, current) {
            return false;
        }
        if previous.pos.queue == HOST_QUEUE || current.pos.queue == HOST_QUEUE {
            if previous.pos.queue == HOST_QUEUE && current.pos.queue == HOST_QUEUE {
                return false;
            }
            if previous.pos.queue == HOST_QUEUE {
                return previous.pos.sequence >= current.pos.sequence;
            }
            return !order.ordered_after_wait(previous.pos.sequence, current.pos.sequence);
        }
        if order.ordered(previous.pos.sequence, current.pos.sequence)
            || order.ordered(current.pos.sequence, previous.pos.sequence)
        {
            return false;
        }
        if previous.pos.queue != current.pos.queue {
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
            if !cell.ambiguous && !cell.polluted {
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

#[derive(Clone, Debug)]
pub(crate) enum FrontierEvent {
    DeviceSet {
        event: ObjectId,
        queue: u32,
        submission: u64,
        stage: u64,
    },
    HostSet {
        event: ObjectId,
        submission: u64,
    },
    DeviceReset {
        event: ObjectId,
        queue: u32,
        submission: u64,
    },
    HostReset {
        event: ObjectId,
        submission: u64,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct FrontierSignal {
    pub(crate) semaphore: ObjectId,
    pub(crate) sequence: u64,
    pub(crate) value: u64,
    pub(crate) queue: Option<u32>,
}

#[derive(Clone, Debug)]
pub(crate) struct FrontierRelease {
    pub(crate) resource: ObjectId,
    pub(crate) queue: u32,
    pub(crate) submission: u64,
    pub(crate) spans: Vec<(u64, u64)>,
    pub(crate) source_family: u32,
    pub(crate) destination_family: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct FrontierAccess {
    pub(crate) resource: ObjectId,
    pub(crate) queue: u32,
    pub(crate) sequence: u64,
    pub(crate) index: i64,
    pub(crate) spans: Vec<(u64, u64)>,
    pub(crate) stage: u64,
    pub(crate) reads: u64,
    pub(crate) writes: u64,
    pub(crate) write: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Frontier {
    pub(crate) signals: Vec<FrontierSignal>,
    pub(crate) events: Vec<FrontierEvent>,
    pub(crate) releases: Vec<FrontierRelease>,
    pub(crate) accesses: Vec<FrontierAccess>,
}

impl Frontier {
    fn of(capture: &Capture, frame: u32) -> Result<Self, crate::Error> {
        crate::frontier::collect(capture, frame)
    }
}

pub fn analyze(
    capture: &Capture,
    frame: u32,
    events: &[Event],
    warnings: &mut Vec<String>,
) -> Result<Vec<UnorderedSpan>, crate::Error> {
    validate_queue_order(events);
    let frontier = Frontier::of(capture, frame)?;
    let order = SubmissionOrder::build(capture, frame, events, &frontier, warnings);
    let pairings = event_pairings(events, &order, &frontier);
    let barriers = Barriers::build(capture, events, &pairings);
    let instances = pass_instances(capture, events);
    let families: BTreeMap<u32, u32> = capture
        .queues
        .values()
        .map(|info| (info.id, info.family))
        .collect();
    let mut tracks: BTreeMap<ObjectId, Track> = BTreeMap::new();
    for access in &frontier.accesses {
        let track = tracks
            .entry(access.resource)
            .or_insert_with(|| Track::new(space_of(capture, access.resource)));
        let previous = Access {
            event: 0,
            pos: QueuePos {
                queue: access.queue,
                sequence: access.sequence,
                index: access.index,
            },
            stage: access.stage,
            reads: access.reads,
            writes: access.writes,
            pass: None,
        };
        for &(start, end) in &access.spans {
            track.align(start, end);
            let covered: Vec<u64> = track.cells.range(start..end).map(|(key, _)| *key).collect();
            for key in covered {
                if let Some(cell) = track.cells.get_mut(&key) {
                    if access.write {
                        cell.writers = vec![previous];
                        cell.readers = BTreeMap::new();
                    } else {
                        record_read(&mut cell.readers, previous);
                    }
                    cell.ambiguous = false;
                    cell.polluted = false;
                }
            }
        }
    }
    for release in &frontier.releases {
        tracks
            .entry(release.resource)
            .or_insert_with(|| Track::new(space_of(capture, release.resource)))
            .transfers
            .push(TransferOp {
                pos: QueuePos {
                    queue: release.queue,
                    sequence: release.submission,
                    index: -1,
                },
                spans: release.spans.clone(),
                source_family: release.source_family,
                destination_family: release.destination_family,
            });
    }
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
    let dependency = |release: &TransferOp, acquire: &TransferOp| -> bool {
        match release.pos.queue == acquire.pos.queue {
            true => {
                release.pos.key() < acquire.pos.key()
                    && (barriers.execution_proves(
                        Access::execution(release.pos),
                        Access::execution(acquire.pos),
                    ) || release.pos.index < 0)
            }
            false => order.ordered(release.pos.sequence, acquire.pos.sequence),
        }
    };
    for track in tracks.values_mut() {
        track.resolve_transfers(&families, &dependency);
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
        for edge in event.edges.iter().filter(|edge| !edge.access.writes()) {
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
                    false,
                );
        }
        let write_edges: Vec<&ResourceEdge> = event
            .edges
            .iter()
            .filter(|edge| edge.access.writes() && !edge.resource.is_none())
            .collect();
        let mut inflows: Vec<bool> = Vec::with_capacity(write_edges.len());
        for edge in &write_edges {
            inflows.push(flow_inflow(&tracks, event.flows.as_slice(), edge));
        }
        for (edge, inflow) in write_edges.into_iter().zip(inflows) {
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
                    inflow,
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
    Ok(spans)
}

fn describe(conflict: &Conflict, resource: ObjectId, place: &str) -> String {
    match conflict.kind {
        ConflictKind::SameQueue => format!(
            "event {} and event {} both access resource #{} at {place} on queue {} with no synchronization chain covering the access types between them, so the content there is undefined and replay cannot prove it",
            conflict.earlier.event,
            conflict.later.event,
            resource.raw(),
            conflict.later.pos.queue
        ),
        ConflictKind::CrossQueue => format!(
            "event {} on queue {} and event {} on queue {} both access resource #{} at {place} with no semaphore chain ordering the two submissions, so the capture only reflects one possible interleaving and replay cannot prove it",
            conflict.earlier.event,
            conflict.earlier.pos.queue,
            conflict.later.event,
            conflict.later.pos.queue,
            resource.raw()
        ),
        ConflictKind::Host => {
            let (host, device) = match conflict.earlier.pos.queue == HOST_QUEUE {
                true => (conflict.earlier, conflict.later),
                false => (conflict.later, conflict.earlier),
            };
            format!(
                "host event {} and event {} on queue {} both access resource #{} at {place} with no host synchronization recorded between them, so the capture only reflects one possible interleaving and replay cannot prove it",
                host.event,
                device.event,
                device.pos.queue,
                resource.raw()
            )
        }
    }
}

pub(crate) fn space_of(capture: &Capture, resource: ObjectId) -> Space {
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
            Space::image(
                u64::from(image.mip_levels),
                u64::from(image.array_layers),
                aspects,
            )
        }
        _ => Space::Opaque,
    }
}

const ORDER_CACHE_LIMIT: usize = 1 << 16;

struct ReachScratch {
    marks: Vec<u32>,
    epoch: u32,
    stack: Vec<usize>,
}

impl ReachScratch {
    fn new(size: usize) -> ReachScratch {
        ReachScratch {
            marks: vec![0; size],
            epoch: 0,
            stack: Vec::new(),
        }
    }

    fn reaches(&mut self, successors: &[Vec<usize>], from: usize, to: usize) -> bool {
        if from == to {
            return false;
        }
        if self.marks.len() != successors.len() {
            self.marks.resize(successors.len(), 0);
        }
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.marks.fill(0);
            self.epoch = 1;
        }
        let epoch = self.epoch;
        self.stack.clear();
        self.stack.push(from);
        self.marks[from] = epoch;
        while let Some(node) = self.stack.pop() {
            for &next in &successors[node] {
                if next == to {
                    return true;
                }
                if self.marks[next] != epoch {
                    self.marks[next] = epoch;
                    self.stack.push(next);
                }
            }
        }
        false
    }
}

struct SubmissionOrder {
    index_of: BTreeMap<u64, usize>,
    successors: Vec<Vec<usize>>,
    rank: Vec<u32>,
    acyclic: bool,
    scratch: std::cell::RefCell<ReachScratch>,
    cache: std::cell::RefCell<BTreeMap<(usize, usize), bool>>,
    host_coverage: BTreeMap<u64, u64>,
}

struct Lattice {
    index_of: BTreeMap<u64, usize>,
    successors: Vec<Vec<usize>>,
    scratch: ReachScratch,
}

impl Lattice {
    fn new(index_of: BTreeMap<u64, usize>) -> Lattice {
        let size = index_of.len();
        Lattice {
            index_of,
            successors: vec![Vec::new(); size],
            scratch: ReachScratch::new(size),
        }
    }

    fn indices(&self, producer: u64, consumer: u64) -> Option<(usize, usize)> {
        match (self.index_of.get(&producer), self.index_of.get(&consumer)) {
            (Some(&from), Some(&to)) if from != to => Some((from, to)),
            _ => None,
        }
    }

    fn insert(&mut self, producer: u64, consumer: u64) {
        let Some((from, to)) = self.indices(producer, consumer) else {
            return;
        };
        if self.successors[from].contains(&to) {
            return;
        }
        if self.scratch.reaches(&self.successors, to, from) {
            return;
        }
        self.successors[from].push(to);
    }

    fn insert_forward(&mut self, producer: u64, consumer: u64) {
        let Some((from, to)) = self.indices(producer, consumer) else {
            return;
        };
        if !self.successors[from].contains(&to) {
            self.successors[from].push(to);
        }
    }

    fn has_edge(&self, producer: u64, consumer: u64) -> bool {
        match self.indices(producer, consumer) {
            Some((from, to)) => self.successors[from].contains(&to),
            None => false,
        }
    }

    fn ordered(&mut self, producer: u64, consumer: u64) -> bool {
        match self.indices(producer, consumer) {
            Some((from, to)) => self.scratch.reaches(&self.successors, from, to),
            None => false,
        }
    }

    fn topological_order(&self) -> Option<Vec<usize>> {
        let mut indegree: Vec<usize> = vec![0; self.successors.len()];
        for row in &self.successors {
            for &successor in row {
                indegree[successor] += 1;
            }
        }
        let mut queue: std::collections::VecDeque<usize> = indegree
            .iter()
            .enumerate()
            .filter(|(_, degree)| **degree == 0)
            .map(|(node, _)| node)
            .collect();
        let mut order = Vec::with_capacity(self.successors.len());
        while let Some(node) = queue.pop_front() {
            order.push(node);
            for &successor in &self.successors[node] {
                indegree[successor] -= 1;
                if indegree[successor] == 0 {
                    queue.push_back(successor);
                }
            }
        }
        match order.len() == self.successors.len() {
            true => Some(order),
            false => None,
        }
    }
}

impl SubmissionOrder {
    fn build(
        capture: &Capture,
        frame: u32,
        events: &[Event],
        frontier: &Frontier,
        warnings: &mut Vec<String>,
    ) -> Self {
        let submissions: Vec<&Submission> = capture
            .frame_ops_for(frame)
            .filter_map(|operation| match operation {
                FrameOp::Submit(submission) => Some(submission),
                _ => None,
            })
            .collect();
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
        nodes.extend(frontier.signals.iter().map(|signal| signal.sequence));
        nodes.extend(frontier.events.iter().map(|state| match state {
            FrontierEvent::DeviceSet { submission, .. }
            | FrontierEvent::HostSet { submission, .. }
            | FrontierEvent::DeviceReset { submission, .. }
            | FrontierEvent::HostReset { submission, .. } => *submission,
        }));
        nodes.extend(frontier.releases.iter().map(|release| release.submission));
        nodes.extend(frontier.accesses.iter().map(|access| access.sequence));
        nodes.sort_unstable();
        nodes.dedup();
        let mut lattice = Lattice::new(
            nodes
                .iter()
                .enumerate()
                .map(|(index, sequence)| (*sequence, index))
                .collect(),
        );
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
                FrameOp::SparseBind(bind) => {
                    for signal in &bind.signals {
                        signals
                            .entry(signal.semaphore)
                            .or_default()
                            .push((bind.sequence, signal.value));
                    }
                    for wait in &bind.waits {
                        waits.push((bind.sequence, wait.semaphore, wait.value));
                    }
                }
                FrameOp::HostWrite(_)
                | FrameOp::EventStates(_)
                | FrameOp::HostImage(_)
                | FrameOp::QueryPoolReset(_) => {}
            }
        }
        for signal in &frontier.signals {
            signals
                .entry(signal.semaphore)
                .or_default()
                .push((signal.sequence, signal.value));
        }
        let mut submission_queue: BTreeMap<u64, u32> = BTreeMap::new();
        for submission in &submissions {
            submission_queue.insert(submission.sequence, submission.queue);
        }
        for operation in capture.frame_ops_for(frame) {
            if let FrameOp::SparseBind(bind) = operation {
                submission_queue.insert(bind.sequence, bind.queue);
            }
        }
        for signal in &frontier.signals {
            submission_queue
                .entry(signal.sequence)
                .or_insert_with(|| signal.queue.unwrap_or(u32::MAX));
        }
        for access in &frontier.accesses {
            submission_queue
                .entry(access.sequence)
                .or_insert(access.queue);
        }
        for state in &frontier.events {
            let (sequence, queue) = match state {
                FrontierEvent::DeviceSet {
                    submission, queue, ..
                }
                | FrontierEvent::DeviceReset {
                    submission, queue, ..
                } => (*submission, Some(*queue)),
                FrontierEvent::HostSet { submission, .. }
                | FrontierEvent::HostReset { submission, .. } => (*submission, None),
            };
            submission_queue
                .entry(sequence)
                .or_insert_with(|| queue.unwrap_or(u32::MAX));
        }
        let queue_of = |sequence: u64| -> Option<u32> {
            submission_queue
                .get(&sequence)
                .copied()
                .filter(|queue| *queue != u32::MAX)
        };
        let mut waits_with_queue: Vec<(u64, ObjectId, u64, Option<u32>)> = waits
            .iter()
            .map(|(consumer, semaphore, value)| {
                (*consumer, *semaphore, *value, queue_of(*consumer))
            })
            .collect();
        waits_with_queue.sort_unstable();

        let frame_sequences: std::collections::BTreeSet<u64> = capture
            .frame_ops_for(frame)
            .map(FrameOp::sequence)
            .collect();
        {
            let mut by_queue: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
            for (sequence, queue) in &submission_queue {
                if *queue != u32::MAX {
                    by_queue.entry(*queue).or_default().push(*sequence);
                }
            }
            for sequences in by_queue.values_mut() {
                sequences.sort_unstable();
                sequences.dedup();
                for window in sequences.windows(2) {
                    lattice.insert_forward(window[0], window[1]);
                }
            }
            let frontier_sequences: Vec<u64> = submission_queue
                .keys()
                .copied()
                .filter(|sequence| !frame_sequences.contains(sequence))
                .collect();
            for frontier_sequence in frontier_sequences {
                let Some(frontier_queue) = queue_of(frontier_sequence) else {
                    continue;
                };
                for frame_sequence in &frame_sequences {
                    if frontier_sequence < *frame_sequence
                        && queue_of(*frame_sequence) == Some(frontier_queue)
                    {
                        lattice.insert_forward(frontier_sequence, *frame_sequence);
                    }
                }
            }
        }
        struct WaitDemand {
            consumer: u64,
            consumer_queue: Option<u32>,
            semaphore: ObjectId,
            value: u64,
            cross_fallback: Vec<u64>,
            satisfied: bool,
            latest_sound: bool,
        }
        let mut demands: Vec<WaitDemand> = Vec::new();
        let mut consumed: BTreeMap<ObjectId, std::collections::BTreeSet<u64>> = BTreeMap::new();
        for &(consumer, semaphore, value, consumer_queue) in &waits_with_queue {
            let Some(candidates) = signals.get(&semaphore) else {
                continue;
            };
            let is_timeline = timeline.contains(&semaphore);
            let mut trivial: Vec<u64> = Vec::new();
            let mut fallback: Vec<u64> = Vec::new();
            for (producer, signal_value) in candidates {
                if is_timeline && *signal_value < value {
                    continue;
                }
                if lattice.has_edge(*producer, consumer) || trivial.contains(producer) {
                    continue;
                }
                if !is_timeline
                    && consumed
                        .get(&semaphore)
                        .is_some_and(|used| used.contains(producer))
                {
                    continue;
                }
                let producer_queue = queue_of(*producer);
                let host_producer = producer_queue.is_none();
                let same_queue = consumer_queue.is_some() && producer_queue == consumer_queue;
                if (same_queue || host_producer) && *producer < consumer {
                    trivial.push(*producer);
                } else if !fallback.contains(producer) {
                    fallback.push(*producer);
                }
            }
            trivial.sort_unstable();
            trivial.dedup();
            let had_trivial = !trivial.is_empty();
            if is_timeline {
                for producer in trivial {
                    lattice.insert(producer, consumer);
                }
            } else if let Some(earliest) = trivial.into_iter().min() {
                lattice.insert(earliest, consumer);
                consumed.entry(semaphore).or_default().insert(earliest);
            }
            demands.push(WaitDemand {
                consumer,
                consumer_queue,
                semaphore,
                value,
                cross_fallback: fallback,
                satisfied: had_trivial,
                latest_sound: is_timeline,
            });
        }
        for demand in demands.iter_mut() {
            let consumer = demand.consumer;
            let consumer_queue = demand.consumer_queue;
            let Some(candidates) = signals.get(&demand.semaphore) else {
                continue;
            };
            let is_timeline = timeline.contains(&demand.semaphore);
            for (producer, signal_value) in candidates {
                if is_timeline && *signal_value < demand.value {
                    continue;
                }
                if lattice.has_edge(*producer, consumer) {
                    continue;
                }
                if *producer == consumer {
                    continue;
                }
                let cross = match (consumer_queue, queue_of(*producer)) {
                    (Some(consumer_queue), Some(producer_queue)) => {
                        producer_queue != consumer_queue
                    }
                    _ => false,
                };
                if !cross {
                    continue;
                }
                if lattice.ordered(*producer, consumer) {
                    lattice.insert(*producer, consumer);
                    demand.satisfied = true;
                }
            }
        }
        for demand in &demands {
            if demand.satisfied || demand.cross_fallback.is_empty() {
                continue;
            }
            if demand.cross_fallback.len() == 1 {
                lattice.insert(demand.cross_fallback[0], demand.consumer);
                continue;
            }
            if !demand.latest_sound {
                let remaining: Vec<u64> = demand
                    .cross_fallback
                    .iter()
                    .copied()
                    .filter(|producer| {
                        !consumed
                            .get(&demand.semaphore)
                            .is_some_and(|used| used.contains(producer))
                    })
                    .collect();
                if remaining.len() == 1 {
                    lattice.insert(remaining[0], demand.consumer);
                }
                continue;
            }
            let Some(&latest) = demand.cross_fallback.iter().max() else {
                continue;
            };
            if demand
                .cross_fallback
                .iter()
                .filter(|producer| **producer == latest)
                .count()
                == 1
            {
                lattice.insert(latest, demand.consumer);
            }
        }
        let mut host_coverage: BTreeMap<u64, u64> = BTreeMap::new();
        {
            let mut covers = |submission: u64, wait: u64| {
                host_coverage
                    .entry(submission)
                    .and_modify(|covered| *covered = (*covered).min(wait))
                    .or_insert(wait);
            };
            let mut fence_signals: BTreeMap<ObjectId, Vec<u64>> = BTreeMap::new();
            for operation in &capture.frame_ops {
                let FrameOp::Submit(submission) = operation else {
                    continue;
                };
                fence_signals
                    .entry(submission.fence)
                    .or_default()
                    .push(submission.sequence);
            }
            for sequences in fence_signals.values_mut() {
                sequences.sort_unstable();
                sequences.dedup();
            }
            let fence_armed = |fence: ObjectId, before: u64| -> Option<u64> {
                let sequences = fence_signals.get(&fence)?;
                let count = sequences.partition_point(|sequence| *sequence < before);
                sequences.get(count.checked_sub(1)?).copied()
            };
            for operation in capture.frame_ops_for(frame) {
                let FrameOp::HostEvent(event) = operation else {
                    continue;
                };
                match &event.kind {
                    lampas_model::vulkan::HostEventKind::QueueIdle { queue } => {
                        for (&sequence, &submission_queue_id) in &submission_queue {
                            if submission_queue_id == *queue && sequence < event.sequence {
                                covers(sequence, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::FenceWait { fences, .. } => {
                        for fence in fences {
                            if let Some(armed) = fence_armed(*fence, event.sequence) {
                                covers(armed, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::FenceReset { fences } => {
                        for fence in fences {
                            if let Some(armed) = fence_armed(*fence, event.sequence) {
                                covers(armed, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::SemaphoreWait { semaphores } => {
                        for (semaphore, value) in semaphores {
                            if !timeline.contains(semaphore) {
                                if let Some(candidates) = signals.get(semaphore)
                                    && let Some(earliest) = candidates
                                        .iter()
                                        .map(|(producer, _)| *producer)
                                        .filter(|producer| {
                                            *producer < event.sequence
                                                && !consumed
                                                    .get(semaphore)
                                                    .is_some_and(|used| used.contains(producer))
                                        })
                                        .min()
                                {
                                    consumed.entry(*semaphore).or_default().insert(earliest);
                                    covers(earliest, event.sequence);
                                    if let Some(producer_queue) = queue_of(earliest) {
                                        for (&sequence, &submission_queue_id) in &submission_queue {
                                            if submission_queue_id == producer_queue
                                                && sequence <= earliest
                                            {
                                                covers(sequence, event.sequence);
                                            }
                                        }
                                    }
                                }
                                continue;
                            }
                            let candidates: Vec<(u64, u32)> = signals
                                .get(semaphore)
                                .map(|list| {
                                    list.iter()
                                        .filter(|(producer, signal_value)| {
                                            *signal_value >= *value && *producer < event.sequence
                                        })
                                        .filter_map(|(producer, _)| {
                                            queue_of(*producer).map(|queue| (*producer, queue))
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            if candidates.is_empty() {
                                continue;
                            }
                            let queues: std::collections::BTreeSet<u32> =
                                candidates.iter().map(|(_, queue)| *queue).collect();
                            if queues.len() == 1 {
                                let queue = queues.iter().next().copied().unwrap_or(u32::MAX);
                                let satisfier = candidates
                                    .iter()
                                    .map(|(sequence, _)| *sequence)
                                    .min()
                                    .unwrap_or(0);
                                for (&sequence, &submission_queue_id) in &submission_queue {
                                    if submission_queue_id == queue && sequence <= satisfier {
                                        covers(sequence, event.sequence);
                                    }
                                }
                            } else {
                                for (&sequence, &submission_queue_id) in &submission_queue {
                                    if queue_of(sequence) != Some(submission_queue_id) {
                                        continue;
                                    }
                                    let before_all = candidates.iter().all(|(candidate, _)| {
                                        lattice.ordered(sequence, *candidate)
                                    });
                                    if before_all {
                                        covers(sequence, event.sequence);
                                    }
                                }
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::EventWait { event: target } => {
                        let mut latest: Option<(u64, bool, Option<u32>)> = None;
                        let mut consider = |sequence: u64, set: bool, queue: Option<u32>| {
                            if sequence < event.sequence
                                && latest.is_none_or(|(current, _, _)| sequence > current)
                            {
                                latest = Some((sequence, set, queue));
                            }
                        };
                        for state in &frontier.events {
                            match state {
                                FrontierEvent::DeviceSet {
                                    event: produced,
                                    queue,
                                    submission,
                                    ..
                                } if produced == target => {
                                    consider(*submission, true, Some(*queue));
                                }
                                FrontierEvent::DeviceReset {
                                    event: produced,
                                    queue,
                                    submission,
                                } if produced == target => {
                                    consider(*submission, false, Some(*queue));
                                }
                                FrontierEvent::HostSet {
                                    event: produced,
                                    submission,
                                } if produced == target => {
                                    consider(*submission, true, None);
                                }
                                FrontierEvent::HostReset {
                                    event: produced,
                                    submission,
                                } if produced == target => {
                                    consider(*submission, false, None);
                                }
                                _ => {}
                            }
                        }
                        for item in events {
                            match &item.device_event {
                                Some(DeviceEvent::Set {
                                    event: produced, ..
                                }) if produced == target => {
                                    consider(item.submission, true, Some(item.queue));
                                }
                                Some(DeviceEvent::Reset {
                                    event: produced, ..
                                }) if produced == target => {
                                    consider(item.submission, false, Some(item.queue));
                                }
                                Some(DeviceEvent::HostSet { event: produced })
                                    if produced == target =>
                                {
                                    consider(item.submission, true, None);
                                }
                                Some(DeviceEvent::HostReset { event: produced })
                                    if produced == target =>
                                {
                                    consider(item.submission, false, None);
                                }
                                _ => {}
                            }
                        }
                        if let Some((sequence, true, queue)) = latest {
                            covers(sequence, event.sequence);
                            if let Some(queue_id) = queue {
                                for (&covered, &submission_queue_id) in &submission_queue {
                                    if submission_queue_id == queue_id && covered <= sequence {
                                        covers(covered, event.sequence);
                                    }
                                }
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::Event { .. }
                    | lampas_model::vulkan::HostEventKind::SemaphoreSignal { .. } => {}
                }
            }
        }
        let (rank, acyclic) = match lattice.topological_order() {
            Some(order) => {
                let mut rank = vec![0u32; order.len()];
                for (position, node) in order.iter().enumerate() {
                    rank[*node] = u32::try_from(position).unwrap_or(u32::MAX);
                }
                (rank, true)
            }
            None => {
                warnings.push(
                    "submission ordering edges form a cycle, so the hazard analysis cannot trust any inferred ordering for this frame and reports every overlap as unproven"
                        .to_owned(),
                );
                (vec![0u32; lattice.successors.len()], false)
            }
        };
        let size = lattice.successors.len();
        Self {
            index_of: lattice.index_of,
            successors: lattice.successors,
            rank,
            acyclic,
            scratch: std::cell::RefCell::new(ReachScratch::new(size)),
            cache: std::cell::RefCell::new(BTreeMap::new()),
            host_coverage,
        }
    }

    fn ordered_after_wait(&self, producer: u64, consumer: u64) -> bool {
        self.host_coverage
            .get(&producer)
            .is_some_and(|wait| *wait < consumer)
    }

    fn ordered(&self, producer: u64, consumer: u64) -> bool {
        if producer == consumer || !self.acyclic {
            return false;
        }
        let (Some(&from), Some(&to)) = (self.index_of.get(&producer), self.index_of.get(&consumer))
        else {
            return false;
        };
        if from == to || self.rank[from] >= self.rank[to] {
            return false;
        }
        if let Some(&hit) = self.cache.borrow().get(&(from, to)) {
            return hit;
        }
        let reached = self
            .scratch
            .borrow_mut()
            .reaches(&self.successors, from, to);
        let mut cache = self.cache.borrow_mut();
        if cache.len() >= ORDER_CACHE_LIMIT {
            cache.clear();
        }
        cache.insert((from, to), reached);
        reached
    }
}
