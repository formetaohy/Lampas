use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use ash::vk::{self, Handle};

pub struct Timeline {
    pub semaphore: vk::Semaphore,
    high_water: AtomicU64,
}

impl Timeline {
    pub fn allocate(&self) -> u64 {
        self.high_water.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn high_water(&self) -> u64 {
        self.high_water.load(Ordering::Acquire)
    }
}

pub struct QueueSync {
    pub work: Arc<Timeline>,
    pub copies: Arc<Timeline>,
}

pub fn create_semaphore(device: &ash::Device) -> Option<vk::Semaphore> {
    let mut type_info = vk::SemaphoreTypeCreateInfo::default()
        .semaphore_type(vk::SemaphoreType::TIMELINE)
        .initial_value(0);
    let info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
    unsafe { device.create_semaphore(&info, None) }.ok()
}

pub fn attach(device: vk::Device, ash_device: &Arc<ash::Device>) -> Option<Arc<QueueSync>> {
    let work = create_semaphore(ash_device)?;
    let copies = match create_semaphore(ash_device) {
        Some(semaphore) => semaphore,
        None => {
            unsafe { ash_device.destroy_semaphore(work, None) };
            return None;
        }
    };
    let _ = device;
    Some(Arc::new(QueueSync {
        work: Arc::new(Timeline {
            semaphore: work,
            high_water: AtomicU64::new(0),
        }),
        copies: Arc::new(Timeline {
            semaphore: copies,
            high_water: AtomicU64::new(0),
        }),
    }))
}

pub fn detach(device: &ash::Device, sync: &QueueSync) {
    unsafe {
        device.destroy_semaphore(sync.work.semaphore, None);
        device.destroy_semaphore(sync.copies.semaphore, None);
    }
}

pub struct DeviceSync {
    timeline: AtomicBool,
    drained: AtomicBool,
}

impl DeviceSync {
    pub fn new(timeline: bool) -> Self {
        Self {
            timeline: AtomicBool::new(timeline),
            drained: AtomicBool::new(false),
        }
    }

    pub fn timeline(&self) -> bool {
        self.timeline.load(Ordering::Acquire)
    }

    pub fn downgrade(&self) {
        self.timeline.store(false, Ordering::Release);
    }

    pub fn needs_drain(&self) -> bool {
        self.timeline() && !self.drained.load(Ordering::Acquire)
    }

    pub fn mark_drained(&self) {
        self.drained.store(true, Ordering::Release);
    }

    pub fn reset(&self) {
        self.drained.store(false, Ordering::Release);
    }
}

struct BatchChain {
    keep: Vec<vk::BaseInStructure<'static>>,
    rest: *const std::ffi::c_void,
    timeline: Option<(Vec<u64>, Vec<u64>)>,
}

fn batch_chain(p_next: *const std::ffi::c_void) -> Result<BatchChain, ()> {
    let mut keep: Vec<vk::BaseInStructure<'static>> = Vec::new();
    let mut timeline = None;
    let mut current = p_next;
    while !current.is_null() {
        let node = unsafe { &*(current as *const vk::BaseInStructure<'_>) };
        if node.s_type == vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO {
            if timeline.is_some() {
                return Err(());
            }
            let info = unsafe { &*(current as *const vk::TimelineSemaphoreSubmitInfo<'_>) };
            timeline = Some((
                u64_values(
                    info.p_wait_semaphore_values,
                    info.wait_semaphore_value_count,
                ),
                u64_values(
                    info.p_signal_semaphore_values,
                    info.signal_semaphore_value_count,
                ),
            ));
        } else {
            let mut header: vk::BaseInStructure<'static> =
                unsafe { std::ptr::read(current as *const vk::BaseInStructure<'static>) };
            header.p_next = std::ptr::null_mut();
            keep.push(header);
        }
        current = node.p_next as *const std::ffi::c_void;
    }
    for index in 0..keep.len().saturating_sub(1) {
        let (head, tail) = keep.split_at_mut(index + 1);
        head[index].p_next = (tail.first_mut().expect("lampas chained node")
            as *mut vk::BaseInStructure<'static>)
            .cast();
    }
    let rest = match keep.first() {
        Some(first) => std::ptr::from_ref(first).cast::<std::ffi::c_void>(),
        None => std::ptr::null(),
    };
    Ok(BatchChain {
        keep,
        rest,
        timeline,
    })
}

fn u64_values(pointer: *const u64, count: u32) -> Vec<u64> {
    if pointer.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(pointer, count as usize) }.to_vec()
}

struct LegacyBatch {
    keep: Vec<vk::BaseInStructure<'static>>,
    waits: Vec<vk::Semaphore>,
    masks: Vec<vk::PipelineStageFlags>,
    signals: Vec<vk::Semaphore>,
    wait_values: Vec<u64>,
    signal_values: Vec<u64>,
    timeline: Box<vk::TimelineSemaphoreSubmitInfo<'static>>,
    info: Box<vk::SubmitInfo<'static>>,
}

pub struct InjectedSubmits {
    batches: Vec<LegacyBatch>,
    infos: Vec<vk::SubmitInfo<'static>>,
}

impl InjectedSubmits {
    pub fn infos(&self) -> &[vk::SubmitInfo<'static>] {
        debug_assert_eq!(self.batches.len(), self.infos.len());
        for batch in &self.batches {
            let head = batch
                .keep
                .first()
                .map(|node| std::ptr::from_ref(node).cast::<std::ffi::c_void>())
                .unwrap_or(std::ptr::null());
            debug_assert_eq!(
                batch.timeline.p_next, head,
                "the injected timeline chain reaches every preserved structure"
            );
            debug_assert_eq!(
                batch.timeline.wait_semaphore_value_count as usize,
                batch.wait_values.len(),
                "timeline value count matches the wait storage it points into"
            );
            debug_assert_eq!(
                batch.masks.len(),
                batch.waits.len(),
                "every injected wait carries a stage mask"
            );
            debug_assert_eq!(
                batch.signals.len(),
                batch.signal_values.len(),
                "every signal carries a timeline value"
            );
            debug_assert_eq!(
                batch.wait_values.len(),
                batch.waits.len(),
                "every wait carries a timeline value"
            );
        }
        &self.infos
    }

    pub fn valid(submits: &[vk::SubmitInfo<'_>]) -> bool {
        submits
            .iter()
            .all(|submit| batch_chain(submit.p_next).is_ok())
    }

    pub fn build(
        submits: &[vk::SubmitInfo<'_>],
        wait: &[(vk::Semaphore, u64)],
        signal: Option<(vk::Semaphore, u64)>,
    ) -> Option<Self> {
        let mut batches = Vec::with_capacity(submits.len());
        for submit in submits {
            let chain = batch_chain(submit.p_next).ok()?;
            let app_waits = if submit.p_wait_semaphores.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        submit.p_wait_semaphores,
                        submit.wait_semaphore_count as usize,
                    )
                }
                .to_vec()
            };
            let app_masks = if submit.p_wait_dst_stage_mask.is_null() {
                vec![vk::PipelineStageFlags::empty(); app_waits.len()]
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        submit.p_wait_dst_stage_mask,
                        submit.wait_semaphore_count as usize,
                    )
                }
                .to_vec()
            };
            let app_signals = if submit.p_signal_semaphores.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        submit.p_signal_semaphores,
                        submit.signal_semaphore_count as usize,
                    )
                }
                .to_vec()
            };
            let (app_wait_values, app_signal_values) = chain
                .timeline
                .clone()
                .unwrap_or_else(|| (Vec::new(), Vec::new()));
            let mut waits = app_waits;
            let mut masks = app_masks;
            let mut signals = app_signals;
            let mut wait_values: Vec<u64> = (0..waits.len())
                .map(|index| app_wait_values.get(index).copied().unwrap_or(0))
                .collect();
            let mut signal_values: Vec<u64> = (0..signals.len())
                .map(|index| app_signal_values.get(index).copied().unwrap_or(0))
                .collect();
            for (semaphore, value) in wait {
                waits.push(*semaphore);
                masks.push(vk::PipelineStageFlags::ALL_COMMANDS);
                wait_values.push(*value);
            }
            if let Some((semaphore, value)) = signal {
                signals.push(semaphore);
                signal_values.push(value);
            }
            let mut timeline = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&wait_values)
                .signal_semaphore_values(&signal_values);
            timeline.p_next = chain.rest;
            let timeline: vk::TimelineSemaphoreSubmitInfo<'static> = unsafe {
                std::mem::transmute::<
                    vk::TimelineSemaphoreSubmitInfo<'_>,
                    vk::TimelineSemaphoreSubmitInfo<'static>,
                >(timeline)
            };
            let mut timeline = Box::new(timeline);
            timeline.wait_semaphore_value_count = wait_values.len() as u32;
            timeline.p_wait_semaphore_values = wait_values.as_ptr();
            timeline.signal_semaphore_value_count = signal_values.len() as u32;
            timeline.p_signal_semaphore_values = signal_values.as_ptr();
            let mut info = vk::SubmitInfo {
                s_type: vk::StructureType::SUBMIT_INFO,
                p_next: std::ptr::null(),
                wait_semaphore_count: waits.len() as u32,
                p_wait_semaphores: waits.as_ptr(),
                p_wait_dst_stage_mask: masks.as_ptr(),
                command_buffer_count: submit.command_buffer_count,
                p_command_buffers: submit.p_command_buffers,
                signal_semaphore_count: signals.len() as u32,
                p_signal_semaphores: signals.as_ptr(),
                _marker: std::marker::PhantomData,
            };
            info.p_next = (timeline.as_ref() as *const vk::TimelineSemaphoreSubmitInfo<'static>)
                .cast::<std::ffi::c_void>();
            batches.push(LegacyBatch {
                keep: chain.keep,
                waits,
                masks,
                signals,
                wait_values,
                signal_values,
                timeline,
                info: Box::new(info),
            });
        }
        let infos: Vec<vk::SubmitInfo<'static>> = batches.iter().map(|batch| *batch.info).collect();
        Some(Self { batches, infos })
    }
}

struct ExtendedBatch {
    wait_infos: Vec<vk::SemaphoreSubmitInfo<'static>>,
    signal_infos: Vec<vk::SemaphoreSubmitInfo<'static>>,
    info: Box<vk::SubmitInfo2<'static>>,
}

pub struct InjectedSubmits2 {
    batches: Vec<ExtendedBatch>,
    infos: Vec<vk::SubmitInfo2<'static>>,
}

impl InjectedSubmits2 {
    pub fn infos(&self) -> &[vk::SubmitInfo2<'static>] {
        debug_assert_eq!(self.batches.len(), self.infos.len());
        for batch in &self.batches {
            debug_assert!(
                batch
                    .wait_infos
                    .iter()
                    .all(|info| !info.semaphore.is_null()),
                "injected waits name live semaphores"
            );
            debug_assert!(
                batch
                    .signal_infos
                    .iter()
                    .all(|info| !info.semaphore.is_null()),
                "injected signals name live semaphores"
            );
        }
        &self.infos
    }

    pub fn build(
        submits: &[vk::SubmitInfo2<'_>],
        wait: &[(vk::Semaphore, u64)],
        signal: Option<(vk::Semaphore, u64)>,
    ) -> Self {
        let mut batches = Vec::with_capacity(submits.len());
        for submit in submits {
            let mut wait_infos: Vec<vk::SemaphoreSubmitInfo<'static>> = Vec::new();
            if !submit.p_wait_semaphore_infos.is_null() {
                for entry in unsafe {
                    std::slice::from_raw_parts(
                        submit.p_wait_semaphore_infos,
                        submit.wait_semaphore_info_count as usize,
                    )
                } {
                    wait_infos.push(unsafe {
                        std::mem::transmute::<
                            vk::SemaphoreSubmitInfo<'_>,
                            vk::SemaphoreSubmitInfo<'static>,
                        >(*entry)
                    });
                }
            }
            for (semaphore, value) in wait {
                wait_infos.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(*semaphore)
                        .value(*value)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
            let mut signal_infos: Vec<vk::SemaphoreSubmitInfo<'static>> = Vec::new();
            if !submit.p_signal_semaphore_infos.is_null() {
                for entry in unsafe {
                    std::slice::from_raw_parts(
                        submit.p_signal_semaphore_infos,
                        submit.signal_semaphore_info_count as usize,
                    )
                } {
                    signal_infos.push(unsafe {
                        std::mem::transmute::<
                            vk::SemaphoreSubmitInfo<'_>,
                            vk::SemaphoreSubmitInfo<'static>,
                        >(*entry)
                    });
                }
            }
            if let Some((semaphore, value)) = signal {
                signal_infos.push(
                    vk::SemaphoreSubmitInfo::default()
                        .semaphore(semaphore)
                        .value(value)
                        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS),
                );
            }
            let info = vk::SubmitInfo2 {
                s_type: vk::StructureType::SUBMIT_INFO_2,
                p_next: submit.p_next,
                flags: submit.flags,
                wait_semaphore_info_count: wait_infos.len() as u32,
                p_wait_semaphore_infos: wait_infos.as_ptr(),
                command_buffer_info_count: submit.command_buffer_info_count,
                p_command_buffer_infos: submit.p_command_buffer_infos,
                signal_semaphore_info_count: signal_infos.len() as u32,
                p_signal_semaphore_infos: signal_infos.as_ptr(),
                _marker: std::marker::PhantomData,
            };
            let info = unsafe {
                std::mem::transmute::<vk::SubmitInfo2<'_>, vk::SubmitInfo2<'static>>(info)
            };
            batches.push(ExtendedBatch {
                wait_infos,
                signal_infos,
                info: Box::new(info),
            });
        }
        let infos: Vec<vk::SubmitInfo2<'static>> =
            batches.iter().map(|batch| *batch.info).collect();
        Self { batches, infos }
    }
}
