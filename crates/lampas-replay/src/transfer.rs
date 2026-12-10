use ash::vk;

use crate::context::Context;
use crate::error::{Error, check};

const TIMEOUT_NANOS: u64 = 10_000_000_000;
const SLOT_COUNT: usize = 2;

pub type FnWaitSemaphores = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::SemaphoreWaitInfo<'a>,
    u64,
) -> vk::Result;
pub type FnGetSemaphoreCounterValue =
    unsafe extern "system" fn(vk::Device, vk::Semaphore, *mut u64) -> vk::Result;

#[derive(Clone, Copy)]
pub struct TimelineCommands {
    pub wait: FnWaitSemaphores,
    pub counter: FnGetSemaphoreCounterValue,
}

pub enum Garbage {
    Buffer(vk::Buffer),
    Memory(vk::DeviceMemory),
    ImageView(vk::ImageView),
    Framebuffer(vk::Framebuffer),
    DescriptorPool(vk::DescriptorPool),
    Restorer(Box<lampas_multisample::Restorer>),
}

impl Garbage {
    fn destroy(self, device: &ash::Device) {
        unsafe {
            match self {
                Self::Buffer(buffer) => device.destroy_buffer(buffer, None),
                Self::Memory(memory) => device.free_memory(memory, None),
                Self::ImageView(view) => device.destroy_image_view(view, None),
                Self::Framebuffer(framebuffer) => device.destroy_framebuffer(framebuffer, None),
                Self::DescriptorPool(pool) => device.destroy_descriptor_pool(pool, None),
                Self::Restorer(mut restorer) => restorer.destroy(device),
            }
        }
    }
}

struct Slot {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    command: vk::CommandBuffer,
    signaled: u64,
    garbage: Vec<Garbage>,
    bytes: u64,
}

impl Slot {
    fn destroy(self, device: &ash::Device) {
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
        for garbage in self.garbage {
            garbage.destroy(device);
        }
    }
}

pub struct Transfer {
    device: ash::Device,
    timeline_commands: TimelineCommands,
    queue: vk::Queue,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    next: u64,
    slots: Vec<Slot>,
    retained: Vec<Garbage>,
}

impl Transfer {
    pub fn create(
        context: &Context,
        queue: vk::Queue,
        family: u32,
        capacity: u64,
        usage: vk::BufferUsageFlags,
        prefer_device_local: bool,
    ) -> Result<Self, Error> {
        let timeline_commands = context.timeline_commands.ok_or(Error::MissingTimeline)?;
        let device = &context.device;
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline = check("vkCreateSemaphore", unsafe {
            device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut type_info),
                None,
            )
        })?;
        let creation = (|| {
            let pool = context.pool(family)?;
            let allocate = vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(SLOT_COUNT as u32);
            let commands = check("vkAllocateCommandBuffers", unsafe {
                device.allocate_command_buffers(&allocate)
            })?;
            let mut slots: Vec<Slot> = Vec::with_capacity(SLOT_COUNT);
            for command in commands.iter().copied() {
                match create_slot(
                    device,
                    context,
                    capacity,
                    usage,
                    prefer_device_local,
                    command,
                ) {
                    Ok(slot) => slots.push(slot),
                    Err(error) => {
                        for slot in slots.drain(..) {
                            slot.destroy(device);
                        }
                        unsafe { device.free_command_buffers(pool, &commands) };
                        return Err(error);
                    }
                }
            }
            Ok((pool, slots))
        })();
        match creation {
            Ok((pool, slots)) => Ok(Self {
                device: device.clone(),
                timeline_commands,
                queue,
                pool,
                timeline,
                next: 0,
                slots,
                retained: Vec::new(),
            }),
            Err(error) => {
                unsafe { device.destroy_semaphore(timeline, None) };
                Err(error)
            }
        }
    }

    pub fn acquire(&mut self) -> Result<Lease<'_>, Error> {
        let index = (self.next as usize) % SLOT_COUNT;
        let signaled = self.slots[index].signaled;
        if signaled != 0 {
            self.wait_value_of(signaled)?;
            let slot = &mut self.slots[index];
            for garbage in std::mem::take(&mut slot.garbage) {
                garbage.destroy(&self.device);
            }
        }
        let slot = &mut self.slots[index];
        check("vkResetCommandBuffer", unsafe {
            self.device
                .reset_command_buffer(slot.command, vk::CommandBufferResetFlags::empty())
        })?;
        check("vkBeginCommandBuffer", unsafe {
            self.device
                .begin_command_buffer(slot.command, &vk::CommandBufferBeginInfo::default())
        })?;
        Ok(Lease {
            transfer: self,
            slot: index,
            garbage: Vec::new(),
            recording: true,
        })
    }

    fn counter_value(&self) -> Result<u64, Error> {
        let mut value = 0u64;
        let result = unsafe {
            (self.timeline_commands.counter)(self.device.handle(), self.timeline, &mut value)
        };
        match result {
            vk::Result::SUCCESS => Ok(value),
            source => Err(Error::Vulkan {
                call: "vkGetSemaphoreCounterValue",
                source,
            }),
        }
    }

    fn wait_value_of(&self, value: u64) -> Result<(), Error> {
        if self.counter_value()? >= value {
            return Ok(());
        }
        let wait = vk::SemaphoreWaitInfo::default()
            .semaphores(std::slice::from_ref(&self.timeline))
            .values(std::slice::from_ref(&value));
        let result =
            unsafe { (self.timeline_commands.wait)(self.device.handle(), &wait, TIMEOUT_NANOS) };
        match result {
            vk::Result::SUCCESS => Ok(()),
            source => Err(Error::Vulkan {
                call: "vkWaitSemaphores",
                source,
            }),
        }
    }

    pub fn retain(&mut self, garbage: Garbage) {
        self.retained.push(garbage);
    }

    pub fn final_value(&self) -> u64 {
        self.next
    }

    pub fn semaphore(&self) -> vk::Semaphore {
        self.timeline
    }

    pub fn wait_value(&self, value: u64) -> Result<(), Error> {
        if value == 0 {
            return Ok(());
        }
        self.wait_value_of(value)
    }

    pub fn wait_all(&self) -> Result<(), Error> {
        self.wait_value_of(self.next)
    }

    pub fn slot_index_of(&self, value: u64) -> usize {
        (value - 1) as usize % SLOT_COUNT
    }

    pub fn next_slot_index(&self) -> usize {
        (self.next as usize) % SLOT_COUNT
    }

    pub fn mapped(&self, value: u64) -> *const u8 {
        self.slots[self.slot_index_of(value)].mapped.cast_const()
    }

    fn teardown(&mut self) {
        let _ = unsafe { self.device.device_wait_idle() };
        for garbage in std::mem::take(&mut self.retained) {
            garbage.destroy(&self.device);
        }
        for slot in self.slots.drain(..) {
            slot.destroy(&self.device);
        }
        if self.timeline != vk::Semaphore::null() {
            unsafe { self.device.destroy_semaphore(self.timeline, None) };
            self.timeline = vk::Semaphore::null();
        }
        let _ = self.pool;
    }
}

impl Drop for Transfer {
    fn drop(&mut self) {
        if !self.slots.is_empty() || self.timeline != vk::Semaphore::null() {
            self.teardown();
        }
    }
}

pub struct Lease<'a> {
    transfer: &'a mut Transfer,
    slot: usize,
    garbage: Vec<Garbage>,
    recording: bool,
}

impl Lease<'_> {
    pub fn slot_index(&self) -> usize {
        self.slot
    }

    pub fn buffer(&self) -> vk::Buffer {
        self.transfer.slots[self.slot].buffer
    }

    pub fn command(&self) -> vk::CommandBuffer {
        self.transfer.slots[self.slot].command
    }

    pub fn memory(&self) -> *mut u8 {
        self.transfer.slots[self.slot].mapped
    }

    pub fn capacity(&self) -> u64 {
        self.transfer.slots[self.slot].bytes
    }

    pub fn defer(&mut self, garbage: Garbage) {
        self.garbage.push(garbage);
    }

    pub fn submit(mut self) -> Result<u64, Error> {
        let device = &self.transfer.device;
        check("vkEndCommandBuffer", unsafe {
            device.end_command_buffer(self.command())
        })?;
        self.recording = false;
        let value = self.transfer.next + 1;
        let semaphores = [self.transfer.timeline];
        let values = [value];
        let mut timeline_info =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
        let commands = [self.transfer.slots[self.slot].command];
        let info = vk::SubmitInfo::default()
            .command_buffers(&commands)
            .signal_semaphores(&semaphores)
            .push_next(&mut timeline_info);
        let result = unsafe {
            device.queue_submit(
                self.transfer.queue,
                std::slice::from_ref(&info),
                vk::Fence::null(),
            )
        };
        match result {
            Ok(()) => {
                self.transfer.next = value;
                let slot = &mut self.transfer.slots[self.slot];
                slot.signaled = value;
                slot.garbage.append(&mut self.garbage);
                Ok(value)
            }
            Err(source) => Err(Error::Vulkan {
                call: "vkQueueSubmit",
                source,
            }),
        }
    }
}

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        if self.recording {
            unsafe {
                let _ = self
                    .transfer
                    .device
                    .end_command_buffer(self.transfer.slots[self.slot].command);
            }
        }
        for garbage in std::mem::take(&mut self.garbage) {
            garbage.destroy(&self.transfer.device);
        }
    }
}

fn create_slot(
    device: &ash::Device,
    context: &Context,
    capacity: u64,
    usage: vk::BufferUsageFlags,
    prefer_device_local: bool,
    command: vk::CommandBuffer,
) -> Result<Slot, Error> {
    let size = capacity.max(16);
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(usage)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = check("vkCreateBuffer", unsafe {
        device.create_buffer(&info, None)
    })?;
    let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let preferred = match prefer_device_local {
        true => vk::MemoryPropertyFlags::DEVICE_LOCAL,
        false => vk::MemoryPropertyFlags::HOST_CACHED,
    };
    let first = context.find_memory_type(requirements.memory_type_bits, visible, preferred);
    let fallback = context.find_memory_type(
        requirements.memory_type_bits,
        visible,
        vk::MemoryPropertyFlags::empty(),
    );
    let mut candidates: Vec<u32> = [first, fallback].into_iter().flatten().collect();
    candidates.dedup();
    let mut bound = None;
    for memory_type in candidates {
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size.max(1))
            .memory_type_index(memory_type);
        if let Ok(memory) = unsafe { device.allocate_memory(&allocate, None) } {
            if check("vkBindBufferMemory", unsafe {
                device.bind_buffer_memory(buffer, memory, 0)
            })
            .is_ok()
            {
                bound = Some(memory);
                break;
            }
            unsafe { device.free_memory(memory, None) };
        }
    }
    let Some(memory) = bound else {
        unsafe { device.destroy_buffer(buffer, None) };
        return Err(Error::MemoryType);
    };
    let mapped = match check("vkMapMemory", unsafe {
        device.map_memory(memory, 0, size, vk::MemoryMapFlags::empty())
    }) {
        Ok(pointer) => pointer.cast::<u8>(),
        Err(error) => {
            unsafe {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
            }
            return Err(error);
        }
    };
    Ok(Slot {
        buffer,
        memory,
        mapped,
        command,
        signaled: 0,
        garbage: Vec::new(),
        bytes: size,
    })
}
