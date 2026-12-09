use ash::vk;

#[derive(Clone, Copy, Debug)]
pub struct Mapping {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
    pub pointer: usize,
    pub real: usize,
}

impl Mapping {
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.size)
    }

    pub fn covers(&self, offset: u64, size: u64) -> bool {
        offset >= self.offset && offset.saturating_add(size) <= self.end()
    }

    pub fn pointer_at(&self, offset: u64) -> *const u8 {
        let delta = usize::try_from(offset.saturating_sub(self.offset))
            .expect("lampas host read offset fits usize");
        (self.pointer as *const u8).wrapping_add(delta)
    }

    pub fn real_at(&self, offset: u64) -> *const u8 {
        let delta = usize::try_from(offset.saturating_sub(self.offset))
            .expect("lampas host read offset fits usize");
        (self.real as *const u8).wrapping_add(delta)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HostMemory {
    pub memory: vk::DeviceMemory,
    pub offset: u64,
    pub size: u64,
}
