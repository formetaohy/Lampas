use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{
    CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE,
    MEM_RESET, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS,
    PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile, VirtualAlloc, VirtualFree, VirtualProtect,
};
pub fn page_size() -> u64 {
    4096
}

fn protect(address: *mut u8, length: usize, flags: PAGE_PROTECTION_FLAGS) {
    let mut old: PAGE_PROTECTION_FLAGS = 0;
    unsafe {
        VirtualProtect(address.cast(), length.max(1), flags, &mut old);
    }
}

pub struct Block {
    section: HANDLE,
    app: MEMORY_MAPPED_VIEW_ADDRESS,
    ops: MEMORY_MAPPED_VIEW_ADDRESS,
    size: u64,
}

impl Block {
    pub fn app(&self) -> *mut u8 {
        self.app.Value.cast()
    }

    pub fn ops(&self) -> *mut u8 {
        self.ops.Value.cast()
    }

    pub fn create(size: u64) -> Option<Self> {
        if size == 0 {
            return None;
        }
        let section = unsafe {
            CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_COMMIT,
                (size >> 32) as u32,
                (size & u64::from(u32::MAX)) as u32,
                std::ptr::null(),
            )
        };
        if section.is_null() {
            return None;
        }
        let mut views = Vec::new();
        for _ in 0..2 {
            let view = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, size as usize) };
            if view.Value.is_null() {
                for existing in views.drain(..) {
                    unsafe {
                        UnmapViewOfFile(existing);
                    }
                }
                unsafe {
                    CloseHandle(section);
                }
                return None;
            }
            views.push(view);
        }
        let ops = views.pop().expect("lampas watch block views");
        let app = views.pop().expect("lampas watch block views");
        let block = Self {
            section,
            app,
            ops,
            size,
        };
        block.seal_all();
        Some(block)
    }

    fn page_bounds(&self, page: usize) -> (*mut u8, usize) {
        let start = page as u64 * page_size();
        let end = (start + page_size()).min(self.size);
        let length = usize::try_from(end - start).unwrap_or(0);
        (
            unsafe { self.app().add(page * page_size() as usize) },
            length,
        )
    }

    pub fn seal_all(&self) {
        protect(self.app.Value.cast(), self.size as usize, PAGE_NOACCESS);
    }

    pub fn seal_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        protect(address, length, PAGE_NOACCESS);
    }

    pub fn open_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        protect(address, length, PAGE_READWRITE);
    }

    pub fn discard_pages(&self, pages: &[usize]) {
        for (address, length) in runs(pages, self.size, self.app()) {
            unsafe {
                VirtualAlloc(address.cast(), length, MEM_RESET, PAGE_READWRITE);
            }
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        unsafe {
            if !self.app.Value.is_null() {
                UnmapViewOfFile(self.app);
            }
            if !self.ops.Value.is_null() {
                UnmapViewOfFile(self.ops);
            }
            if !self.section.is_null() {
                CloseHandle(self.section);
            }
        }
    }
}

unsafe impl Send for Block {}
unsafe impl Sync for Block {}

pub struct LazyBlock {
    reservation: *mut u8,
    size: u64,
}

impl LazyBlock {
    pub fn create(size: u64) -> Option<Self> {
        if size == 0 {
            return None;
        }
        let reservation =
            unsafe { VirtualAlloc(std::ptr::null(), size as usize, MEM_RESERVE, PAGE_READWRITE) };
        if reservation.is_null() {
            return None;
        }
        Some(Self {
            reservation: reservation.cast(),
            size,
        })
    }

    pub fn ops(&self) -> *mut u8 {
        self.reservation
    }

    fn page_bounds(&self, page: usize) -> (*mut u8, usize) {
        let start = page as u64 * page_size();
        let end = (start + page_size()).min(self.size);
        let length = usize::try_from(end - start).unwrap_or(0);
        (
            unsafe { self.reservation.add(page * page_size() as usize) },
            length,
        )
    }

    pub fn commit_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        unsafe {
            VirtualAlloc(address.cast(), length, MEM_COMMIT, PAGE_READWRITE);
        }
    }

    pub fn release_pages(&self, pages: &[usize]) {
        for (address, length) in runs(pages, self.size, self.reservation) {
            unsafe {
                VirtualFree(address.cast(), length, MEM_DECOMMIT);
            }
        }
    }
}

impl Drop for LazyBlock {
    fn drop(&mut self) {
        unsafe {
            if !self.reservation.is_null() {
                VirtualFree(self.reservation.cast(), 0, MEM_RELEASE);
            }
        }
    }
}

unsafe impl Send for LazyBlock {}
unsafe impl Sync for LazyBlock {}

fn runs(pages: &[usize], size: u64, base: *mut u8) -> Vec<(*mut u8, usize)> {
    let mut spans = Vec::new();
    let mut index = 0;
    while index < pages.len() {
        let first = pages[index];
        let mut last = first;
        while index + 1 < pages.len() && pages[index + 1] == last + 1 {
            index += 1;
            last = pages[index];
        }
        let start = first as u64 * page_size();
        let end = ((last as u64 + 1) * page_size()).min(size);
        spans.push((
            unsafe { base.add(start as usize) },
            usize::try_from(end - start).unwrap_or(0),
        ));
        index += 1;
    }
    spans
}

unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let record = unsafe { (*info).ExceptionRecord };
    if record.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let record = unsafe { &*record };
    if record.ExceptionCode != EXCEPTION_ACCESS_VIOLATION || record.NumberParameters < 2 {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let address = record.ExceptionInformation[1];
    if super::faulted(address) {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

pub fn install() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| unsafe {
        AddVectoredExceptionHandler(1, Some(handler));
    });
}
