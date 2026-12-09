use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{
    CloseHandle, EXCEPTION_ACCESS_VIOLATION, HANDLE, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile, PAGE_NOACCESS,
    PAGE_PROTECTION_FLAGS, PAGE_READWRITE, SEC_COMMIT, UnmapViewOfFile, VirtualProtect,
};

pub fn page_size() -> u64 {
    4096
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
        Some(Self {
            section,
            app,
            ops,
            size,
        })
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

    pub fn protect_all(&self) {
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        unsafe {
            VirtualProtect(
                self.app.Value.cast_const(),
                self.size as usize,
                PAGE_NOACCESS,
                &mut old,
            );
        }
    }

    pub fn protect_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        unsafe {
            VirtualProtect(
                address.cast::<std::ffi::c_void>().cast_const(),
                length.max(1),
                PAGE_NOACCESS,
                &mut old,
            );
        }
    }

    pub fn unprotect_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        unsafe {
            VirtualProtect(
                address.cast::<std::ffi::c_void>().cast_const(),
                length.max(1),
                PAGE_READWRITE,
                &mut old,
            );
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
