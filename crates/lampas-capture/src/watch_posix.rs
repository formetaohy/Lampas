use std::sync::OnceLock;

pub fn page_size() -> u64 {
    static SIZE: OnceLock<u64> = OnceLock::new();
    *SIZE.get_or_init(|| unsafe {
        let value = libc::sysconf(libc::_SC_PAGESIZE);
        if value > 0 { value as u64 } else { 4096 }
    })
}

pub struct Block {
    app: *mut u8,
    ops: *mut u8,
    size: u64,
}

impl Block {
    pub fn app(&self) -> *mut u8 {
        self.app
    }

    pub fn ops(&self) -> *mut u8 {
        self.ops
    }
}

unsafe impl Send for Block {}
unsafe impl Sync for Block {}

fn backing_fd() -> Option<std::ffi::c_int> {
    #[cfg(target_os = "linux")]
    unsafe {
        let fd = libc::memfd_create(c"lampas-watch".as_ptr(), libc::MFD_CLOEXEC);
        if fd >= 0 {
            return Some(fd);
        }
    }
    #[cfg(target_os = "macos")]
    unsafe {
        let name = std::ffi::CString::new(format!(
            "/lampas-watch-{}-{}",
            libc::getpid(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|span| span.as_nanos())
                .unwrap_or(0)
        ))
        .ok()?;
        let fd = libc::shm_open(
            name.as_ptr(),
            libc::O_RDWR | libc::O_CREAT | libc::O_EXCL,
            0o600,
        );
        if fd >= 0 {
            libc::shm_unlink(name.as_ptr());
            return Some(fd);
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

impl Block {
    pub fn create(size: u64) -> Option<Self> {
        if size == 0 {
            return None;
        }
        let fd = backing_fd()?;
        unsafe {
            if libc::ftruncate(fd, size as libc::off_t) != 0 {
                libc::close(fd);
                return None;
            }
            let flags = libc::MAP_SHARED;
            let length = size as usize;
            let app = libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                flags,
                fd,
                0,
            );
            let ops = libc::mmap(
                std::ptr::null_mut(),
                length,
                libc::PROT_READ | libc::PROT_WRITE,
                flags,
                fd,
                0,
            );
            libc::close(fd);
            if app == libc::MAP_FAILED || ops == libc::MAP_FAILED {
                if app != libc::MAP_FAILED {
                    libc::munmap(app, length);
                }
                if ops != libc::MAP_FAILED {
                    libc::munmap(ops, length);
                }
                return None;
            }
            let block = Self {
                app: app.cast(),
                ops: ops.cast(),
                size,
            };
            block.seal_all();
            Some(block)
        }
    }

    fn page_bounds(&self, page: usize) -> (*mut u8, usize) {
        let start = page as u64 * page_size();
        let end = (start + page_size()).min(self.size);
        let length = usize::try_from(end - start).unwrap_or(0);
        (unsafe { self.app.add(page * page_size() as usize) }, length)
    }

    fn set(&self, address: *mut u8, length: usize, protection: std::ffi::c_int) {
        unsafe {
            libc::mprotect(address.cast(), length.max(1), protection);
        }
    }

    pub fn seal_all(&self) {
        self.set(self.app, self.size as usize, libc::PROT_NONE);
    }

    pub fn seal_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        self.set(address, length, libc::PROT_NONE);
    }

    pub fn open_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        self.set(address, length, libc::PROT_READ | libc::PROT_WRITE);
    }

    pub fn discard_pages(&self, pages: &[usize]) {
        for (address, length) in runs(pages, self.size, self.app) {
            unsafe {
                libc::madvise(address.cast(), length, libc::MADV_DONTNEED);
            }
        }
    }
}

impl Drop for Block {
    fn drop(&mut self) {
        unsafe {
            if !self.app.is_null() {
                libc::munmap(self.app.cast(), self.size as usize);
            }
            if !self.ops.is_null() {
                libc::munmap(self.ops.cast(), self.size as usize);
            }
        }
    }
}

pub struct LazyBlock {
    ops: *mut u8,
    size: u64,
}

impl LazyBlock {
    pub fn create(size: u64) -> Option<Self> {
        if size == 0 {
            return None;
        }
        let ops = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ops == libc::MAP_FAILED {
            return None;
        }
        Some(Self {
            ops: ops.cast(),
            size,
        })
    }

    pub fn ops(&self) -> *mut u8 {
        self.ops
    }

    pub fn commit_page(&self, _page: usize) {}

    pub fn release_pages(&self, pages: &[usize]) {
        for (address, length) in runs(pages, self.size, self.ops) {
            unsafe {
                libc::madvise(address.cast(), length, libc::MADV_DONTNEED);
            }
        }
    }
}

impl Drop for LazyBlock {
    fn drop(&mut self) {
        unsafe {
            if !self.ops.is_null() {
                libc::munmap(self.ops.cast(), self.size as usize);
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

fn previous() -> &'static std::sync::Mutex<Option<libc::sigaction>> {
    static PREVIOUS: OnceLock<std::sync::Mutex<Option<libc::sigaction>>> = OnceLock::new();
    PREVIOUS.get_or_init(|| std::sync::Mutex::new(None))
}

unsafe extern "C" fn handler(
    signal: std::ffi::c_int,
    info: *mut libc::siginfo_t,
    _context: *mut std::ffi::c_void,
) {
    if signal != libc::SIGSEGV || info.is_null() {
        return;
    }
    let address = unsafe { (*info).si_addr() } as usize;
    if super::faulted(address) {
        return;
    }
    unsafe {
        let saved = previous().lock().map(|guard| *guard).unwrap_or(None);
        if let Some(action) = saved {
            libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut());
        } else {
            libc::signal(libc::SIGSEGV, libc::SIG_DFL);
        }
    }
}

pub fn install() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handler as usize;
        action.sa_flags = libc::SA_SIGINFO | libc::SA_NODEFER;
        libc::sigemptyset(&mut action.sa_mask);
        let mut previous_action: libc::sigaction = std::mem::zeroed();
        libc::sigaction(libc::SIGSEGV, &action, &mut previous_action);
        if previous_action.sa_sigaction != libc::SIG_DFL
            && previous_action.sa_sigaction != libc::SIG_IGN
            && previous_action.sa_sigaction != handler as usize
        {
            *previous()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(previous_action);
        }
    });
}
