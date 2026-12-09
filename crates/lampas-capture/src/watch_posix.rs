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

fn backing_fd() -> Option<(std::ffi::c_int, bool)> {
    #[cfg(target_os = "linux")]
    unsafe {
        let fd = libc::memfd_create(c"lampas-watch".as_ptr(), libc::MFD_CLOEXEC);
        if fd >= 0 {
            return Some((fd, false));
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
            return Some((fd, true));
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
        let (fd, _) = backing_fd()?;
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
            Some(Self {
                app: app.cast(),
                ops: ops.cast(),
                size,
            })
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

    pub fn protect_all(&self) {
        self.set(self.app, self.size as usize, libc::PROT_NONE);
    }

    pub fn protect_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        self.set(address, length, libc::PROT_NONE);
    }

    pub fn unprotect_page(&self, page: usize) {
        let (address, length) = self.page_bounds(page);
        self.set(address, length, libc::PROT_READ | libc::PROT_WRITE);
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
        libc::signal(libc::SIGSEGV, libc::SIG_DFL);
    }
}

pub fn install() {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| unsafe {
        let mut action: libc::sigaction = std::mem::zeroed();
        action.sa_sigaction = handler as usize;
        action.sa_flags = libc::SA_SIGINFO | libc::SA_NODEFER;
        libc::sigemptyset(&mut action.sa_mask);
        libc::sigaction(libc::SIGSEGV, &action, std::ptr::null_mut());
    });
}
