// Acces direct a kernel32 : aucune bibliotheque C, aucun SDK (raw-dylib, liens faits par rust-lld).
use core::alloc::{GlobalAlloc, Layout};
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    pub fn VirtualAlloc(a: *mut u8, n: usize, t: u32, p: u32) -> *mut u8;
    pub fn VirtualFree(a: *mut u8, n: usize, t: u32) -> i32;
    #[cfg(garde)] pub fn VirtualQuery(a: *const u8, o: *mut u8, n: usize) -> usize;
    pub fn GetProcessHeap() -> isize;
    pub fn HeapAlloc(h: isize, f: u32, n: usize) -> *mut u8;
    pub fn HeapFree(h: isize, f: u32, p: *mut u8) -> i32;
    pub fn CreateThread(a: usize, st: usize, f: unsafe extern "system" fn(*mut u8) -> u32, p: *mut u8, fl: u32, id: *mut u32) -> isize;
    pub fn WaitForSingleObject(h: isize, ms: u32) -> u32;
    pub fn CloseHandle(h: isize) -> i32;
    pub fn SwitchToThread() -> i32;
    pub fn QueryPerformanceCounter(p: *mut i64) -> i32;
    pub fn QueryPerformanceFrequency(p: *mut i64) -> i32;
    pub fn SetThreadPriority(h: isize, p: i32) -> i32;
    pub fn GetCurrentThread() -> isize;
    pub fn QueryThreadCycleTime(h: isize, p: *mut u64) -> i32;
    pub fn GetThreadPriority(h: isize) -> i32;
}
#[link(name = "api-ms-win-core-synch-l1-2-0", kind = "raw-dylib")]
extern "system" {
    pub fn WaitOnAddress(a: *const u32, c: *const u32, n: usize, ms: u32) -> i32;
    pub fn WakeByAddressAll(a: *const u32);
}
pub struct Al;
const GROS: usize = 1 << 16;
/// Essais : chaque zone touche une page interdite (a la fin, ou au debut avec garde_debut). Un acces dehors arrete le programme.
#[cfg(garde)]
unsafe impl GlobalAlloc for Al {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let np = (l.size() + l.align() + 4095) & !4095; let b = VirtualAlloc(core::ptr::null_mut(), np + 8192, 0x2000, 1);
        if b.is_null() || VirtualAlloc(b.add(4096), np, 0x1000, 4).is_null() { return core::ptr::null_mut(); }
        let q = if cfg!(garde_debut) { b.add(4096) } else { ((b as usize + 4096 + np - l.size()) & !(l.align() - 1)) as *mut u8 };
        // adresse de base : juste avant la zone si possible, sinon retrouvee par la page
        q
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 { self.alloc(l) }
    unsafe fn dealloc(&self, p: *mut u8, _: Layout) {
        let mut i = [0usize; 6]; VirtualQuery(p, i.as_mut_ptr() as *mut u8, 48); VirtualFree(i[1] as *mut u8, 0, 0x8000);
    }
}
#[cfg(not(garde))]
unsafe impl GlobalAlloc for Al {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if l.size() >= GROS { return VirtualAlloc(core::ptr::null_mut(), l.size(), 0x3000, 4); }
        let p = HeapAlloc(GetProcessHeap(), 0, l.size() + 64);
        if p.is_null() { return p; }
        let q = ((p as usize + 64) & !63) as *mut u8;
        *q.sub(1) = (q as usize - p as usize) as u8;
        q
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        let p = self.alloc(l);
        if !p.is_null() && l.size() < GROS { core::ptr::write_bytes(p, 0, l.size()); }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if l.size() >= GROS { VirtualFree(p, 0, 0x8000); }
        else { HeapFree(GetProcessHeap(), 0, p.sub(*p.sub(1) as usize)); }
    }
}
pub fn horloge() -> f64 {
    unsafe { let (mut a, mut b) = (0, 1); QueryPerformanceCounter(&mut a); QueryPerformanceFrequency(&mut b); a as f64 / b as f64 }
}
#[no_mangle] pub static _fltused: i32 = 0;
#[no_mangle] pub unsafe extern "C" fn memcpy(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    core::arch::asm!("rep movsb", inout("rcx") n => _, inout("rdi") d => _, inout("rsi") s => _, options(nostack, preserves_flags)); d
}
#[no_mangle] pub unsafe extern "C" fn memmove(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    if (d as usize) <= (s as usize) || (d as usize) >= s as usize + n { return memcpy(d, s, n); }
    let mut i = n; while i > 0 { i -= 1; core::ptr::write_volatile(d.add(i), *s.add(i)); } d
}
#[no_mangle] pub unsafe extern "C" fn memset(d: *mut u8, c: i32, n: usize) -> *mut u8 {
    core::arch::asm!("rep stosb", inout("rcx") n => _, inout("rdi") d => _, in("al") c as u8, options(nostack, preserves_flags)); d
}
#[no_mangle] pub unsafe extern "C" fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    let mut i = 0; while i < n { let (x, y) = (core::ptr::read_volatile(a.add(i)), core::ptr::read_volatile(b.add(i))); if x != y { return x as i32 - y as i32; } i += 1; } 0
}
#[no_mangle] pub unsafe extern "C" fn strlen(a: *const u8) -> usize { let mut i = 0; while core::ptr::read_volatile(a.add(i)) != 0 { i += 1; } i }
/// Demande par la bibliotheque core precompilee ; jamais appele, car panic=abort.
#[no_mangle] pub unsafe extern "C" fn __CxxFrameHandler3() -> i32 { core::arch::asm!("ud2", options(noreturn)) }
pub fn cycles() -> u64 { unsafe { let mut a = 0; QueryThreadCycleTime(GetCurrentThread(), &mut a); a } }
