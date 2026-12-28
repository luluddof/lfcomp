#![no_std]
#![no_main]
// lfcdec fichier.lfc sortie.ppm [fils] : programme seul, poids inclus.
// Codes : 0 bon, 1 abime, 2 image ecrite mais fin de flux fausse, 3 hors bornes, 4 memoire, 5 autres poids, 9 lecture ou ecriture.
extern crate alloc;
mod dec; mod noyaux; mod sys;
use alloc::vec::Vec;
#[global_allocator] static A: sys::Al = sys::Al;
#[panic_handler] fn panique(_: &core::panic::PanicInfo) -> ! { unsafe { core::arch::asm!("ud2", options(noreturn)) } }
const LIM: u64 = 4 << 30;
static P2: &[u8] = include_bytes!("poids2.bin");
#[link(name = "kernel32", kind = "raw-dylib")]
extern "system" {
    fn GetCommandLineW() -> *const u16; fn ExitProcess(c: u32) -> !;
    fn CreateFileW(n: *const u16, a: u32, s: u32, x: usize, c: u32, f: u32, t: usize) -> isize;
    fn ReadFile(h: isize, p: *mut u8, n: u32, r: *mut u32, o: usize) -> i32; fn WriteFile(h: isize, p: *const u8, n: u32, r: *mut u32, o: usize) -> i32;
    fn GetFileSizeEx(h: isize, n: *mut i64) -> i32;
}
fn dec10(v: &mut Vec<u8>, n: usize) { if n >= 10 { dec10(v, n / 10); } v.push(b'0' + (n % 10) as u8); }
#[no_mangle] pub unsafe extern "C" fn mainCRTStartup() -> ! {
    let mut a: Vec<Vec<u16>> = Vec::new(); let mut p = GetCommandLineW(); let (mut cur, mut g, mut dans) = (Vec::new(), false, false);
    loop { let c = *p; p = p.add(1);
        if c == 34 { g = !g; dans = true; } else if c == 0 || (c == 32 && !g) { if dans { cur.push(0); a.push(core::mem::take(&mut cur)); dans = false; } if c == 0 { break; } } else { cur.push(c); dans = true; } }
    if a.len() < 3 { ExitProcess(9); }
    let nf = if a.len() > 3 { a[3].iter().filter(|c| **c >= 48 && **c < 58).fold(0, |s, c| s * 10 + *c as usize - 48).clamp(1, 32) } else { 6 };
    let f = CreateFileW(a[1].as_ptr(), 0x80000000, 1, 0, 3, 0, 0); let mut n = 0i64; if f == -1 || GetFileSizeEx(f, &mut n) == 0 { ExitProcess(9); } if n > 1 << 30 { ExitProcess(4); }
    let mut d: Vec<u8> = noyaux::zeros(n as usize); let mut r = 0; ReadFile(f, d.as_mut_ptr(), n as u32, &mut r, 0);
    let Some((w, h, pid)) = dec::taille(&d) else { ExitProcess(1) }; if pid != 2 { ExitProcess(5); } if dec::memoire(w, h, 1) > LIM { ExitProcess(4); }
    let Some(po) = dec::Poids::lire(P2) else { ExitProcess(5) };
    let mut ok = true; let mut im: Vec<u8> = noyaux::tente(w * h * 3, &mut ok); if !ok { ExitProcess(4); }
    let e = dec::decode(&po, &d, im.as_mut_ptr(), nf, LIM, None); if e != 0 && e != 2 { ExitProcess(e as u32); }
    let mut t: Vec<u8> = b"P6\n".to_vec(); dec10(&mut t, w); t.push(b' '); dec10(&mut t, h); t.extend_from_slice(b"\n255\n");
    let s = CreateFileW(a[2].as_ptr(), 0x40000000, 0, 0, 2, 0, 0); if s == -1 { ExitProcess(9); }
    WriteFile(s, t.as_ptr(), t.len() as u32, &mut r, 0); WriteFile(s, im.as_ptr(), im.len() as u32, &mut r, 0); ExitProcess(e as u32)
}
