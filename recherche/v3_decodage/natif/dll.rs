#![no_std]
#![crate_type = "cdylib"]
extern crate alloc;
mod dec; mod noyaux; mod sys;
#[global_allocator] static A: sys::Al = sys::Al;
#[panic_handler] fn panique(_: &core::panic::PanicInfo) -> ! { unsafe { core::arch::asm!("ud2", options(noreturn)) } }
#[no_mangle] pub unsafe extern "C" fn _DllMainCRTStartup(_: usize, _: u32, _: usize) -> i32 { 1 }
use alloc::boxed::Box; use core::slice::from_raw_parts as fp;
/// Lit les poids plats. Rend un pointeur a garder, ou nul.
#[no_mangle] pub unsafe extern "C" fn lfc_poids(p: *const u8, n: usize) -> *mut dec::Poids { match dec::Poids::lire(fp(p, n)) { Some(p) => Box::into_raw(Box::new(p)), None => core::ptr::null_mut() } }
/// Processeur : 0 = trop ancien, 1 = AVX2 et FMA, 2 = AVX-VNNI aussi. A demander a lfc_avx2.dll apres IsProcessorFeaturePresent(40).
#[no_mangle] pub unsafe extern "C" fn lfc_cpu() -> i32 {
    use core::arch::x86_64::*;
    let (a, b, e) = (__cpuid(1), __cpuid_count(7, 0), __cpuid(0x80000001));
    if a.ecx & 0x18801000 != 0x18801000 || b.ebx & 0x128 != 0x128 || e.ecx & 0x20 == 0 { return 0; }    // FMA, POPCNT, OSXSAVE, AVX ; BMI1, AVX2, BMI2 ; LZCNT
    if b.eax >= 1 && __cpuid_count(7, 1).eax & 16 != 0 { 2 } else { 1 }
}
/// Octets de memoire pour une image, ou 0 si l'en-tete est faux.
#[no_mangle] pub unsafe extern "C" fn lfc_memoire(d: *const u8, n: usize, nf: usize) -> u64 { match dec::taille(fp(d, n)) { Some((w, h, _)) => dec::memoire(w, h, nf), None => 0 } }
/// img : w*h*3 octets. lim : memoire permise. lat, mu, si, t (8 nombres) peuvent etre nuls. Codes de retour : voir dec::decode.
#[no_mangle] pub unsafe extern "C" fn lfc_decode(p: *const dec::Poids, d: *const u8, n: usize, img: *mut u8, nf: usize, lim: u64, lat: *mut i32, mu: *mut i32, si: *mut i32, t: *mut f64) -> i32 {
    let d = fp(d, n); let tr = Some(dec::Trace { lat, mu, si, t });
    #[cfg(garde)] { // copies gardees du fichier et de l'image
        let c = d.to_vec(); let Some((w, h, _)) = dec::taille(d) else { return 1 }; if img.is_null() || dec::memoire(w, h, 1) > lim { return dec::decode(&*p, &c, img, nf, lim, tr.as_ref()); }
        let mut i: alloc::vec::Vec<u8> = noyaux::zeros(w * h * 3); let r = dec::decode(&*p, &c, i.as_mut_ptr(), nf, lim, tr.as_ref()); core::ptr::copy_nonoverlapping(i.as_ptr(), img, i.len()); return r; }
    #[cfg(not(garde))] dec::decode(&*p, d, img, nf, lim, tr.as_ref())
}
/// Pour les essais : hardswish entier sur 16 valeurs.
#[no_mangle] pub unsafe extern "C" fn essai_act(a: *const i16, o: *mut i16) { core::arch::x86_64::_mm256_storeu_si256(o as _, noyaux::act16(noyaux::l16(a))) }
/// Pour les essais : force le calcul en int64 pour chaque latent.
#[no_mangle] pub unsafe extern "C" fn essai_lent(v: i32) { dec::LENTS.store(v != 0, core::sync::atomic::Ordering::SeqCst); }
/// Pour les essais : change le mode flottant du fil appelant (denormaux a zero, arrondi).
#[allow(deprecated)] #[no_mangle] pub unsafe extern "C" fn essai_csr(v: u32) -> u32 { let a = core::arch::x86_64::_mm_getcsr(); core::arch::x86_64::_mm_setcsr(v); a }
/// Pour les essais : lit un octet a la distance i d'une zone de 100 octets. Doit arreter le programme avec les pages de garde.
#[cfg(garde)] #[no_mangle] pub unsafe extern "C" fn essai_garde(i: isize) -> i32 { let v: alloc::vec::Vec<u8> = noyaux::zeros(100); core::ptr::read_volatile(v.as_ptr().offset(i)) as i32 }
