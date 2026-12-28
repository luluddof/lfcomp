// Decodeur .lfc (v2 et v2.1) : entiers exacts, plusieurs fils, memes latents, mu et echelles que lfcomp.codec.parse.
use crate::noyaux::*;
use crate::sys::*;
use alloc::vec::Vec;
use core::arch::x86_64::*;
use core::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering::*};
const NIV: usize = 7;
const NH: usize = 48;
const PB: u32 = 22;
const TR: usize = 16;   // lignes par bande de contexte
const OR: usize = 4;    // lignes (niveau grossier) par bande de sortie
const NS: usize = 8;    // bandes de sortie en memoire
const SR: usize = 32;   // lignes par bande de synthese
#[inline(always)] fn nc(k: usize) -> usize { if k >= 1 { 3 } else { 1 } }
#[inline(always)] fn st(k: usize) -> usize { if k < 3 { k } else { 3 } }
const SC: [usize; 4] = [16, 32, 48, 48];

// --- poids -----------------------------------------------------------------------------
struct Lec<'a> { d: &'a [u8], p: usize }
impl<'a> Lec<'a> {
    fn i16(&mut self, n: usize) -> Vec<i16> { let r = self.d[self.p..self.p + 2 * n].chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]])).collect(); self.p += 2 * n; r }
    fn i32(&mut self, n: usize) -> Vec<i32> { let r = self.d[self.p..self.p + 4 * n].chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(); self.p += 4 * n; r }
    fn f32(&mut self, n: usize) -> Vec<f32> { self.i32(n).into_iter().map(|v| f32::from_bits(v as u32)).collect() }
}
struct Ar { w1: Vec<i16>, l1: Vec<i16>, x: [Option<ConvI>; 3], w2: Vec<i16>, b1: Vec<i32>, b2: Vec<i32>, w3: Vec<i32> }
struct Syn { inn: Vec<f32>, inb: Vec<f32>, r: Vec<ConvF> }
pub struct Poids {
    trunk: Vec<[ConvI; 3]>, out: Vec<ConvI>, ar: Vec<Ar>, aro: Vec<i32>, syn: Vec<Syn>, up: Vec<ConvF>,
    sout: Vec<f32>, lin: Vec<f32>, sb: Vec<f32>, half: Vec<f32>, st: Vec<f32>,
    t: Vec<i32>, sq: Vec<i32>, lg: Vec<i32>, lb: Vec<i32>, re: Vec<i32>, exp: Vec<i32>, inv: Vec<i32>,
}
fn tout(o: usize) -> Option<usize> { Some(o) }
impl Poids {
    pub fn lire(d: &[u8]) -> Option<Poids> {
        if d.len() < 1_000_000 || d[..4] != 0x4C464333u32.to_le_bytes() { return None; }
        let mut l = Lec { d, p: 4 };
        let (mut trunk, mut out, mut ar, mut syn, mut up) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 1..4 {
            let (w, b) = (l.i16(48 * 19 * 9), l.i16(48));
            let a = ConvI::new(&w, 19, 9, &b, 1, 20, tout, |c| if c < 19 { Some(c) } else { None });
            let (w, b) = (l.i16(48 * 48 * 9), l.i16(48)); let m0 = ConvI::new(&w, 48, 9, &b, 1, 48, tout, tout);
            let (w, b) = (l.i16(48 * 48 * 9), l.i16(48)); let m1 = ConvI::new(&w, 48, 9, &b, 1, 48, tout, tout);
            trunk.push([a, m0, m1]);
        }
        for n in [1usize, 3, 3, 3] {
            // blocs : [composante][place dans le carre 2x2], puis un bloc de contexte G (12 x 4)
            let co = 4 * (12 + 48 * n); let (w, b) = (l.i16(co * 48), l.i16(co));
            out.push(ConvI::new(&w, 48, 1, &b, 4 * n + 1, 48, move |o| {
                let (bl, j) = (o / 48, o % 48);
                Some(if bl < 4 * n { (12 + bl / 4 * 48 + j) * 4 + bl % 4 } else { (j % 12) * 4 + j / 12 })
            }, tout));
        }
        for s in 0..4 {
            let n = nc(s);
            let w1 = l.i16(n * NH * 48); let b1 = l.i16(n * NH); let l1 = l.i16(n * NH);
            let mut x = [None, None, None];
            if s > 0 { for c in 1..3 { let w = l.i16(NH * 2 * c * 9); x[c] = Some(ConvI::new(&w, 2 * c, 9, &[], 1, 2 * c, tout, tout)); } }
            let w2 = l.i16(n * NH * NH); let b2 = l.i16(n * NH); let w3 = l.i16(2 * n * NH);
            let e = |v: Vec<i16>| v.into_iter().map(|a| a as i32).collect::<Vec<i32>>();
            ar.push(Ar { w1, l1, x, w2, b1: e(b1), b2: e(b2), w3: e(w3) });
        }
        let aro = l.i16(38).into_iter().map(|a| a as i32).collect();
        for s in 0..4 {
            let (c, i) = (SC[s], SC[s] + 3 * nc(s) + 1);
            let (inn, inb) = (l.f32(c * i * 9), l.f32(c)); let mut r = Vec::new();
            for _ in 0..4 { let (w, b) = (l.f32(c * c * 9), l.f32(c)); r.push(ConvF::new(&w, c, 9, &b, 1, c, tout)); }
            syn.push(Syn { inn, inb, r });
        }
        for (s, t) in [(1usize, 0usize), (2, 1), (3, 2), (3, 3)] {
            let w = l.f32(4 * SC[t] * SC[s]); let n = SC[t];
            up.push(ConvF::new(&w, SC[s], 1, &[], 4, n, move |o| Some(o % n * 4 + o / n)));
        }
        let (sout, lin, sb, half, st) = (l.f32(3 * 16 * 9), l.f32(3 * 19), l.f32(3), l.f32(24), l.f32(256));
        let t = l.i32(3 * 192 * 33); let sq = l.i32(1794); let lg = l.i32(4096); let lb = l.i32(128); let re = l.i32(1025);
        let (exp, inv) = (l.i32(64 * 40 + 2), l.i32(128));
        for i in 0..1793 { let e = sq[i + 1] as i64 - sq[i] as i64; if e < 0 || e * 1023 >= 1 << 32 { return None; } }
        if l.p != d.len() { return None; }
        Some(Poids { trunk, out, ar, aro, syn, up, sout, lin, sb, half, st, t, sq, lg, lb, re, exp, inv })
    }
}

// --- flux --------------------------------------------------------------------------------
struct Flux<'a> { d: &'a [u8], p: usize, x: u64 }
impl<'a> Flux<'a> {
    #[inline(always)] fn mot(&mut self) -> bool {
        if self.p + 4 > self.d.len() { return false; }
        let v = unsafe { (self.d.as_ptr().add(self.p) as *const u32).read_unaligned() };
        self.x = self.x << 32 | v as u64; self.p += 4; true
    }
}
#[inline(always)] unsafe fn queue(d: i64, inv: i64, e: *const i32) -> i64 {
    let p = d * inv; let i = p >> 16;
    if i >= 64 * 40 { return 0; }
    let (a, b) = (*e.add(i as usize) as i64, *e.add(i as usize + 1) as i64);
    (a - (((a - b) * (p & 0xFFFF)) >> 16)) >> 1
}
#[inline(always)] unsafe fn cdf(n: i64, mu: i64, inv: i64, am: i64, e: *const i32) -> i64 {
    if n <= -am { return 0; }
    if n > am { return 1 << PB; }
    let d = (2 * n - 1) * 32 - 2 * mu;
    let c = if d < 0 { queue(-d, inv, e) } else { (1 << 30) - queue(d, inv, e) };
    ((c * ((1 << PB) - (2 * am + 1))) >> 30) + n + am
}
unsafe fn laplace(f: &mut Flux, mu: i64, inv: i64, am: i64, e: *const i32) -> Result<i64, i32> {
    let t = (f.x & ((1 << PB) - 1)) as i64;
    let mut n = ((mu + 16) >> 5).clamp(-am, am); let mut pas = 1;
    let (mut lo, mut hi);
    if cdf(n, mu, inv, am, e) <= t {
        lo = n; hi = n + 1;
        while cdf(hi, mu, inv, am, e) <= t { lo = hi; hi = (hi + pas).min(am + 1); pas *= 2; }
    } else {
        hi = n; lo = n - 1;
        while cdf(lo, mu, inv, am, e) > t { hi = lo; lo = (lo - pas).max(-am); pas *= 2; }
    }
    while hi - lo > 1 { let m = (lo + hi) >> 1; if cdf(m, mu, inv, am, e) <= t { lo = m } else { hi = m } }
    n = lo;
    let a = cdf(n, mu, inv, am, e); let q = cdf(n + 1, mu, inv, am, e) - a;
    f.x = (q as u64).wrapping_mul(f.x >> PB).wrapping_add((t - a) as u64);
    if f.x < 1 << 31 && !f.mot() { return Err(1); }
    Ok(n)
}

// --- melange adaptatif (mixing.py) ---------------------------------------------------------
#[derive(Clone, Copy)] #[repr(C)] struct Hc { h: i32, s: i32, c: i32, z: i32 }
struct Mel { w: Vec<i32>, h: Vec<Hc>, reste: i64 }
struct Vois { a: Vec<i32>, m: Vec<i32>, col: Vec<i64>, line: i64, pas: usize }
#[inline(always)] unsafe fn lg(v: u64, t: *const i32) -> i64 {
    let n = 63 - v.leading_zeros() as i64;
    (n << 16) + *t.add((((v << 12) >> n) - 4096) as usize) as i64
}
#[inline(always)] unsafe fn sq(t: i32, s: *const i32) -> i32 {
    let t = t.clamp(-904397, 904397) + (14 << 16); let i = (t >> 10) as usize; let a = *s.add(i);
    a + (((*s.add(i + 1) - a) as u32 * (t & 1023) as u32) >> 10) as i32
}
#[inline(always)] unsafe fn logit(h: i32, t: *const i32) -> i32 {
    let p = h.clamp(1074, (1 << 30) - 1074);
    (((lg(p as u64, t) - lg((1 << 30) as u64 - p as u64, t)) * 45426) >> 16) as i32
}
impl Mel {
    fn neuf(ok: &mut bool, pas: i64) -> Mel {
        let mut w: Vec<i32> = tente(4 * 5 * 40 * 16, ok); let h = tente(7 * 5 * 4096, ok);
        for b in w.chunks_exact_mut(16) {
            b[0] = 6710886; for q in 1..5 { b[q] = 1677722; } for q in 6..13 { b[q] = 719024; }
        }
        Mel { w, h, reste: pas }
    }
    #[inline(always)]
    unsafe fn symbole(&mut self, f: &mut Flux, p: &Poids, mu: i64, s: i64, y: usize, xx: usize, wd: usize, gi: usize, lev: i64, comp: i64, am: i64,
                      v: &mut Vois, pa: i64, sa: i64) -> Result<i64, i32> {
        let (lgt, sqt, lbt, ret, tt) = (p.lg.as_ptr(), p.sq.as_ptr(), p.lb.as_ptr(), p.re.as_ptr(), p.t.as_ptr());
        let pos = (y + 2) * v.pas + xx + 2; let (a, m, col) = (v.a.as_ptr().add(pos), v.m.as_ptr().add(pos), v.col.as_mut_ptr().add(xx));
        let (h1, h2) = (a.sub(v.pas), a.sub(2 * v.pas)); let mh = m.sub(v.pas);
        let c = (mu + 16) >> 5; let e = mu - (c << 5);
        let g = |q: *const i32| *q as i64;
        let sn = 10 * (g(a.sub(1)) + g(h1)) + 7 * (g(h1.sub(1)) + g(h1.add(1))) + 5 * (g(a.sub(2)) + g(h2));
        let lw = if xx > 3 && xx + 4 < wd { 32 * (*col.sub(4) + *col.sub(2) + *col.add(2) + *col.add(4)) + 77 * *col + 51 * v.line } else { 179 * *col + 77 * v.line };
        let (ln, ll) = ((lg(sn as u64 + 28, lgt) >> 8) - 2679, (lg(lw as u64 + 41943, lgt) >> 8) - 5376);
        let lb = *lbt.add(s as usize) as i64;
        let s1 = ((s * 32 + ((90 * (ln - lb)) >> 8) + 16) >> 5).clamp(-1, 151);
        let s2 = ((s * 32 + ((90 * (ll - lb)) >> 8) + 16) >> 5).clamp(-1, 151);
        let cn = if sn < 28 { 0 } else { ((2 * ((lg(sn as u64, lgt) >> 8) - 2679) + 3200) >> 8).clamp(1, 15) };
        let cl = if lw < 41943 { 0 } else { ((2 * ((lg(lw as u64, lgt) >> 8) - 5376) + 3200) >> 8).clamp(1, 19) };
        let cs = (s >> 2).min(24); let ee = (e.abs() >> 2).min(3); let gk = lev.min(4) * 3 + comp; let c15 = cs.min(15);
        let ctx = [gk * 256 + (s >> 1).min(63) * 4 + ee, gk * 256 + cn * 16 + cl.min(15), cl * 32 + cs, cn * 32 + cs,
            (g(m.sub(1)).min(3) * 64 + g(mh).min(3) * 16 + g(mh.add(1)).min(3) * 4 + g(mh.sub(1)).min(3)) * 16 + c15,
            (pa * 4 + sa) * 128 + c15 * 8 + comp.min(1) * 4 + ee, s * 32 + e + 16];
        let ff = e + 16; let a3 = (s >> 1).min(39);
        let wi = [gi, 40 + a3 as usize, 80 + cn as usize, 120 + cl as usize];
        let (mut k, mut sg, mut val) = (0i64, 1i64, c);
        let lo32 = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        loop {
            let kb = k.min(4) as usize; let tb = tt.add((k.min(2) * 192 * 33 + ff) as usize);
            let t = |i: i64| *tb.add((i * 33) as usize);
            let x0 = t(s + 24);
            let hp = self.h.as_mut_ptr().add(kb * 7 * 4096);
            let mut hx = [core::ptr::null_mut::<Hc>(); 7];
            for q in 0..7 {
                let r = hp.add(q * 4096 + ctx[q] as usize); hx[q] = r;
                if (*r).c == 0 { let h = sq(x0, sqt); *r = Hc { h, s: logit(h, lgt), c: 8, z: 0 }; }
            }
            let xa = _mm256_setr_epi32(x0, t(s + 29), t(s + 19), t(s1 + 24), t(s2 + 24), 19661, (*hx[0]).s, (*hx[1]).s);
            let xb = _mm256_setr_epi32((*hx[2]).s, (*hx[3]).s, (*hx[4]).s, (*hx[5]).s, (*hx[6]).s, 0, 0, 0);
            let (xao, xbo) = (_mm256_srli_epi64(xa, 32), _mm256_srli_epi64(xb, 32));
            let mut wp = [core::ptr::null_mut::<i32>(); 4]; let mut w = [_mm256_setzero_si256(); 8]; let mut so = [_mm256_setzero_si256(); 4];
            for i in 0..4 {
                wp[i] = self.w.as_mut_ptr().add((kb * 160 + wi[i]) * 16);
                let (a, b) = (l32(wp[i]), l32(wp[i].add(8))); w[2 * i] = a; w[2 * i + 1] = b;
                so[i] = _mm256_add_epi64(_mm256_add_epi64(_mm256_mul_epi32(a, xa), _mm256_mul_epi32(_mm256_srli_epi64(a, 32), xao)),
                                         _mm256_add_epi64(_mm256_mul_epi32(b, xb), _mm256_mul_epi32(_mm256_srli_epi64(b, 32), xbo)));
            }
            let u = _mm256_add_epi64(_mm256_unpacklo_epi64(so[0], so[1]), _mm256_unpackhi_epi64(so[0], so[1]));
            let v2 = _mm256_add_epi64(_mm256_unpacklo_epi64(so[2], so[3]), _mm256_unpackhi_epi64(so[2], so[3]));
            let su = _mm256_add_epi64(_mm256_permute2x128_si256(u, v2, 0x20), _mm256_permute2x128_si256(u, v2, 0x31));
            // |somme| < 13 * 2^28 * 2^20 < 2^52 : les 32 bits bas de (somme >> 24) suffisent
            let tv = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(_mm256_srli_epi64(su, 24), lo32));
            let mut ti = [0i32; 4]; _mm_storeu_si128(ti.as_mut_ptr() as _, tv);
            let pr = (sq((ti[0] + ti[1] + ti[2] + ti[3]) >> 2, sqt) >> 8).clamp(4, (1 << PB) - 4) as u64;
            let z = f.x; let r = z & ((1 << PB) - 1); let bit = r < pr;
            f.x = if bit { pr * (z >> PB) + r } else { ((1 << PB) - pr) * (z >> PB) + (r - pr) };
            if f.x < 1 << 31 && !f.mot() { return Err(1); }
            let g = if bit { 1i32 << 30 } else { 0 };
            // sq() sur 4 voies
            let tc = _mm_add_epi32(_mm_max_epi32(_mm_min_epi32(tv, _mm_set1_epi32(904397)), _mm_set1_epi32(-904397)), _mm_set1_epi32(14 << 16));
            let ix = _mm_srai_epi32(tc, 10); let (q0, q1) = (_mm_i32gather_epi32::<4>(sqt, ix), _mm_i32gather_epi32::<4>(sqt.add(1), ix));
            let sv = _mm_add_epi32(q0, _mm_srli_epi32(_mm_mullo_epi32(_mm_sub_epi32(q1, q0), _mm_and_si128(tc, _mm_set1_epi32(1023))), 10));
            let mut ev = [0i32; 4]; _mm_storeu_si128(ev.as_mut_ptr() as _, _mm_sub_epi32(_mm_set1_epi32(g), sv));
            let (mn, mx) = (_mm256_set1_epi32(-(1 << 28)), _mm256_set1_epi32(1 << 28));
            for i in 0..4 {
                let e = _mm256_set1_epi32(ev[i]);
                // |e x| < 2^51, donc (e x) >> 31 tient sur 32 bits : bits 31..62 du produit
                let d = |x: V, xo: V| _mm256_blend_epi32(_mm256_srli_epi64(_mm256_mul_epi32(e, x), 31), _mm256_slli_epi64(_mm256_mul_epi32(e, xo), 1), 0xAA);
                let b = |w: V, d: V| _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(w, d), mn), mx);
                s32(wp[i], b(w[2 * i], d(xa, xao))); s32(wp[i].add(8), b(w[2 * i + 1], d(xb, xbo)));
            }
            for q in 0..7 {
                let r = &mut *hx[q]; let n = (r.c + 1).min(1000); r.c = n;
                r.h += (((g - r.h) as i64 * *ret.add(n as usize) as i64) >> 16) as i32;
                r.s = logit(r.h, lgt);
            }
            if k == 0 { if bit { break; } } else if k == 1 { sg = if bit { 1 } else { -1 }; } else if bit { val = c + sg * (k - 1); break; }
            k += 1;
            // un vrai fichier ne depasse jamais am, et chaque pas coute des bits : on borne le temps d'un fichier piege
            self.reste -= 1;
            if self.reste < 0 || (k >= 2 && (c + sg * (k - 1)).abs() > am) { return Err(1); }
        }
        let d = (32 * val - mu).abs();
        *v.a.as_mut_ptr().add(pos) = d as i32; *v.m.as_mut_ptr().add(pos) = val.abs() as i32;
        *col += (((d << 8) - *col) * 51) >> 8; v.line += (((d << 8) - v.line) * 26) >> 8;
        Ok(val)
    }
}

// --- etat partage ----------------------------------------------------------------------------
struct Grille { h: usize, w: usize, lat: [Vec<i32>; 3], mu: [Vec<i32>; 3], si: [Vec<u8>; 3], g: [Vec<i16>; 2],
    t: [Vec<i16>; 2], tmx: Vec<[i16; 96]>, f: Vec<f32>, lin: Vec<f32>, dec: AtomicUsize }
const MG: usize = 3; // marge des latents
impl Grille { #[inline(always)] fn pas(&self) -> usize { self.w + 8 } }
#[derive(Clone, Copy, PartialEq)] enum Genre { Tronc, Sortie, Syn }
struct Tache { g: Genre, k: usize, c: usize, s: usize, seq: usize, etat: AtomicU32 } // 0 libre, 1 prise, 2 finie
struct Etat<'a> {
    p: &'a Poids, g: Vec<Grille>, li: i32, sin: Vec<ConvF>, sout: ConvF, lin: Vec<f32>, sb: Vec<f32>, half: Vec<f32>,
    taches: Vec<Tache>, synt: usize, i_tr: [usize; 8], i_syn: [usize; 8], ps: Vec<Vec<i32>>, conso: AtomicUsize,
    epoque: AtomicU32, dort: AtomicU32, stop: AtomicBool, err: AtomicI32, img: *mut u8,
}
unsafe impl<'a> Sync for Etat<'a> {}
struct Brouillon { i: [Vec<i16>; 2], x: Vec<i32>, a: [Vec<i16>; 2], sale: Vec<bool>, f: [Vec<f32>; 3], tmp: Vec<f32>, l: Vec<i32> }
impl Brouillon {
    fn neuf(w: usize, ok: &mut bool) -> Brouillon {
        let w1 = (w + 1) / 2 + 2; let n = (TR + 8) * w1 * 48; let m = (SR + 14) * (w + 2) * 24 + (SR + 14) * (w1 + 2) * 64;
        Brouillon { i: [tente((TR + 8) * w1 * 20, ok), tente((TR + 8) * w1 * 20, ok)], x: tente(n, ok), a: [tente(n, ok), tente(n, ok)], sale: tente(TR + 8, ok),
            f: [tente(m, ok), tente(m, ok), tente(m, ok)], tmp: tente(4 * w + 64, ok), l: tente(w1 * 48, ok) }
    }
}
#[inline(always)] unsafe fn mu_t<T>(v: &Vec<T>) -> *mut T { v.as_ptr() as *mut T }

impl<'a> Etat<'a> {
    fn signal(&self) { self.epoque.fetch_add(1, SeqCst); if self.dort.load(SeqCst) > 0 { unsafe { WakeByAddressAll(self.epoque.as_ptr()) } } }
    fn attend(&self, e: u32) {
        for _ in 0..200 { if self.epoque.load(Acquire) != e { return; } core::hint::spin_loop(); }
        self.dort.fetch_add(1, SeqCst);
        if self.epoque.load(SeqCst) == e { unsafe { WaitOnAddress(self.epoque.as_ptr(), &e, 4, 50); } }
        self.dort.fetch_sub(1, SeqCst);
    }
    fn faite(&self, i: usize) -> bool { self.taches[i].etat.load(Acquire) == 2 }
    fn prete(&self, t: &Tache) -> bool {
        let g = &self.g[t.k]; let d = g.dec.load(Acquire);
        match t.g {
            Genre::Tronc => d >= g.h.min((t.s + 1) * TR + 3),
            Genre::Sortie => t.seq < self.conso.load(Acquire) + NS && self.faite(self.i_tr[t.k] + t.s * OR / TR),
            Genre::Syn => {
                let e = if t.k == 0 { 6 } else { 5 }; let r1 = ((t.s + 1) * SR).min(g.h);
                if d < g.h.min(r1 + e) { return false; }
                if t.k + 1 == NIV { return true; }
                let b = ((r1 + e).min(g.h) / 2 + 3).min(self.g[t.k + 1].h); let a = (t.s * SR).saturating_sub(e) / 2; let a = a.saturating_sub(3);
                (a / SR..(b + SR - 1) / SR).all(|s| self.faite(self.i_syn[t.k + 1] + s))
            }
        }
    }
    /// Prend et fait une tache prete. ctx : seulement le contexte.
    unsafe fn travaille(&self, b: &mut Brouillon, ctx: bool) -> bool {
        let n = if ctx { self.synt } else { self.taches.len() };
        for t in &self.taches[..n] {
            if t.etat.load(Relaxed) == 0 && self.prete(t) && t.etat.compare_exchange(0, 1, AcqRel, Relaxed).is_ok() {
                let r = match t.g { Genre::Tronc => self.tronc(t.k, t.s, b), Genre::Sortie => self.sortie(t, b), Genre::Syn => { self.synth(t.k, t.s, b); Ok(()) } };
                if let Err(e) = r { self.err.store(e, SeqCst); self.stop.store(true, SeqCst); }
                t.etat.store(2, Release); self.signal();
                return true;
            }
        }
        false
    }
    fn fini(&self) -> bool { self.stop.load(Acquire) || self.taches.iter().all(|t| t.etat.load(Acquire) == 2) }

    /// Contexte du niveau k (k >= 1), lignes s*TR.. : activations juste avant la couche de sortie.
    unsafe fn tronc(&self, k: usize, s: usize, b: &mut Brouillon) -> Result<(), i32> {
        let g = &self.g[k]; let (h, w, wi) = (g.h as isize, g.w, g.w + 2); let cv = &self.p.trunk[st(k) - 1];
        let (r0, r1) = ((s * TR) as isize, ((s + 1) * TR).min(g.h) as isize); let o = r0 - 3; // ligne 0 des tampons
        let mut mx = [0u32; 32]; let mut gh = [0u32; 12];
        for y in r0 - 3..r1 + 3 {
            let q = ((y - o) as usize) * wi * 20; let (il, ih) = (b.i[0].as_mut_ptr().add(q), b.i[1].as_mut_ptr().add(q));
            core::ptr::write_bytes(il, 0, wi * 20); core::ptr::write_bytes(ih, 0, wi * 20);
            if y < 0 || y >= h { continue; }
            for x in 0..w {
                let (l, u) = (il.add(20 * (x + 1)), ih.add(20 * (x + 1)));
                if !g.g[0].is_empty() {
                    let e = (y as usize * w + x) * 12;
                    for c in 0..12 { let (a, z) = (*g.g[0].as_ptr().add(e + c), *g.g[1].as_ptr().add(e + c)); *l.add(c) = a; *u.add(c) = z; mx[c] = mx[c].max(a.unsigned_abs() as u32); gh[c] = gh[c].max(z.unsigned_abs() as u32); }
                }
                for c in 0..3 { let v = *g.lat[c].as_ptr().add((y as usize + MG) * g.pas() + x + MG); *l.add(12 + c) = v as i16; *l.add(15 + c) = v.unsigned_abs() as i16; let a = v.unsigned_abs(); mx[12 + c] = mx[12 + c].max(a); mx[15 + c] = mx[15 + c].max(a); }
                *l.add(18) = self.li as i16;
            }
        }
        mx[18] = self.li.unsigned_abs();
        let mut te: Vec<Terme> = Vec::with_capacity(32);
        for p in 0..6 { te.push((0, p, 0, mx[2 * p], mx[2 * p + 1])); }
        for p in 6..9 { te.push((0, p, 12 - k as u32, mx[2 * p], mx[2 * p + 1])); }
        te.push((0, 9, 10, mx[18], 0));
        for p in 0..6 { te.push((1, p, 15, gh[2 * p], gh[2 * p + 1])); }
        let pl = plan(&cv[0], 0, 1, &te)?; let mut borne = pl.borne >> 12;
        let ta = cases(20, wi * 20);
        for y in (r0 - 2).max(0)..(r1 + 2).min(h) {
            let q = ((y - o) as usize * wi + 1) * 20;
            ligne(&cv[0], 0, &pl, [b.i[0].as_ptr().add(q), b.i[1].as_ptr().add(q)], &ta, w, b.x.as_mut_ptr().add((y - o) as usize * w * 48), 48);
        }
        let ta = cases(48, wi * 48); 
        for i in 1..3isize {
            let m = 3 - i; let mut mx = [0i16; 96]; // lignes d'entree : r0-m..r1+m
            for y in r0 - m..r1 + m {
                let l = (y - o) as usize; let q = l * wi * 48; let (al, ah) = (b.a[0].as_mut_ptr().add(q), b.a[1].as_mut_ptr().add(q));
                if b.sale[l] { core::ptr::write_bytes(ah, 0, wi * 48); b.sale[l] = false; }
                if y < 0 || y >= h { core::ptr::write_bytes(al, 0, wi * 48); continue; }
                core::ptr::write_bytes(al, 0, 48); core::ptr::write_bytes(al.add((w + 1) * 48), 0, 48);
                b.sale[l] = act_ligne(b.x.as_ptr().add(l * w * 48), w, al.add(48), ah.add(48), &mut mx);
            }
            let pl = self.plan48(&cv[i as usize], 0, 1, &mx)?;
            for y in (r0 - m + 1).max(0)..(r1 + m - 1).min(h) {
                let l = (y - o) as usize; let q = (l * wi + 1) * 48;
                ligne(&cv[i as usize], 0, &pl, [b.a[0].as_ptr().add(q), b.a[1].as_ptr().add(q)], &ta, w, b.l.as_mut_ptr(), 48);
                let x = b.x.as_mut_ptr().add(l * w * 48);
                for j in 0..w * 6 { s32(x.add(8 * j), _mm256_add_epi32(l32(x.add(8 * j)), l32(b.l.as_ptr().add(8 * j)))); }
            }
            borne += pl.borne >> 12;
        }
        // la place des lignes depend du niveau : on remet a zero avant de rendre le brouillon
        for l in 0..TR + 6 { if b.sale[l] { core::ptr::write_bytes(b.a[1].as_mut_ptr().add(l * wi * 48), 0, wi * 48); b.sale[l] = false; } }
        if borne >= 1 << 30 { return Err(NON); }
        let mut mx = [0i16; 96];
        for y in r0..r1 { let q = y as usize * w * 48; act_ligne(b.x.as_ptr().add((y - o) as usize * w * 48), w, mu_t(&g.t[0]).add(q), mu_t(&g.t[1]).add(q), &mut mx); }
        *mu_t(&g.tmx).add(s) = mx;
        Ok(())
    }
    fn plan48(&self, c: &ConvI, b0: usize, b1: usize, mx: &[i16; 96]) -> Result<Plan, i32> {
        let mut te: Vec<Terme> = Vec::with_capacity(48);
        for q in 0..2 { for p in 0..24 { te.push((q, p, 15 * q as u32, mx[48 * q + 2 * p] as u32, mx[48 * q + 2 * p + 1] as u32)); } }
        plan(c, b0, b1, &te)
    }
    /// Couche de sortie du niveau k pour la composante c du niveau k-1 (et G si c = 0).
    unsafe fn sortie(&self, t: &Tache, b: &mut Brouillon) -> Result<(), i32> {
        let (g, f) = (&self.g[t.k], &self.g[t.k - 1]); let cv = &self.p.out[if t.k >= 4 { 3 } else { t.k - 1 }];
        let mx = &g.tmx[t.s * OR / TR]; let pl = self.plan48(cv, 4 * t.c, 4 * t.c + 4, mx)?;
        let gg = t.c == 0 && t.k > 1; let bg = cv.nb - 1; let plg = if gg { Some(self.plan48(cv, bg, bg + 1, mx)?) } else { None };
        let out = mu_t(&self.ps[t.seq % NS]); let (w, w2) = (g.w, f.w); let ta = [0isize; 9]; let pt = w * 2 * 48;
        let lg = &mut b.l;
        for y in t.s * OR..((t.s + 1) * OR).min(g.h) {
            let q = y * w * 48; let src = [g.t[0].as_ptr().add(q), g.t[1].as_ptr().add(q)]; let yo = (y - t.s * OR) * 2;
            for r in 0..2 { for s in 0..2 { ligne(cv, 4 * t.c + 2 * r + s, &pl, src, &ta, w, out.add((yo + r) * pt + s * 48), 96); } }
            if let Some(p) = &plg {
                ligne(cv, bg, p, src, &ta, w, lg.as_mut_ptr(), 48);
                for r in 0..2 { let yy = 2 * y + r; if yy >= f.h { continue; } for x in 0..w2 { for c in 0..12 {
                    let v = *lg.as_ptr().add(x / 2 * 48 + (2 * r + (x & 1)) * 12 + c); let e = (yy * w2 + x) * 12 + c;
                    let gros = v != v as i16 as i32;
                    *mu_t(&f.g[0]).add(e) = if gros { (v & 32767) as i16 } else { v as i16 }; *mu_t(&f.g[1]).add(e) = if gros { (v >> 15) as i16 } else { 0 };
                } } }
            }
        }
        Ok(())
    }

    /// Synthese (float32) des lignes s*SR.. du niveau k.
    unsafe fn synth(&self, k: usize, s: usize, b: &mut Brouillon) {
        let g = &self.g[k]; let (h, w, wi, n, cc) = (g.h as isize, g.w, g.w + 2, nc(k), SC[st(k)]); let ci = cc + 3 * n + 1;
        let (r0, r1) = ((s * SR) as isize, ((s + 1) * SR).min(g.h) as isize); let e: isize = if k == 0 { 1 } else { 0 }; let o = r0 - 5 - e;
        let a = self.p.st[(self.li + 128) as usize] * (1.0 / (1u32 << k) as f32); let l4 = self.li as f32 / 4.0;
        let (pi, px, pz) = (b.f[0].as_mut_ptr(), b.f[1].as_mut_ptr(), b.f[2].as_mut_ptr());
        for y in o..r1 + 5 + e {
            let q = pi.add((y - o) as usize * wi * ci); core::ptr::write_bytes(q, 0, wi * ci);
            if y < 0 || y >= h { continue; }
            for x in 0..w {
                let u = q.add((x + 1) * ci);
                if k + 1 < NIV { let f = g.f.as_ptr().add((y as usize * w + x) * cc); let mut j = 0; while j < cc { _mm256_storeu_ps(u.add(j), _mm256_loadu_ps(f.add(j))); j += 8; } }
                for c in 0..n {
                    let i = y as usize * w + x; let v = *g.lat[c].as_ptr().add((y as usize + MG) * g.pas() + x + MG) as f32;
                    let ls = (*g.si[c].as_ptr().add(i) as f32 / 8.0 - 5.0).max(-5.0).min(6.0);
                    *u.add(cc + c) = v * a * 10.0; *u.add(cc + n + c) = *g.mu[c].as_ptr().add(i) as f32 / 32.0 * a * 10.0; *u.add(cc + 2 * n + c) = (ls - k as f32) / 4.0;
                }
                *u.add(cc + 3 * n) = l4;
            }
        }
        let nul = core::ptr::null::<f32>(); let t = cases(ci, wi * ci); let tc = cases(cc, wi * cc);
        // px : x avec marges ; pi sert ensuite pour les activations, pz pour z
        for y in (r0 - 4 - e).max(0)..(r1 + 4 + e).min(h) { let q = (y - o) as usize * wi + 1; lignef(&self.sin[st(k)], 0, pi.add(q * ci), &t, w, px.add(q * cc), cc, nul); }
        let act = |src: *const f32, y: isize| {
            let q = pi.add((y - o) as usize * wi * cc);
            if y < 0 || y >= h { core::ptr::write_bytes(q, 0, wi * cc); return; }
            core::ptr::write_bytes(q, 0, cc); core::ptr::write_bytes(q.add((w + 1) * cc), 0, cc);
            hsw(src.add(((y - o) as usize * wi + 1) * cc), w * cc, q.add(cc));
        };
        let cv = &self.p.syn[st(k)].r; let mut m = 4 + e;
        for i in 0..2 {
            for y in r0 - m..r1 + m { act(px, y); }
            m -= 1;
            for y in (r0 - m).max(0)..(r1 + m).min(h) { let q = ((y - o) as usize * wi + 1) * cc; lignef(&cv[2 * i], 0, pi.add(q), &tc, w, pz.add(q), cc, nul); }
            for y in r0 - m..r1 + m { act(pz, y); }
            m -= 1;
            for y in (r0 - m).max(0)..(r1 + m).min(h) { let q = ((y - o) as usize * wi + 1) * cc; lignef(&cv[2 * i + 1], 0, pi.add(q), &tc, w, px.add(q), cc, px.add(q)); }
        }
        for y in r0 - e..r1 + e { act(px, y); }
        // partie lineaire
        let j0 = if k == 0 { 0 } else { 1 + 3 * (k - 1) };
        let hf = &self.half[if k + 1 < NIV { 4 * k } else { 0 }..]; let ker = [[hf[3], hf[1], hf[0], hf[2]], [hf[2], hf[0], hf[1], hf[3]]];
        for d in 0..3 { for y in r0 as usize..r1 as usize {
            let l = mu_t(&g.lin).add((d * g.h + y) * w);
            if k + 1 < NIV {
                let q = &self.g[k + 1]; let base = ((y + 1) / 2) as isize - 2; let c = ker[y & 1]; let tmp = b.tmp.as_mut_ptr();
                let li = |i: isize| q.lin.as_ptr().add((d * q.h + (base + i).clamp(0, q.h as isize - 1) as usize) * q.w);
                let (a0, a1, a2, a3) = (li(0), li(1), li(2), li(3));
                for x in 0..q.w { *tmp.add(x + 2) = *a0.add(x) * c[0] + *a1.add(x) * c[1] + *a2.add(x) * c[2] + *a3.add(x) * c[3]; }
                let (z0, z1) = (*tmp.add(2), *tmp.add(q.w + 1)); *tmp = z0; *tmp.add(1) = z0; *tmp.add(q.w + 2) = z1; *tmp.add(q.w + 3) = z1;
                let (c0, c1) = (ker[0], ker[1]);
                for x in 0..w / 2 {
                    let u = tmp.add(x);
                    *l.add(2 * x) = *u * c0[0] + *u.add(1) * c0[1] + *u.add(2) * c0[2] + *u.add(3) * c0[3];
                    *l.add(2 * x + 1) = *u.add(1) * c1[0] + *u.add(2) * c1[1] + *u.add(3) * c1[2] + *u.add(4) * c1[3];
                }
                if w & 1 == 1 { let u = tmp.add(w / 2); *l.add(w - 1) = *u * c0[0] + *u.add(1) * c0[1] + *u.add(2) * c0[2] + *u.add(3) * c0[3]; }
            } else { core::ptr::write_bytes(l, 0, w); }
            for c in 0..n { let co = self.lin[d * 19 + j0 + c]; let la = g.lat[c].as_ptr().add((y + MG) * g.pas() + MG); for x in 0..w { *l.add(x) += co * (*la.add(x) as f32 * a); } }
        } }
        if k > 0 {
            let f = &self.g[k - 1]; let cu = &self.p.up[if k >= 4 { 3 } else { k - 1 }]; let co = cu.co; let t0 = [0isize; 9];
            for y in r0 as usize..r1 as usize { for r in 0..2 { if 2 * y + r >= f.h { continue; } for s in 0..2 {
                let nw = (f.w + 1 - s) / 2; let src = pi.add(((y as isize - o) as usize * wi + 1) * cc);
                lignef(cu, 2 * r + s, src, &t0, nw, mu_t(&f.f).add(((2 * y + r) * f.w + s) * co), 2 * co, nul);
            } } }
        } else {
            for y in r0 as usize..r1 as usize {
                let q = ((y as isize - o) as usize * wi + 1) * 16; let r = b.tmp.as_mut_ptr();
                let z = pz; lignef(&self.sout, 0, pi.add(q), &tc, w, z, 8, nul); let _ = r;
                for d in 0..3 { let l = g.lin.as_ptr().add((d * g.h + y) * w); let im = self.img.add(3 * y * w + d);
                    for x in 0..w {
                        let v = (*l.add(x) + self.sb[d] + *z.add(8 * x + d) / 10.0) * 255.0;
                        *im.add(3 * x) = _mm_cvtss_si32(_mm_min_ss(_mm_max_ss(_mm_set_ss(v), _mm_setzero_ps()), _mm_set_ss(255.0))) as u8;
                    } }
            }
        }
    }
}
/// Etat fixe du calcul flottant (arrondi au plus proche, denormaux gardes) : l'image ne depend pas du programme appelant.
const CSR: u32 = 0x1F80;
struct Arg<'a> { e: &'a Etat<'a>, prio: i32, b: *mut Brouillon, n: AtomicUsize }
#[allow(deprecated)]
unsafe extern "system" fn fil(p: *mut u8) -> u32 {
    let a = &*(p as *const Arg); let e = a.e; SetThreadPriority(GetCurrentThread(), a.prio); _mm_setcsr(CSR);
    let b = &mut *a.b.add(a.n.fetch_add(1, SeqCst));
    loop {
        let ep = e.epoque.load(SeqCst);
        if e.fini() { return 0; }
        if !e.travaille(b, false) { e.attend(ep); }
    }
}

// --- decodeur --------------------------------------------------------------------------------
struct Bits<'a> { d: &'a [u8], p: usize }
impl<'a> Bits<'a> { fn lit(&mut self, n: usize) -> i32 { let mut v = 0; for _ in 0..n { v = v * 2 + if self.p / 8 < self.d.len() { (self.d[self.p >> 3] >> (7 - (self.p & 7)) & 1) as i32 } else { 0 }; self.p += 1; } v } }
/// Un ecart v/2^q ajoute a un poids float32, comme codec._header.
fn aj(b: f32, v: i64, q: i32) -> f32 { (b as f64 + v as f64 / (1i64 << q) as f64) as f32 }
fn entier(x: f32) -> i32 { unsafe { _mm_cvtsd_si32(_mm_set_sd(x as f64 * 4096.0)) } } // arrondi au pair, comme torch.round

#[repr(C)] pub struct Trace { pub lat: *mut i32, pub mu: *mut i32, pub si: *mut i32, pub t: *mut f64 }

pub unsafe fn taille(d: &[u8]) -> Option<(usize, usize, u8)> {
    if d.len() < 17 || (d[0] != 0xC6 && d[0] != 0xC7 && d[0] != 0xC8) { return None; }
    let u = |i: usize| u16::from_le_bytes([d[i], d[i + 1]]) as usize;
    if u(3) == 0 || u(5) == 0 { return None; }
    Some((u(3), u(5), d[1]))
}
/// Memoire necessaire, en octets (un peu plus que la somme des tampons).
pub fn memoire(w: usize, h: usize, nf: usize) -> u64 {
    let mut s = 16u64 << 20; let (mut m1, mut m2) = (0u64, 0u64);
    for k in 0..NIV {
        let (gh, gw) = ((h as u64 + (1 << k) - 1) >> k, (w as u64 + (1 << k) - 1) >> k); let n = gh * gw; let c = nc(k) as u64;
        s += c * ((gh + 6) * (gw + 8) * 4 + n * 5) + n * (4 * SC[st(k)] as u64 + 12);
        if k > 0 { s += n * (192 + 48) + gh * 8; m2 = m2.max(gw * 768 * 2 * OR as u64 / 2); }
        m1 = m1.max(n + (gh + 3) * (gw / 8 + 10) + (gh + 2) * (gw + 4) * 8 + gw * 392 + if k > 0 { (gh + 2) * (gw + 2) * 8 } else { 0 });
    }
    let w = w as u64; let w1 = (w + 1) / 2 + 2; let (tr, sr) = (TR as u64 + 8, SR as u64 + 14);
    let b = tr * w1 * (80 + 384) + 12 * sr * ((w + 2) * 24 + (w1 + 2) * 64) + 16 * w + w1 * 192 + 4096;
    s + m1 + m2 * NS as u64 + b * nf as u64 + h as u64 * 200 + (nf as u64) * (1 << 20)
}
/// 0 : bon ; 1 : fichier abime ; 2 : image rendue mais fin de flux fausse (fichier modifie) ; 3 : hors des bornes prouvees ;
/// 4 : memoire refusee (plus que lim octets, ou plus rien de libre).
#[allow(deprecated)]
pub unsafe fn decode(p: &Poids, d: &[u8], img: *mut u8, nf: usize, lim: u64, tr: Option<&Trace>) -> i32 {
    let csr = _mm_getcsr(); _mm_setcsr(CSR);
    let r = decode2(p, d, img, nf.clamp(1, 64), lim, tr);
    _mm_setcsr(csr & !0x3F); r
}
unsafe fn decode2(p: &Poids, d: &[u8], img: *mut u8, mut nf: usize, lim: u64, tr: Option<&Trace>) -> i32 {
    let Some((w, h, _)) = taille(d) else { return 1 };
    let t0 = horloge(); let mel = d[0] != 0xC6; let deux = d[0] == 0xC8; let mut d = d; let li = d[2] as i8 as i32; let am = u16::from_le_bytes([d[7], d[8]]) as i64;
    if am > 32767 { return NON; }
    while nf > 1 && memoire(w, h, nf) > lim { nf -= 1; }    // moins de fils plutot qu'un refus : l'image est la meme
    if memoire(w, h, nf) > lim { return 4; }
    let mut ok = true;
    // ecarts de poids
    let mut br = Bits { d: &d[9..], p: 0 };
    let (mut b1, mut b2, mut w3): (Vec<Vec<i32>>, Vec<Vec<i32>>, Vec<Vec<i32>>) = (p.ar.iter().map(|a| a.b1.clone()).collect(), p.ar.iter().map(|a| a.b2.clone()).collect(), p.ar.iter().map(|a| a.w3.clone()).collect());
    let mut aro = p.aro.clone(); let mut inb: Vec<Vec<f32>> = p.syn.iter().map(|s| s.inb.clone()).collect();
    let (mut sout, mut lin, mut sb, mut half) = (p.sout.clone(), p.lin.clone(), p.sb.clone(), p.half.clone());
    let mut sp = [None; 21]; for i in 0..21 { if br.lit(1) == 1 { let q = br.lit(4); sp[i] = Some((q, br.lit(7))); } }
    let deb = 9 + (br.p + 7) / 8;
    let mut d2: &[u8] = &[];
    let deb = if deux { if deb + 20 > d.len() { return 1; } let n1 = u32::from_le_bytes([d[deb], d[deb + 1], d[deb + 2], d[deb + 3]]) as usize; let q = deb + 4;
        if n1 < 8 || n1 % 4 != 0 || n1 > d.len() - q - 8 || (d.len() - q) % 4 != 0 { return 1; } d2 = &d[q + n1..]; d = &d[..q + n1]; q } else { deb };
    let mut f2 = Flux { d: d2, p: 0, x: 0 }; if deux { f2.mot(); f2.mot(); }
    if deb + 8 > d.len() || (d.len() - deb) % 4 != 0 { return 1; }
    let mut f = Flux { d: &d[deb..], p: 0, x: 0 };
    if !f.mot() || !f.mot() { return 1; }
    let (ex, iv) = (p.exp.as_ptr(), p.inv.as_ptr());
    for i in 0..21 {
        let Some((q, si)) = sp[i] else { continue };
        let mut un = |f: &mut Flux| laplace(f, 0, *iv.add(si as usize) as i64, 4095, ex);
        macro_rules! ent { ($v:expr) => { for x in $v.iter_mut() { match un(&mut f) { Ok(v) => *x = entier(aj(*x as f32 / 4096.0, v, q)), Err(e) => return e } } } }
        macro_rules! flo { ($v:expr) => { for x in $v.iter_mut() { match un(&mut f) { Ok(v) => *x = aj(*x, v, q), Err(e) => return e } } } }
        match i { 0..=11 => match i % 3 { 0 => ent!(b1[i / 3]), 1 => ent!(b2[i / 3]), _ => ent!(w3[i / 3]) }, 12 => ent!(aro), 13..=16 => flo!(inb[16 - i]),
            17 => flo!(sout), 18 => flo!(lin), 19 => flo!(sb), _ => flo!(half) }
    }
    let sin: Vec<ConvF> = (0..4).map(|s| ConvF::new(&p.syn[s].inn, SC[s] + 3 * nc(s) + 1, 9, &inb[s], 1, SC[s], tout)).collect();
    let sout = ConvF::new(&sout, 16, 9, &[], 1, 8, |o| if o < 3 { Some(o) } else { None });
    // grilles et taches
    let mut g = Vec::new();
    for k in 0..NIV {
        let (gh, gw) = ((h + (1 << k) - 1) >> k, (w + (1 << k) - 1) >> k); let n = gh * gw; let z = |c: usize, m: usize| if c < nc(k) { m } else { 1 };
        let ctx = |m: usize| if k > 0 { m } else { 1 };
        let gn = if k > 0 && k + 1 < NIV { n * 12 } else { 0 };
        g.push(Grille { h: gh, w: gw, lat: core::array::from_fn(|c| tente(z(c, (gh + 6) * (gw + 8)), &mut ok)), mu: core::array::from_fn(|c| tente(z(c, n), &mut ok)), si: core::array::from_fn(|c| tente(z(c, n), &mut ok)),
            g: if gn > 0 { [tente(gn, &mut ok), tente(gn, &mut ok)] } else { [Vec::new(), Vec::new()] }, t: [tente(ctx(n * 48), &mut ok), tente(ctx(n * 48), &mut ok)], tmx: tente(gh / TR + 1, &mut ok),
            f: tente(n * SC[st(k)], &mut ok), lin: tente(3 * n, &mut ok), dec: AtomicUsize::new(0) });
    }
    let mut ta: Vec<Tache> = Vec::new(); let (mut i_tr, mut i_syn, mut i_out) = ([0; 8], [0; 8], [[0usize; 3]; 8]); let (mut seq, mut mp) = (0, 1);
    for k in (1..NIV).rev() {
        i_tr[k] = ta.len(); for s in 0..(g[k].h + TR - 1) / TR { ta.push(Tache { g: Genre::Tronc, k, c: 0, s, seq: 0, etat: AtomicU32::new(0) }); }
        for c in 0..nc(k - 1) { i_out[k][c] = ta.len(); for s in 0..(g[k].h + OR - 1) / OR { ta.push(Tache { g: Genre::Sortie, k, c, s, seq, etat: AtomicU32::new(0) }); seq += 1; } }
        mp = mp.max(2 * OR * 2 * g[k].w * 48);
    }
    let synt = ta.len();
    for k in (0..NIV).rev() { i_syn[k] = ta.len(); for s in 0..(g[k].h + SR - 1) / SR { ta.push(Tache { g: Genre::Syn, k, c: 0, s, seq: 0, etat: AtomicU32::new(if img.is_null() { 2 } else { 0 }) }); } }
    let e = Etat { p, g, li, sin, sout, lin, sb, half, taches: ta, synt, i_tr, i_syn, ps: (0..NS).map(|_| tente(mp, &mut ok)).collect(), conso: AtomicUsize::new(0), epoque: AtomicU32::new(0), dort: AtomicU32::new(0), stop: AtomicBool::new(false), err: AtomicI32::new(0), img };
    let pas = 64 * e.g.iter().enumerate().map(|(k, g)| nc(k) * g.h * g.w).sum::<usize>() as i64 + 256 * d.len() as i64;
    let mut ml = Mel::neuf(&mut ok, pas); let mut bs: Vec<Brouillon> = (0..nf + 1).map(|_| Brouillon::neuf(w, &mut ok)).collect();
    if !ok { return 4; }
    let arg = Arg { e: &e, prio: GetThreadPriority(GetCurrentThread()), b: bs.as_mut_ptr(), n: AtomicUsize::new(1) };
    let fils: Vec<isize> = (1..if deux { nf.max(2) - 1 } else { nf }).map(|_| CreateThread(0, 0, fil, &arg as *const _ as *mut u8, 0, core::ptr::null_mut())).filter(|h| *h != 0).collect();
    let b = &mut *arg.b; let t1 = horloge(); let c1 = cycles(); let mut stat = Stat::default();
    let r = latents(&e, &mut f, &b1, &b2, &w3, &aro, am, mel, &i_out, b, &mut ml, &mut stat, if deux { Some((&mut f2, &mut *arg.b.add(nf))) } else { None }, arg.prio);
    let t2 = horloge(); let c2 = cycles(); stat.pas = (pas - ml.reste) as u64;
    // l'encodeur part de l'etat 2^31 : le decodeur doit y revenir, tous les mots lus
    let fin = f.x == 1 << 31 && f.p == f.d.len() && (!deux || f2.x == 1 << 31 && f2.p == f2.d.len());
    if let Err(c) = r { if e.err.load(SeqCst) == 0 { e.err.store(c, SeqCst); } e.stop.store(true, SeqCst); e.signal(); }
    while !e.fini() { let ep = e.epoque.load(SeqCst); if !e.travaille(b, false) && !e.fini() { e.attend(ep); } }
    e.signal();
    for f in fils { WaitForSingleObject(f, u32::MAX); CloseHandle(f); }
    let t3 = horloge();
    if let Some(tr) = tr {
        let mut o = 0;
        if !tr.lat.is_null() { for k in 0..NIV { let g = &e.g[k]; for c in 0..nc(k) { for y in 0..g.h { for x in 0..g.w {
            *tr.lat.add(o) = g.lat[c][(y + MG) * g.pas() + x + MG]; *tr.mu.add(o) = g.mu[c][y * g.w + x]; *tr.si.add(o) = g.si[c][y * g.w + x] as i32; o += 1; } } } } }
        if !tr.t.is_null() { *tr.t = t1 - t0; *tr.t.add(1) = t2 - t1; *tr.t.add(2) = t3 - t2; *tr.t.add(3) = stat.lent as f64; *tr.t.add(4) = stat.attente; *tr.t.add(5) = (c2 - c1 - stat.catt) as f64; *tr.t.add(6) = stat.pas as f64; }
    }
    match e.err.load(SeqCst) { 0 if !fin => 2, c => c }
}
/// Essais seulement : force le calcul int64 pour chaque latent.
pub static LENTS: AtomicBool = AtomicBool::new(false);
#[derive(Default)] struct Stat { lent: usize, attente: f64, catt: u64, pas: u64 }

unsafe fn latents(e: &Etat, f: &mut Flux, b1: &[Vec<i32>], b2: &[Vec<i32>], w3: &[Vec<i32>], aro: &[i32], am: i64, mel: bool, i_out: &[[usize; 3]; 8], b: &mut Brouillon, ml: &mut Mel, stat: &mut Stat, mut sec: Option<(&mut Flux, &mut Brouillon)>, prio: i32) -> Result<(), i32> {
    let mut ml2: Option<Mel> = None;
    let force = LENTS.load(Relaxed);
    let p = e.p; let mut gi = 0; let mut j = 19; let lim = (am + 1) * 32; let ex = p.exp.as_ptr();
    let mut prev: Vec<u8> = zeros(1); let (mut ph, mut pw) = (1usize, 1usize);
    for k in (0..NIV).rev() {
        let g = &e.g[k]; let a = &p.ar[st(k)]; let (h, w, pas) = (g.h, g.w, g.pas()); j -= nc(k);
        let mut ok = true; let mut same: Vec<u8> = tente(h * w, &mut ok); // min(3, max |v|)
        let nb = (w + 7) / 8 + 9; let mut bits: Vec<u8> = tente(nb * (h + 3), &mut ok); let mut base: Vec<i32> = tente(w * 48, &mut ok);
        if !ok { return Err(4); }
        let n2 = if k <= 1 && sec.is_some() && h > 1 { 2 } else { 1 };
        if k == 1 && sec.is_some() { ml2 = Some(Mel { w: ml.w.clone(), h: ml.h.clone(), reste: ml.reste }); }
        let mut base2: Vec<i32> = tente(w * 48, &mut ok); let bitp = bits.as_mut_ptr(); let samep = same.as_mut_ptr();
        for c in 0..nc(k) {
            let r = c * NH; let (mut wp, mut wn): (Vec<i32>, Vec<i32>) = (zeros(24 * 48), zeros(24 * 48)); let mut w2: Vec<i16> = zeros(48 * 48);
            let (mut l1c, mut l1w, mut l13) = (0i64, 1i64, 1i64);
            for o in 0..48 {
                let (mut s1, mut s2) = (0i64, 0i64);
                for i in 0..24 { let (u, v) = (a.w1[(r + o) * 48 + i] as i32, a.w1[(r + o) * 48 + 24 + i] as i32); wp[i * 48 + o] = u + v; wn[i * 48 + o] = v - u; s1 += ((u + v).abs().max((v - u).abs())) as i64; }
                for i in 0..48 { let v = a.w2[(r + o) * 48 + i]; w2[(i / 2) * 96 + o * 2 + (i & 1)] = v; s2 += v.unsigned_abs() as i64; }
                l1c = l1c.max(s1); l1w = l1w.max(s2);
            }
            let q3 = &w3[st(k)][2 * c * 48..2 * c * 48 + 96]; let mut p3: Vec<i16> = zeros(96); let mut tient = true;
            for i in 0..2 { l13 = l13.max(q3[48 * i..48 * i + 48].iter().map(|v| (*v as i64).abs()).sum()); for n in 0..48 { p3[48 * i + n] = q3[48 * i + n] as i16; tient &= q3[48 * i + n].unsigned_abs() < 32768; } }
            let lim1 = (((1i64 << 31) - 1) / l1w).min(32767) as i32; let gd = _mm256_set1_epi32(lim1); let l3 = (((1i64 << 31) - 1) / l13).min(32767) as i32; let g3 = _mm256_set1_epi32(l3);
            let vite = tient && l3 >= 16383 && lim1 >= 16383; let ymax_ok = (1i64 << 30) / l1c;
            let (o0, o1) = (aro[2 * (j + c)] as i64 * 4096, aro[2 * (j + c) + 1] as i64 * 4096);
            let bb = &b2[st(k)][r..r + 48]; let bl: Vec<i32> = (0..48).map(|i| b1[st(k)][r + i] + ((a.l1[r + i] as i32 * e.li) >> 2)).collect();
            // apport des autres composantes
            let wi = w + 2; let mut cx: Vec<i16> = tente(if c > 0 { (h + 2) * wi * 2 * c } else { 1 }, &mut ok); let mut pc = None; let mut lc: Vec<i32> = tente(if c > 0 { w * 48 } else { 1 }, &mut ok);
            let mut vo = Vois { a: tente((h + 2) * (w + 4), &mut ok), m: tente((h + 2) * (w + 4), &mut ok), col: tente(w, &mut ok), line: 0, pas: w + 4 };
            if !ok { return Err(4); }
            if c > 0 {
                let mut m = [0u32; 2];
                for y in 0..h { for x in 0..w { for i in 0..c { let v = g.lat[i][(y + MG) * pas + x + MG]; let o = ((y + 1) * wi + x + 1) * 2 * c; cx[o + i] = v as i16; cx[o + c + i] = v.unsigned_abs() as i16; m[i] = m[i].max(v.unsigned_abs()); } } }
                // noyau() calcule floor(somme/2^12) ; ici il faut floor(somme/2^k) : decalage 12-k
                let te: Vec<Terme> = if c == 1 { [(0, 0, 12 - k as u32, m[0], m[0])].to_vec() } else { [(0, 0, 12 - k as u32, m[0], m[1]), (0, 1, 12 - k as u32, m[0], m[1])].to_vec() };
                pc = Some(plan(a.x[c].as_ref().unwrap(), 0, 1, &te)?);
            }
            for v in bits.iter_mut() { *v = 0; }
            let (lat, mus, sis) = (mu_t(&g.lat[c]), mu_t(&g.mu[c]), mu_t(&g.si[c])); let ymax = core::sync::atomic::AtomicI64::new(0); let shk = _mm_cvtsi32_si128(k as i32);
            let mut lc2: Vec<i32> = tente(if c > 0 { w * 48 } else { 1 }, &mut ok); let fait: Vec<Seul> = (0..h).map(|_| Seul(AtomicUsize::new(0))).collect();
            let mut vo2 = core::mem::ManuallyDrop::new(Vois { a: Vec::from_raw_parts(vo.a.as_mut_ptr(), vo.a.len(), vo.a.len()), m: Vec::from_raw_parts(vo.m.as_mut_ptr(), vo.m.len(), vo.m.len()), col: Vec::from_raw_parts(vo.col.as_mut_ptr(), w, w), line: 0, pas: w + 4 });
            let rang = |qui: usize, f: &mut Flux, ml: &mut Mel, b: &mut Brouillon, base: &mut Vec<i32>, lc: &mut Vec<i32>, vo: &mut Vois, stat: &mut Stat| -> Result<(), i32> {
            let mut y = qui;
            while y < h {
                let mut vu = if n2 == 1 || y == 0 { w } else { 0 };
                let mut src: *const i32 = core::ptr::null();
                if k + 1 < NIV {
                    let i = i_out[k + 1][c] + y / (2 * OR);
                    if !e.faite(i) { let t = horloge(); let cy = cycles(); while !e.faite(i) { let ep = e.epoque.load(SeqCst); if e.stop.load(SeqCst) { return Err(e.err.load(SeqCst)); } if !e.travaille(b, true) && !e.faite(i) { e.attend(ep); } } stat.attente += horloge() - t; stat.catt += cycles() - cy; }
                    if e.stop.load(SeqCst) { return Err(e.err.load(SeqCst)); }
                    src = e.ps[e.taches[i].seq % NS].as_ptr().add((y % (2 * OR)) * e.g[k + 1].w * 2 * 48);
                }
                if c > 0 { ligne(a.x[c].as_ref().unwrap(), 0, pc.as_ref().unwrap(), { let q = cx.as_ptr().add(((y + 1) * wi + 1) * 2 * c); [q, q] }, &cases(2 * c, wi * 2 * c), w, lc.as_mut_ptr(), 48); }
                for x in 0..w { for i in 0..6 {
                    let mut v = l32(bl.as_ptr().add(8 * i)); if !src.is_null() { v = _mm256_add_epi32(v, l32(src.add(x * 48 + 8 * i))); }
                    if c > 0 { v = _mm256_add_epi32(v, l32(lc.as_ptr().add(x * 48 + 8 * i))); }
                    s32(base.as_mut_ptr().add(x * 48 + 8 * i), v);
                } }
                let bp = bitp.add((y + 3) * nb); let lr = lat.add((y + MG) * pas + MG);
                let (mut g1, mut g2, mut g3n) = (0i64, 0i64, 0i64);
                let pr = prev.as_ptr().add((y >> 1).min(ph - 1) * pw); let sr = samep.add(y * w);
                for x in 0..w {
                    // front d'onde : la ligne d'avant doit avoir 5 latents d'avance
                    if vu < (x + 5).min(w) { let mut t = 0u32; loop { vu = fait[y - 1].0.load(Acquire); if vu >= (x + AV).min(w) { break; } t += 1; core::hint::spin_loop(); if t & 1023 == 0 { if e.stop.load(SeqCst) { return Err(e.err.load(SeqCst)); } SwitchToThread(); } } }
                    // --- reseau autoregressif
                    let ba = base.as_ptr().add(x * 48);
                    let mut sm = [_mm256_setzero_si256(); 6];
                    let bt = |l: usize| ((bp.sub(l * nb).add(x >> 3) as *const u32).read_unaligned() >> (x & 7)) & 127;
                    let mut ms = bt(1) | bt(2) << 7 | bt(3) << 14;
                    while ms != 0 {
                        let i = ms.trailing_zeros() as usize; ms &= ms - 1;
                        let v = *lr.offset(x as isize + (i % 7) as isize - 3 - (i / 7 + 1) as isize * pas as isize);
                        let t = if v > 0 { wp.as_ptr() } else { wn.as_ptr() }.add((i + 3) * 48); let m = _mm256_set1_epi32(v.abs());
                        for q in 0..6 { sm[q] = _mm256_add_epi32(sm[q], _mm256_mullo_epi32(m, l32(t.add(8 * q)))); }
                    }
                    for (i, v) in [g1, g2, g3n].into_iter().enumerate() { if v != 0 {
                        let t = if v > 0 { wp.as_ptr() } else { wn.as_ptr() }.add(i * 48); let m = _mm256_set1_epi32(v.abs() as i32);
                        for q in 0..6 { sm[q] = _mm256_add_epi32(sm[q], _mm256_mullo_epi32(m, l32(t.add(8 * q)))); }
                    } }
                    let mut ok = vite && ymax.load(Relaxed) <= ymax_ok; let (mut mv, mut sv) = (o0, o1);
                    if ok {
                        let mut a1 = [0i16; 48]; let mut uu = [0i32; 48]; let mut tr = _mm256_setzero_si256();
                        for q in 0..3 {
                            let u = _mm256_add_epi32(l32(ba.add(16 * q)), _mm256_sra_epi32(sm[2 * q], shk)); let v = _mm256_add_epi32(l32(ba.add(16 * q + 8)), _mm256_sra_epi32(sm[2 * q + 1], shk));
                            s32(uu.as_mut_ptr().add(16 * q), u); s32(uu.as_mut_ptr().add(16 * q + 8), v);
                            tr = _mm256_or_si256(tr, _mm256_or_si256(_mm256_cmpgt_epi32(u, gd), _mm256_cmpgt_epi32(v, gd)));
                            _mm256_storeu_si256(a1.as_mut_ptr().add(16 * q) as _, act16(_mm256_permute4x64_epi64(_mm256_packs_epi32(u, v), 0xD8)));
                        }
                        let mut hh = [_mm256_setzero_si256(); 6]; let gros = _mm256_testz_si256(tr, tr) == 0;
                        if gros {
                            // a = lo + 2^14 hi : floor((S_lo + 2^14 S_hi) / 2^12) = floor(S_lo / 2^12) + 4 S_hi, exact
                            let mut ma = 0;
                            for i in 0..48 { if uu[i] > lim1 { let hi = uu[i] >> 14; ma = ma.max(hi); a1[i] = (uu[i] & 16383) as i16; let x = _mm256_set1_epi32(if i & 1 == 0 { hi & 0xFFFF } else { hi << 16 }); let t = w2.as_ptr().add(i / 2 * 96); for q in 0..6 { hh[q] = dp(hh[q], x, l16(t.add(16 * q))); } } }
                            tr = if ma as i64 * l1w < 1 << 27 && ma < 32768 { _mm256_setzero_si256() } else { _mm256_set1_epi32(-1) };
                        }
                        let mut h2 = [_mm256_setzero_si256(); 12]; let mut i = 0;
                        while i < 24 {
                            let (x0, x1) = (_mm256_set1_epi32((a1.as_ptr().add(2 * i) as *const i32).read_unaligned()), _mm256_set1_epi32((a1.as_ptr().add(2 * i + 2) as *const i32).read_unaligned())); let t = w2.as_ptr().add(i * 96);
                            for q in 0..6 { h2[q] = dp(h2[q], x0, l16(t.add(16 * q))); h2[6 + q] = dp(h2[6 + q], x1, l16(t.add(96 + 16 * q))); }
                            i += 2;
                        }
                        let (mut s0, mut s1) = (_mm256_setzero_si256(), _mm256_setzero_si256()); let mut t2 = _mm256_setzero_si256();
                        for q in 0..3 {
                            let u = |z: usize| _mm256_add_epi32(_mm256_srai_epi32(_mm256_add_epi32(h2[z], h2[z + 6]), 12), l32(bb.as_ptr().add(8 * z))); let (mut u, mut v) = (u(2 * q), u(2 * q + 1));
                            if gros { u = _mm256_add_epi32(u, _mm256_slli_epi32(hh[2 * q], 2)); v = _mm256_add_epi32(v, _mm256_slli_epi32(hh[2 * q + 1], 2)); }
                            s32(uu.as_mut_ptr().add(16 * q), u); s32(uu.as_mut_ptr().add(16 * q + 8), v);
                            t2 = _mm256_or_si256(t2, _mm256_or_si256(_mm256_cmpgt_epi32(u, g3), _mm256_cmpgt_epi32(v, g3)));
                            let mut t = act16(_mm256_permute4x64_epi64(_mm256_packs_epi32(u, v), 0xD8));
                            if _mm256_testz_si256(t2, t2) == 0 {
                                let mut z = [0i16; 16]; _mm256_storeu_si256(z.as_mut_ptr() as _, t);
                                for n in 0..16 { let a = uu[16 * q + n]; if a > l3 { z[n] = 0; mv += a as i64 * q3[16 * q + n] as i64; sv += a as i64 * q3[48 + 16 * q + n] as i64; } }
                                t = l16(z.as_ptr());
                            }
                            s0 = dp(s0, t, l16(p3.as_ptr().add(16 * q))); s1 = dp(s1, t, l16(p3.as_ptr().add(48 + 16 * q)));
                        }
                        ok = _mm256_testz_si256(tr, tr) == 1;
                        let hs = _mm256_hadd_epi32(s0, s1); let hs = _mm256_hadd_epi32(hs, hs); let hs = _mm_add_epi32(_mm256_castsi256_si128(hs), _mm256_extracti128_si256(hs, 1));
                        mv += _mm_extract_epi32(hs, 0) as i64; sv += _mm_extract_epi32(hs, 1) as i64;
                    }
                    if !ok || force { stat.lent += 1; let z = lent(ba, lr.add(x), pas, &wp, &wn, &w2, bb, q3, k, l13)?; mv = o0 + z.0; sv = o1 + z.1; }
                    let mu = (((mv << (5 + k)) + (1 << 23)) >> 24).clamp(-lim, lim); let si = (((sv * 8 + (1 << 23)) >> 24) + 40 + 8 * k as i64).clamp(0, 127);
                    // --- latent
                    let n = if mel { ml.symbole(f, p, mu, si, y, x, w, gi, k as i64, c as i64, am, vo, *pr.add((x >> 1).min(pw - 1)) as i64, *sr.add(x) as i64)? }
                            else { laplace(f, mu, *p.inv.as_ptr().add(si as usize) as i64, am, ex)? };
                    *mus.add(y * w + x) = mu as i32; *sis.add(y * w + x) = si as u8;
                    g3n = g2; g2 = g1; g1 = n;
                    if n != 0 {
                        *lr.add(x) = n as i32; *bp.add((x + 3) >> 3) |= 1 << ((x + 3) & 7); let an = n.abs(); *sr.add(x) = (*sr.add(x)).max(an.min(3) as u8);
                        if an > ymax.load(Relaxed) { ymax.fetch_max(an, Relaxed); if an > 32767 { return Err(NON); } }
                    }
                    if n2 == 2 && (x & 15 == 15 || x + 1 == w) { fait[y].0.store(x + 1, Release); }
                }
                if c + 1 == nc(k) { g.dec.store(y + 1, Release); if y % 4 == 3 || y + 1 == h { e.signal(); } }
                if !src.is_null() && ((y + 1) % (2 * OR) == 0 || y + 1 == h) { e.conso.fetch_add(1, SeqCst); e.signal(); }
                y += n2;
            }
            Ok(()) };
            if n2 == 1 { rang(0, f, ml, b, &mut base, &mut lc, &mut vo, stat)?; }
            else {
                let (f2, b2) = sec.as_mut().unwrap(); let m2 = ml2.as_mut().unwrap(); let mut r2 = Ok(()); let mut st2 = Stat::default();
                let mut t2 = || { SetThreadPriority(GetCurrentThread(), prio); r2 = rang(1, f2, m2, b2, &mut base2, &mut lc2, &mut vo2, &mut st2); if let Err(c) = r2 { e.err.store(c, SeqCst); e.stop.store(true, SeqCst); e.signal(); } };
                let fil = saut(&mut t2);
                let r1 = rang(0, f, ml, b, &mut base, &mut lc, &mut vo, stat); if let Err(c) = r1 { e.err.store(c, SeqCst); e.stop.store(true, SeqCst); e.signal(); }
                if fil == 0 { return Err(4); }
                WaitForSingleObject(fil, u32::MAX); CloseHandle(fil); r1?; r2?;
            }
            gi += 1;
        }
        prev = same; ph = h; pw = w;
    }
    Ok(())
}
/// Une ligne de cache par compteur ; AV : avance demandee quand il faut attendre (evite que les deux fils ecrivent dans les memes lignes de cache).
#[repr(align(128))] struct Seul(AtomicUsize);
const AV: usize = 96;
unsafe extern "system" fn tremplin<F: FnMut()>(p: *mut u8) -> u32 { (*(p as *mut F))(); 0 }
unsafe fn saut<F: FnMut()>(f: &mut F) -> isize { CreateThread(0, 0, tremplin::<F>, f as *mut F as *mut u8, 0, core::ptr::null_mut()) }
/// Meme calcul en int64, sans hypothese de taille : sert quand une activation depasse la borne du calcul rapide.
#[inline(never)]
unsafe fn lent(ba: *const i32, l: *const i32, pas: usize, wp: &[i32], wn: &[i32], w2: &[i16], b2: &[i32], w3: &[i32], k: usize, l13: i64) -> Result<(i64, i64), i32> {
    let act = |h: i64| if h <= -12288 { 0 } else if h >= 12288 { h } else { (h * (h + 12288)).div_euclid(24576) };
    let mut s = [0i64; 48]; let mut h2 = [0i64; 48];
    for i in 0..24 {
        let v = if i < 3 { *l.sub(i + 1) } else { *l.offset(((i - 3) % 7) as isize - 3 - ((i - 3) / 7 + 1) as isize * pas as isize) } as i64;
        if v != 0 { let t = if v > 0 { wp } else { wn }; for o in 0..48 { s[o] += t[i * 48 + o] as i64 * v.abs(); } }
    }
    for i in 0..48 { let a = act(*ba.add(i) as i64 + (s[i] >> k)); if a != 0 { for o in 0..48 { h2[o] += w2[(i / 2) * 96 + o * 2 + (i & 1)] as i64 * a; } } }
    let (mut m, mut r) = (0i64, 0i64);
    for o in 0..48 { let a = act((h2[o] >> 12) + b2[o] as i64); if a as i128 * l13 as i128 >= 1 << 46 { return Err(NON); } m += w3[o] as i64 * a; r += w3[48 + o] as i64 * a; }
    Ok((m, r))
}
