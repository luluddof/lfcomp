// Noyaux AVX2 : convolutions entieres exactes (int16 x int16 -> int32 -> int64) et convolutions float32.
use alloc::vec::Vec;
use core::arch::x86_64::*;
pub type V = __m256i;
pub const NON: i32 = 3; // hors des bornes prouvees : reprendre avec le decodeur d'origine
#[inline(always)] pub unsafe fn l16(p: *const i16) -> V { _mm256_loadu_si256(p as _) }
#[inline(always)] pub unsafe fn l32(p: *const i32) -> V { _mm256_loadu_si256(p as _) }
#[inline(always)] pub unsafe fn s32(p: *mut i32, v: V) { _mm256_storeu_si256(p as _, v) }
#[inline(always)] pub unsafe fn dp(a: V, b: V, c: V) -> V {
    #[cfg(target_feature = "avxvnni")] { _mm256_dpwssd_avx_epi32(a, b, c) }
    #[cfg(not(target_feature = "avxvnni"))] { _mm256_add_epi32(a, _mm256_madd_epi16(b, c)) }
}
/// Memoire a zero ; en cas de manque : ok = false et liste vide.
pub fn tente<T: Copy>(n: usize, ok: &mut bool) -> Vec<T> {
    let n = n.max(1);
    let Ok(l) = core::alloc::Layout::array::<T>(n) else { *ok = false; return Vec::new() };
    unsafe {
        let p = alloc::alloc::alloc_zeroed(l) as *mut T;
        if p.is_null() { *ok = false; return Vec::new(); }
        Vec::from_raw_parts(p, n, n)
    }
}
/// Meme chose pour les petites zones de taille fixe : le manque de memoire arrete le programme.
pub fn zeros<T: Copy>(n: usize) -> Vec<T> { let mut ok = true; let v = tente(n, &mut ok); if !ok { panic!() } v }

// --- convolution entiere ---------------------------------------------------------------
pub struct ConvI { pub ci: usize, pub nb: usize, pub nt: usize, pub w: Vec<i16>, pub b: Vec<i32>, pub l1: Vec<u32> }
impl ConvI {
    /// w[sortie][entree][case] ; cs/ce : place des sorties et des entrees dans w (None = 0). Sorties par blocs de 48.
    pub fn new(w: &[i16], cin: usize, nt: usize, b: &[i16], nb: usize, ci: usize,
               cs: impl Fn(usize) -> Option<usize>, ce: impl Fn(usize) -> Option<usize>) -> ConvI {
        let mut z = ConvI { ci, nb, nt, w: zeros(nb * 48 * ci * nt), b: zeros(nb * 48), l1: zeros(ci * nb * 48) };
        for o in 0..nb * 48 {
            let Some(so) = cs(o) else { continue };
            z.b[o] = if b.is_empty() { 0 } else { b[so] as i32 };
            for c in 0..ci {
                let Some(sc) = ce(c) else { continue };
                for t in 0..nt {
                    let v = w[(so * cin + sc) * nt + t];
                    z.w[(o / 48 * (ci / 2) * nt + c / 2 * nt + t) * 96 + (o % 48) * 2 + (c & 1)] = v;
                    z.l1[c * nb * 48 + o] += (v as i32).unsigned_abs();
                }
            }
        }
        z
    }
}
#[derive(Clone, Copy)]
pub struct Grp { pub src: usize, pub dec: u32, pub a: usize, pub n: usize }
pub struct Plan { pub p: Vec<u16>, pub g: Vec<Grp>, pub direct: bool, pub borne: u64 }
/// Terme : (source, paire de canaux, decalage, max|x| des deux canaux).
pub type Terme = (usize, usize, u32, u32, u32);
/// Groupe les termes pour que chaque accumulateur int32 reste SUREMENT sous 2^31 :
/// borne = somme_c (somme des |w| du canal c) * max|x_c|, avec les maxima mesures sur la bande.
pub fn plan(c: &ConvI, b0: usize, b1: usize, termes: &[Terme]) -> Result<Plan, i32> {
    let n = (b1 - b0) * 48; let (o0, no) = (b0 * 48, c.nb * 48);
    let mut r = Plan { p: Vec::with_capacity(termes.len()), g: Vec::with_capacity(8), direct: false, borne: 0 };
    let (mut cur, mut tot): (Vec<u64>, Vec<u64>) = (zeros(n), zeros(n));
    for &(src, pr, dec, m0, m1) in termes {
        if m0 | m1 == 0 { continue; }
        let (la, lb) = (&c.l1[2 * pr * no + o0..][..n], &c.l1[(2 * pr + 1) * no + o0..][..n]);
        let (mut pire, mut seul) = (0u64, 0u64);
        for i in 0..n {
            let a = la[i] as u64 * m0 as u64 + lb[i] as u64 * m1 as u64;
            pire = pire.max(cur[i] + a); seul = seul.max(a);
        }
        if seul >= 1 << 31 { return Err(NON); }
        let neuf = match r.g.last() { None => true, Some(g) => g.src != src || g.dec != dec || pire >= 1 << 31 };
        if neuf {
            if let Some(g) = r.g.last() { for i in 0..n { tot[i] += cur[i] << g.dec; cur[i] = 0; } }
            r.g.push(Grp { src, dec, a: r.p.len(), n: 0 });
        }
        for i in 0..n { cur[i] += la[i] as u64 * m0 as u64 + lb[i] as u64 * m1 as u64; }
        r.p.push(pr as u16);
        r.g.last_mut().unwrap().n += 1;
    }
    if let Some(g) = r.g.last() { for i in 0..n { tot[i] += cur[i] << g.dec; } }
    for i in 0..n { r.borne = r.borne.max(tot[i] + ((c.b[o0 + i].unsigned_abs() as u64) << 12)); }
    if r.borne >= 1 << 41 { return Err(NON); }                       // resultat sous 2^29 : jamais ecrete
    r.direct = r.borne < 1 << 31 && r.g.iter().all(|g| g.dec == 0) && r.g.len() <= 1;
    Ok(r)
}
/// floor(somme / 2^12 + biais) pour NP pixels voisins et 48 sorties.
#[inline(always)]
unsafe fn noyau<const NP: usize>(w: *const i16, nt: usize, taps: *const isize, src: [*const i16; 2], ci: usize,
                                 pl: &Plan, b: *const i32, out: *mut i32, pas: usize) {
    let z = _mm256_setzero_si256();
    if pl.direct {
        let mut acc = [[z; 6]; NP];
        if let Some(g) = pl.g.first() { groupe::<NP>(&mut acc, w, nt, taps, src[g.src], ci, &pl.p[g.a..g.a + g.n]); }
        for p in 0..NP { for j in 0..6 {
            let v = _mm256_add_epi32(acc[p][j], _mm256_slli_epi32(l32(b.add(8 * j)), 12));
            s32(out.add(p * pas + 8 * j), _mm256_srai_epi32(v, 12));
        } }
        return;
    }
    let mut tot = [[z; 12]; NP];
    for g in pl.g.iter() {
        let mut acc = [[z; 6]; NP];
        groupe::<NP>(&mut acc, w, nt, taps, src[g.src], ci, &pl.p[g.a..g.a + g.n]);
        let d = _mm_cvtsi32_si128(g.dec as i32);
        for p in 0..NP { for j in 0..6 {
            let (a, h) = (_mm256_cvtepi32_epi64(_mm256_castsi256_si128(acc[p][j])), _mm256_cvtepi32_epi64(_mm256_extracti128_si256(acc[p][j], 1)));
            tot[p][2 * j] = _mm256_add_epi64(tot[p][2 * j], _mm256_sll_epi64(a, d));
            tot[p][2 * j + 1] = _mm256_add_epi64(tot[p][2 * j + 1], _mm256_sll_epi64(h, d));
        } }
    }
    for p in 0..NP { for j in 0..6 {
        // |somme| < 2^41 : les 32 bits bas de (somme >> 12) sont le resultat exact, signe compris
        let a = _mm256_srli_epi64(tot[p][2 * j], 12); let h = _mm256_srli_epi64(tot[p][2 * j + 1], 12);
        let v = _mm256_castps_si256(_mm256_shuffle_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(h), 0x88));
        s32(out.add(p * pas + 8 * j), _mm256_add_epi32(_mm256_permute4x64_epi64(v, 0xD8), l32(b.add(8 * j))));
    } }
}
#[inline(always)]
unsafe fn groupe<const NP: usize>(acc: &mut [[V; 6]; NP], w: *const i16, nt: usize, taps: *const isize, src: *const i16, ci: usize, prs: &[u16]) {
    for &pr in prs {
        let pr = pr as usize;
        let mut wp = w.add(pr * nt * 96);
        for t in 0..nt {
            let s = src.offset(*taps.add(t)).add(2 * pr);
            for p in 0..NP {
                let x = _mm256_set1_epi32((s.add(p * ci) as *const i32).read_unaligned());
                for j in 0..6 { acc[p][j] = dp(acc[p][j], x, l16(wp.add(16 * j))); }
            }
            wp = wp.add(96);
        }
    }
}
/// Une ligne de w pixels, bloc de sorties bl. src : pixel 0 (lo, hi) ; pas : ecart de sortie entre pixels.
pub unsafe fn ligne(c: &ConvI, bl: usize, pl: &Plan, src: [*const i16; 2], taps: &[isize; 9], w: usize, out: *mut i32, pas: usize) {
    let wp = c.w.as_ptr().add(bl * (c.ci / 2) * c.nt * 96); let b = c.b.as_ptr().add(bl * 48);
    let mut x = 0;
    while x + 2 <= w {
        noyau::<2>(wp, c.nt, taps.as_ptr(), [src[0].add(x * c.ci), src[1].wrapping_add(x * c.ci)], c.ci, pl, b, out.add(x * pas), pas);
        x += 2;
    }
    if x < w { noyau::<1>(wp, c.nt, taps.as_ptr(), [src[0].add(x * c.ci), src[1].wrapping_add(x * c.ci)], c.ci, pl, b, out.add(x * pas), pas); }
}
pub fn cases(ci: usize, ligne: usize) -> [isize; 9] {
    let mut t = [0; 9];
    for i in 0..9 { t[i] = (i as isize / 3 - 1) * ligne as isize + (i as isize % 3 - 1) * ci as isize; }
    t
}
/// hardswish entier, 16 valeurs, exact pour tout v (essai complet sur 65536 cas a faire : essai_act).
#[inline(always)]
pub unsafe fn act16(v: V) -> V {
    let t = _mm256_set1_epi16(12288);
    let u = _mm256_add_epi16(v, t);
    let (lo, hi) = (_mm256_mullo_epi16(v, u), _mm256_mulhi_epi16(v, u));
    let q = _mm256_or_si256(_mm256_slli_epi16(hi, 3), _mm256_srli_epi16(lo, 13));
    let q = _mm256_srli_epi16(_mm256_mulhi_epu16(_mm256_add_epi16(q, _mm256_set1_epi16(4608)), _mm256_set1_epi16(43691u16 as i16)), 1);
    let m = _mm256_sub_epi16(q, _mm256_set1_epi16(1536));
    let r = _mm256_blendv_epi8(m, v, _mm256_cmpgt_epi16(v, _mm256_set1_epi16(12287)));
    _mm256_and_si256(r, _mm256_cmpgt_epi16(v, _mm256_set1_epi16(-12288)))
}
/// act(x) range en lo + 2^15 hi. Rend true si hi a servi. mx : maxima de |lo| (0..48) et de hi (48..96).
pub unsafe fn act_ligne(x: *const i32, w: usize, lo: *mut i16, hi: *mut i16, mx: &mut [i16; 96]) -> bool {
    let g = _mm256_set1_epi32(32767);
    let mut m = [l16(mx.as_ptr()), l16(mx.as_ptr().add(16)), l16(mx.as_ptr().add(32))];
    let mut sale = false;
    for p in 0..w { for j in 0..3 {
        let i = p * 48 + j * 16;
        let (a, b) = (l32(x.add(i)), l32(x.add(i + 8)));
        let v = _mm256_permute4x64_epi64(_mm256_packs_epi32(a, b), 0xD8);
        let mut r = act16(v);
        let gros = _mm256_or_si256(_mm256_cmpgt_epi32(a, g), _mm256_cmpgt_epi32(b, g));
        if _mm256_testz_si256(gros, gros) == 0 {
            sale = true;
            let mut t = [0i16; 16]; _mm256_storeu_si256(t.as_mut_ptr() as _, r);
            for e in 0..16 {
                let q = *x.add(i + e);
                if q > 32767 { t[e] = (q & 32767) as i16; let h = (q >> 15) as i16; *hi.add(i + e) = h; let c = 48 + j * 16 + e; mx[c] = mx[c].max(h); }
            }
            r = l16(t.as_ptr());
        }
        _mm256_storeu_si256(lo.add(i) as _, r);
        m[j] = _mm256_max_epi16(m[j], _mm256_abs_epi16(r));
    } }
    for j in 0..3 { _mm256_storeu_si256(mx.as_mut_ptr().add(16 * j) as _, m[j]); }
    sale
}

// --- convolution float32 ----------------------------------------------------------------
pub struct ConvF { pub ci: usize, pub co: usize, pub nb: usize, pub nt: usize, pub w: Vec<f32>, pub b: Vec<f32> }
impl ConvF {
    pub fn new(w: &[f32], ci: usize, nt: usize, b: &[f32], nb: usize, co: usize, cs: impl Fn(usize) -> Option<usize>) -> ConvF {
        let mut z = ConvF { ci, co, nb, nt, w: zeros(nb * co * ci * nt), b: zeros(nb * co) };
        for o in 0..nb * co {
            let Some(so) = cs(o) else { continue };
            if !b.is_empty() { z.b[o] = b[so]; }
            for c in 0..ci { for t in 0..nt { z.w[((o / co * nt + t) * ci + c) * co + o % co] = w[(so * ci + c) * nt + t]; } }
        }
        z
    }
}
#[inline(always)]
unsafe fn nf<const NV: usize, const NP: usize>(c: &ConvF, w: *const f32, taps: *const isize, src: *const f32, b: *const f32, out: *mut f32, pas: usize, plus: *const f32) {
    let mut acc = [[_mm256_setzero_ps(); NV]; NP];
    for p in 0..NP { for j in 0..NV { acc[p][j] = _mm256_loadu_ps(b.add(8 * j)); } }
    let mut wp = w;
    for t in 0..c.nt {
        let mut s = src.offset(*taps.add(t));
        for _ in 0..c.ci {
            for p in 0..NP {
                let x = _mm256_broadcast_ss(&*s.add(p * c.ci));
                for j in 0..NV { acc[p][j] = _mm256_fmadd_ps(x, _mm256_loadu_ps(wp.add(8 * j)), acc[p][j]); }
            }
            wp = wp.add(8 * NV); s = s.add(1);
        }
    }
    for p in 0..NP { for j in 0..NV {
        let mut v = acc[p][j];
        if !plus.is_null() { v = _mm256_add_ps(v, _mm256_loadu_ps(plus.add(p * pas + 8 * j))); }
        _mm256_storeu_ps(out.add(p * pas + 8 * j), v);
    } }
}
pub unsafe fn lignef(c: &ConvF, bl: usize, src: *const f32, taps: &[isize; 9], w: usize, out: *mut f32, pas: usize, plus: *const f32) {
    let (wp, b) = (c.w.as_ptr().add(bl * c.co * c.ci * c.nt), c.b.as_ptr().add(bl * c.co));
    let t = taps.as_ptr();
    macro_rules! va { ($nv:expr, $np:expr) => {{
        let mut x = 0;
        while x + $np <= w { nf::<$nv, $np>(c, wp, t, src.add(x * c.ci), b, out.add(x * pas), pas, if plus.is_null() { plus } else { plus.add(x * pas) }); x += $np; }
        while x < w { nf::<$nv, 1>(c, wp, t, src.add(x * c.ci), b, out.add(x * pas), pas, if plus.is_null() { plus } else { plus.add(x * pas) }); x += 1; }
    }} }
    match c.co { 48 => va!(6, 2), 32 => va!(4, 3), 16 => va!(2, 6), _ => va!(1, 8) }
}
pub unsafe fn hsw(x: *const f32, n: usize, o: *mut f32) {
    let (z, tr, si, un) = (_mm256_setzero_ps(), _mm256_set1_ps(3.0), _mm256_set1_ps(6.0), _mm256_set1_ps(1.0 / 6.0));
    let mut i = 0;
    while i < n {
        let v = _mm256_loadu_ps(x.add(i));
        let k = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(v, tr), z), si);
        _mm256_storeu_ps(o.add(i), _mm256_mul_ps(_mm256_mul_ps(k, v), un));
        i += 8;
    }
}
