//! Half inverse MDCT used by HE-AAC. The core and analysis bank need the
//! same rounded subband samples: tiny perturbations are amplified by the
//! subsequent two-lag predictor on nearly tonal inputs.
use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::OnceLock;

type Complex<T = f32> = [T; 2];

use fearless_simd::{f32x8, prelude::*};
#[cfg(target_arch = "x86_64")]
pub(crate) type Platform = fearless_simd::x86::Avx2;
#[cfg(not(target_arch = "x86_64"))]
pub(crate) type Platform = fearless_simd::Fallback;
pub(crate) type Slots = f32x8<Platform>;

trait Sample:
    Copy
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Neg<Output = Self>
    + std::ops::Mul<f32, Output = Self>
{
    fn madd(self, factor: f32, add: Self) -> Self;
}
impl Sample for f32 {
    #[inline(always)]
    fn madd(self, factor: f32, add: Self) -> Self {
        self.mul_add(factor, add)
    }
}
impl Sample for Slots {
    #[inline(always)]
    fn madd(self, factor: f32, add: Self) -> Self {
        self.mul_add(factor, add)
    }
}

/// Select the arithmetic of the x86 AVX2/FMA reference decoder. Other CPU
/// dispatches use different FFT kernels in FFmpeg itself.
#[derive(Clone, Copy)]
pub(crate) struct HePrecision(Platform);

impl HePrecision {
    pub(crate) fn detect() -> Option<Self> {
        #[cfg(all(feature = "simd", target_arch = "x86_64"))]
        {
            fearless_simd::Level::new().as_avx2().map(Self)
        }
        #[cfg(not(all(feature = "simd", target_arch = "x86_64")))]
        {
            None
        }
    }

    pub(crate) fn simd(self) -> Platform {
        self.0
    }

    pub(crate) fn zeros(self) -> Slots {
        Slots::splat(self.0, 0.)
    }

    pub(crate) fn core(self, spec: &[f32], out: &mut [f32]) {
        // SAFETY: the private platform token witnesses the selected target features.
        unsafe {
            match spec.len() {
                128 => Plan::short().transform::<64, _>(spec, out, true),
                1024 => Plan::long().transform::<512, _>(spec, out, true),
                _ => unreachable!("HE plan selected only for a 1024-sample core"),
            }
        }
    }
    #[inline(always)]
    pub(crate) fn analysis(self, spec: &[Slots; 64], out: &mut [Slots; 64]) {
        // SAFETY: the platform token witnesses the selected target features.
        unsafe { Plan::analysis().transform::<32, _>(spec, out, false) }
    }
    #[inline(always)]
    pub(crate) fn synthesis(self, spec: &[Slots; 64], out: &mut [Slots; 64]) {
        // SAFETY: the platform token witnesses the selected target features.
        unsafe { Plan::synthesis().transform::<32, _>(spec, out, false) }
    }
}

struct Plan {
    /// Source indices in inverse split-radix order.
    order: Vec<usize>,
    /// One rotation per complex input, shared by the pre- and post-rotation.
    rotation: Vec<Complex>,
    /// One contiguous quarter-circle of roots for each power-of-two length.
    roots: Vec<Complex>,
}

impl Plan {
    fn new(len: usize, scale: f64) -> Self {
        // Split the inverse FFT into even indices and the two odd residue
        // classes 4j+1 and 4j-1. Reverse the source stride for an inverse FFT.
        fn order(dst: &mut Vec<usize>, n: usize, start: isize, step: isize, mask: usize) {
            if n <= 2 {
                for i in 0..n {
                    dst.push((start + i as isize * step) as usize & mask);
                }
            } else {
                order(dst, n / 2, start, step * 2, mask);
                order(dst, n / 4, start + step, step * 4, mask);
                order(dst, n / 4, start - step, step * 4, mask);
            }
        }
        let m = len / 2;
        let mut indices = Vec::with_capacity(m);
        order(&mut indices, m, 0, -1, m - 1);
        let theta = 0.125 + if scale < 0. { m as f64 } else { 0. };
        let gain = scale.abs().sqrt();
        let rotation = (0..m)
            .map(|k| {
                let angle = FRAC_PI_2 * (k as f64 + theta) / m as f64;
                [(gain * angle.cos()) as f32, (gain * angle.sin()) as f32]
            })
            .collect();
        let mut roots = vec![[0.; 2]; m / 2];
        for bits in 2..=m.ilog2() {
            let n = 1usize << bits;
            for k in 0..n / 4 {
                let angle = TAU * k as f64 / n as f64;
                roots[n / 4 + k] = [angle.cos() as f32, angle.sin() as f32];
            }
        }
        Self {
            order: indices,
            rotation,
            roots,
        }
    }

    fn analysis() -> &'static Self {
        static P: OnceLock<Plan> = OnceLock::new();
        P.get_or_init(|| Self::new(64, -65536.))
    }

    fn synthesis() -> &'static Self {
        static P: OnceLock<Plan> = OnceLock::new();
        P.get_or_init(|| Self::new(64, 1. / (64. * 32768.)))
    }

    fn short() -> &'static Self {
        static P: OnceLock<Plan> = OnceLock::new();
        P.get_or_init(|| Self::new(128, 1. / (128. * 32768.)))
    }

    fn long() -> &'static Self {
        static P: OnceLock<Plan> = OnceLock::new();
        P.get_or_init(|| Self::new(1024, 1. / (1024. * 32768.)))
    }

    #[cfg_attr(
        target_arch = "x86_64",
        target_feature(
            enable = "avx2,bmi1,bmi2,cmpxchg16b,f16c,fma,fxsr,lzcnt,movbe,popcnt,xsave"
        )
    )]
    unsafe fn transform<const M: usize, T: Sample>(
        &self,
        input: &[T],
        output: &mut [T],
        negate: bool,
    ) {
        let input = &input[..2 * M];
        let output = &mut output[..2 * M];
        let mut work = [[input[0]; 2]; M];
        for (dst, &i) in work.iter_mut().zip(&self.order) {
            let [c, s] = self.rotation[i];
            let (re, im) = (input[2 * M - 1 - 2 * i], input[2 * i]);
            *dst = [re.madd(c, -im * s), re.madd(s, im * c)];
        }
        let roots = &self.roots[..M / 2];
        match M {
            32 => fft32(&mut work, roots),
            64 => fft64(&mut work, roots),
            512 => fft512(&mut work, roots),
            _ => unreachable!(),
        }
        for (i, (&[re, im], &[c, s])) in work.iter().zip(&self.rotation).enumerate() {
            let even = im.madd(s, -re * c);
            let odd = re.madd(s, im * c);
            output[2 * i] = if negate { -even } else { even };
            output[2 * M - 1 - 2 * i] = if negate { -odd } else { odd };
        }
    }
}

#[inline(always)]
fn add<T: Sample>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline(always)]
fn sub<T: Sample>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline(always)]
fn butterfly<T: Sample>(a: &mut [Complex<T>], k: usize, q: usize, p: Complex<T>, m: Complex<T>) {
    let s = add(p, m);
    let d = sub(p, m);
    let cross = [d[1], -d[0]];
    let (u, v) = (a[k], a[q + k]);
    a[k] = add(u, s);
    a[k + 2 * q] = sub(u, s);
    a[k + q] = add(v, cross);
    a[k + 3 * q] = sub(v, cross);
}

#[inline(always)]
fn fft4<T: Sample>(a: &mut [Complex<T>]) {
    let u = add(a[0], a[1]);
    let v = sub(a[0], a[1]);
    a[0] = u;
    a[1] = v;
    butterfly(a, 0, 1, a[2], a[3]);
}

#[inline(always)]
fn fft8<const EVEN: bool, T: Sample>(a: &mut [Complex<T>]) {
    fft4(a);
    let p = add(a[4], a[5]);
    let dp = sub(a[4], a[5]);
    let m = add(a[6], a[7]);
    let dm = sub(a[6], a[7]);
    butterfly(a, 0, 2, p, m);
    #[inline(always)]
    // The dedicated even eight-point leaf combines before the diagonal
    // rotation. The two odd leaves rotate components before combining.
    fn diagonal<const EVEN: bool, T: Sample>(z: Complex<T>, s: f32) -> Complex<T> {
        let h = std::f32::consts::FRAC_1_SQRT_2;
        if EVEN {
            [(z[0] - z[1] * s) * h, (z[1] + z[0] * s) * h]
        } else {
            [z[0] * h - z[1] * (s * h), z[1] * h + z[0] * (s * h)]
        }
    }
    butterfly(
        a,
        1,
        2,
        diagonal::<EVEN, _>(dp, -1.),
        diagonal::<EVEN, _>(dm, 1.),
    );
}

#[inline(always)]
fn fft16<T: Sample>(a: &mut [Complex<T>], roots: &[Complex]) {
    fft8::<true, _>(a);
    fft4(&mut a[8..]);
    fft4(&mut a[12..]);
    for k in 0..4 {
        let [c, s] = roots[4 + k];
        #[inline(always)]
        fn rotate<T: Sample>([re, im]: Complex<T>, c: f32, s: f32, diagonal: bool) -> Complex<T> {
            if diagonal {
                [(re - im * s.signum()) * c, (im + re * s.signum()) * c]
            } else {
                [im.madd(-s, re * c), re.madd(s, im * c)]
            }
        }
        butterfly(
            a,
            k,
            4,
            rotate(a[8 + k], c, -s, k == 2),
            rotate(a[12 + k], c, s, k == 2),
        );
    }
}

#[inline(always)]
fn combine<const Q: usize, T: Sample>(a: &mut [Complex<T>], roots: &[Complex]) {
    for k in 0..Q {
        let [c, s] = roots[Q + k];
        let [pr, pi] = a[2 * Q + k];
        let [mr, mi] = a[3 * Q + k];
        let p = [pr.madd(c, pi * s), pi.madd(c, -pr * s)];
        let m = [mr.madd(c, -mi * s), mi.madd(c, mr * s)];
        butterfly(a, k, Q, p, m);
    }
}

#[inline(always)]
fn fft32<T: Sample>(a: &mut [Complex<T>], roots: &[Complex]) {
    fft16(a, roots);
    fft8::<false, _>(&mut a[16..]);
    fft8::<false, _>(&mut a[24..]);
    combine::<8, _>(a, roots);
}
macro_rules! stage {
    ($name:ident,$half:ident,$quarter:ident,$q:literal) => {
        #[inline(always)]
        fn $name<T: Sample>(a: &mut [Complex<T>], roots: &[Complex]) {
            $half(a, roots);
            $quarter(&mut a[2 * $q..], roots);
            $quarter(&mut a[3 * $q..], roots);
            combine::<$q, _>(a, roots);
        }
    };
}
stage!(fft64, fft32, fft16, 16);
stage!(fft128, fft64, fft32, 32);
stage!(fft256, fft128, fft64, 64);
stage!(fft512, fft256, fft128, 128);
