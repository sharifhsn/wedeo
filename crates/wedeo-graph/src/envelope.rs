//! Sample-domain fade curves and crossfades. Conventions follow
//! FFmpeg libavfilter/af_afade.c (Paul B Mahol, LGPL-2.1-or-later).
use std::f64::consts::{FRAC_1_PI, FRAC_2_PI, PI};
use wedeo_core::{AudioBlock, Buffer, Error, Result, SampleFormat};
#[derive(Clone, Copy, Debug)]
pub enum Curve {
    None,
    Tri,
    Qsin,
    Esin,
    Hsin,
    Log,
    Ipar,
    Qua,
    Cub,
    Squ,
    Cbr,
    Par,
    Exp,
    Iqsin,
    Ihsin,
    Dese,
    Desi,
    Losi,
    Sinc,
    Isinc,
    Quat,
    Quatr,
    Qsin2,
    Hsin2,
}
impl std::str::FromStr for Curve {
    type Err = Error;
    fn from_str(s: &str) -> Result<Self> {
        use Curve::*;
        match s {
            "nofade" | "-1" => Ok(None),
            "tri" | "0" => Ok(Tri),
            "qsin" | "1" => Ok(Qsin),
            "esin" | "2" => Ok(Esin),
            "hsin" | "3" => Ok(Hsin),
            "log" | "4" => Ok(Log),
            "ipar" | "5" => Ok(Ipar),
            "qua" | "6" => Ok(Qua),
            "cub" | "7" => Ok(Cub),
            "squ" | "8" => Ok(Squ),
            "cbr" | "9" => Ok(Cbr),
            "par" | "10" => Ok(Par),
            "exp" | "11" => Ok(Exp),
            "iqsin" | "12" => Ok(Iqsin),
            "ihsin" | "13" => Ok(Ihsin),
            "dese" | "14" => Ok(Dese),
            "desi" | "15" => Ok(Desi),
            "losi" | "16" => Ok(Losi),
            "sinc" | "17" => Ok(Sinc),
            "isinc" | "18" => Ok(Isinc),
            "quat" | "19" => Ok(Quat),
            "quatr" | "20" => Ok(Quatr),
            "qsin2" | "21" => Ok(Qsin2),
            "hsin2" | "22" => Ok(Hsin2),
            _ => Err(Error::invalid_argument(
                "fade",
                format!("unknown curve '{s}'"),
            )),
        }
    }
}
impl Curve {
    pub fn gain(self, x: f64) -> f64 {
        use Curve::*;
        let x = x.clamp(0., 1.);
        let cube = |a: f64| a * a * a;
        let qsin = || (x * PI / 2.).sin();
        let hsin = || (1. - (x * PI).cos()) / 2.;
        match self {
            None => 1.,
            Tri => x,
            Qsin => qsin(),
            Iqsin => FRAC_2_PI * x.asin(),
            Esin => 1. - (PI / 4. * (cube(2. * x - 1.) + 1.)).cos(),
            Hsin => hsin(),
            Ihsin => FRAC_1_PI * (1. - 2. * x).acos(),
            Exp => (-11.512925464970227 * (1. - x)).exp(),
            Log => (1. + 0.2 * x.log10()).clamp(0., 1.),
            Par => 1. - (1. - x).sqrt(),
            Ipar => 1. - (1. - x) * (1. - x),
            Qua => x * x,
            Cub => cube(x),
            Squ => x.sqrt(),
            Cbr => x.cbrt(),
            Dese => {
                if x <= 0.5 {
                    (2. * x).cbrt() / 2.
                } else {
                    1. - (2. * (1. - x)).cbrt() / 2.
                }
            }
            Desi => {
                if x <= 0.5 {
                    cube(2. * x) / 2.
                } else {
                    1. - cube(2. * (1. - x)) / 2.
                }
            }
            Losi => {
                let a: f64 = 1. / (1. - 0.787) - 1.;
                let b = 1. / (1. + a.exp());
                let c = 1. / (1. + (-a).exp());
                (1. / (1. + (-((x - 0.5) * a * 2.)).exp()) - b) / (c - b)
            }
            Sinc => {
                if x >= 1. {
                    1.
                } else {
                    let a = PI * (1. - x);
                    a.sin() / a
                }
            }
            Isinc => {
                if x <= 0. {
                    0.
                } else {
                    let a = PI * x;
                    1. - a.sin() / a
                }
            }
            Quat => x * x * x * x,
            Quatr => x.powf(0.25),
            Qsin2 => qsin() * qsin(),
            Hsin2 => hsin().powi(2),
        }
    }
}
fn value(fmt: SampleFormat, b: &[u8]) -> f64 {
    match fmt.packed() {
        SampleFormat::U8 => f64::from(b[0]) - 128.,
        SampleFormat::S16 => f64::from(i16::from_ne_bytes(b.try_into().unwrap())),
        SampleFormat::S32 => f64::from(i32::from_ne_bytes(b.try_into().unwrap())),
        SampleFormat::S64 => i64::from_ne_bytes(b.try_into().unwrap()) as f64,
        SampleFormat::F32 => f64::from(f32::from_ne_bytes(b.try_into().unwrap())),
        SampleFormat::F64 => f64::from_ne_bytes(b.try_into().unwrap()),
        _ => unreachable!(),
    }
}
fn put(fmt: SampleFormat, dst: &mut [u8], v: f64) {
    match fmt.packed() {
        SampleFormat::U8 => dst[0] = (128. + v) as u8,
        SampleFormat::S16 => dst.copy_from_slice(&(v as i32 as i16).to_ne_bytes()),
        SampleFormat::S32 => dst.copy_from_slice(
            &(if v.trunc() > f64::from(i32::MAX) || v.trunc() < f64::from(i32::MIN) {
                i32::MIN
            } else {
                v as i32
            })
            .to_ne_bytes(),
        ),
        SampleFormat::S64 => dst.copy_from_slice(&(v as i64).to_ne_bytes()),
        SampleFormat::F32 => dst.copy_from_slice(&(v as f32).to_ne_bytes()),
        SampleFormat::F64 => dst.copy_from_slice(&v.to_ne_bytes()),
        _ => unreachable!(),
    }
}
/// Apply one envelope or the sum of two in the native sample representation.
/// Quantize integer audio only once, after adding the two products.
pub fn blend(
    mut a: AudioBlock,
    b: Option<&AudioBlock>,
    gains: impl Fn(usize) -> (f64, f64),
) -> Result<AudioBlock> {
    if a.planes.len() != a.expected_plane_count()
        || b.is_some_and(|b| {
            b.nb_samples != a.nb_samples
                || b.format != a.format
                || b.sample_rate != a.sample_rate
                || b.channel_layout != a.channel_layout
                || b.planes.len() != a.planes.len()
        })
    {
        return Err(Error::invalid_argument("fade", "incompatible PCM blocks"));
    }
    let bytes = a.format.bytes_per_sample();
    let size = a.bytes_per_plane();
    let channels = if a.format.is_planar() {
        1
    } else {
        a.channel_layout.nb_channels as usize
    };
    if channels == 0 || bytes == 0 {
        return Err(Error::invalid_data("fade", "invalid audio format"));
    }
    let stride = bytes * channels;
    for (i, p) in a.planes.iter_mut().enumerate() {
        let src = p
            .data()
            .get(..size)
            .ok_or_else(|| Error::invalid_data("fade", "short audio plane"))?;
        let other = b
            .map(|b| {
                b.planes[i]
                    .data()
                    .get(..size)
                    .ok_or_else(|| Error::invalid_data("fade", "short second plane"))
            })
            .transpose()?;
        let mut out = Buffer::new(size);
        let dst = out.try_data_mut().unwrap();
        for (s, frame) in dst.chunks_exact_mut(stride).enumerate() {
            let (ga, gb) = gains(s);
            let off = s * stride;
            for (ch, y) in frame.chunks_exact_mut(bytes).enumerate() {
                let k = off + ch * bytes;
                let x = value(a.format, &src[k..k + bytes]) * ga;
                put(
                    a.format,
                    y,
                    other.map_or(x, |p| x + value(a.format, &p[k..k + bytes]) * gb),
                );
            }
        }
        *p = out;
    }
    Ok(a)
}
