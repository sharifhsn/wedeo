//! H.265 / HEVC encoder — write-side building blocks.
//!
//! The encode stack mirrors the decode stack bottom-up:
//!
//! * [`bitwriter::BitWriter`] — the MSB-first RBSP bit sink (`u(n)`,
//!   `ue(v)` / `se(v)`, `rbsp_trailing_bits()`).
//! * [`nal`] — §7.4.1.1 emulation-prevention escaping, the §7.3.1.2
//!   NAL header, and Annex B framing.
//! * [`cabac::CabacEncoder`] — the §9.3.5 arithmetic encoding engine
//!   (the spec's informative encoder that "matches the arithmetic
//!   decoding engine described in clause 9.3.4.3").
//!
//! Every layer is pinned against the crate's own decode side: bit
//! fields re-read through [`crate::bitreader::BitReader`], NAL units
//! re-walked through [`crate::nal`], and CABAC bin streams re-decoded
//! through [`crate::cabac::CabacEngine`].

// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod bitwriter;
// internal — exposed for tests/fuzz; not part of the stable API
mod aq;
#[doc(hidden)]
pub mod cabac;
pub mod ctu;
pub mod hrd;
pub mod inter;
pub mod intra;
pub mod loopfilter;
pub mod pyramid;
// internal — exposed for tests/fuzz; not part of the stable API
#[cfg(test)]
mod ccp_streams;
#[cfg(test)]
mod layered_streams;
#[doc(hidden)]
pub mod nal;
#[cfg(test)]
mod palette_streams;
pub mod pcm;
pub mod rate;
#[cfg(test)]
mod rdpcm_streams;
// internal — the sample-format plumbing of the widened coders
pub(crate) mod sample;
#[cfg(test)]
mod scc_streams;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod quant;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod residual;
// internal — exposed for tests/fuzz; not part of the stable API
#[doc(hidden)]
pub mod wp;

/// Registry-encoder coding mode, selected by the `mode` codec option.
#[derive(Debug)]
enum EncodeMode {
    /// PCM-only IDR bootstrap: bit-exact lossless, every CU a
    /// §7.3.8.7 PCM block. The default (`mode` absent or `"pcm"`).
    Pcm,
    /// Real CABAC intra coding ([`intra::encode_idr_intra_au`]) at
    /// the carried `SliceQpY` (`mode = "intra"`, `qp` option, default
    /// 26) with the carried §8.7 in-loop filters (`deblock` / `sao`
    /// options); the `bitrate` option swaps the constant QP for a
    /// per-frame ABR election.
    Intra {
        /// Constant `SliceQpY` when `rc` is off.
        qp: i32,
        /// Quadtree-coder geometry (the `ctb` option; `None` keeps
        /// the fixed-geometry bootstrap coder).
        tree: Option<ctu::TreeCfg>,
        /// CTU-level rate feedback (the `cturc` option).
        ctu_rc: bool,
        /// The §8.7 in-loop filter switches.
        lf: loopfilter::LoopFilterCfg,
        /// ABR controller (the `bitrate` / `fps` options).
        rc: Option<rate::RateController>,
        /// Spatial adaptive-quantization strength (the `aq` option,
        /// 0..=3; nonzero signals per-CTB `cu_qp_delta`).
        aq: u8,
        /// §E.2.1 VUI timing declaration (an explicit `fps` option).
        timing: Option<(u32, u32)>,
        /// HRD signalling (the `hrd` option): the §E.2.2 schedule the
        /// SPS VUI declares plus the Annex C clock that emits and
        /// enforces the per-AU §D.2.2 / §D.2.3 SEI.
        hrd: Option<(hrd::HrdSignalCfg, hrd::HrdClock)>,
    },
    /// Low-delay inter coding (`mode = "inter"`): `IDR, P, P, …`
    /// GOPs through [`inter::LowDelayPEncoder`] (`qp` option, default
    /// 26; `gop` option = GOP length in frames, default 0 = a single
    /// leading IDR).
    Inter(inter::LowDelayPEncoder),
    /// Hierarchical-B coding (`mode = "inter"` + `pyramid = <gop>`):
    /// dyadic B pyramids through [`pyramid::PyramidEncoder`] —
    /// out-of-order coding, so packets arrive in bursts per mini-GOP
    /// and [`Encoder::flush`] emits the low-delay tail.
    Pyramid {
        /// The buffering pyramid encoder.
        enc: pyramid::PyramidEncoder,
        /// `log2(gop)` — the dts-behind-pts reorder delay in frames.
        delay: i64,
        /// The caller-supplied pts of each pushed frame, by display
        /// index (`None` ⇒ the display index itself).
        pts_by_display: Vec<Option<i64>>,
        /// Decode-order packet counter (drives dts).
        decode_count: i64,
    },
}

/// The planes of one `mode = "intra"` frame.
#[derive(Clone, Copy)]
enum IntraPlanes<'a> {
    /// 8-bit 4:2:0 `[Y, Cb, Cr]` (the historical coders' input).
    Narrow([&'a [u8]; 3]),
    /// Any other layout, `u16` samples (chroma empty for monochrome).
    Wide([&'a [u16]; 3]),
}

use std::collections::VecDeque;

use oxideav_core::{
    CodecId, CodecParameters, Encoder, Error, ExecutionContext, Frame, Packet, PixelFormat, Result,
    TimeBase,
};

/// H.265 registry encoder behind the [`oxideav_core::Encoder`]
/// contract. Every input frame becomes one Annex B access unit — a
/// self-contained IDR (`VPS + SPS + PPS + IDR_N_LP`) in the two intra
/// modes and at inter-mode GOP starts, or a `TRAIL_R` P slice inside
/// an inter-mode GOP. Three coding modes, selected by the `mode`
/// codec option:
///
/// * `"pcm"` (default) — the PCM-only bootstrap: every coding unit a
///   §7.3.8.7 PCM block, bit-exact lossless.
/// * `"intra"` — real CABAC intra coding (§8.4 prediction + forward
///   transform/quant + §7.3.8 syntax) at the `qp` option's
///   `SliceQpY` (0..=51, default 26).
/// * `"inter"` — low-delay `IDR, P, P, …` coding (§8.5 inter
///   prediction with per-CTU skip / merge / AMVP / intra decisions)
///   at the `qp` option's `SliceQpY`; the `gop` option sets the IDR
///   period in frames (default 0 = a single leading IDR); the
///   `bslices` option (`"1"` / `"true"`) codes the non-IDR frames as
///   low-delay B slices; the `amp` option switches to the AMP stream
///   configuration (`MinCbSizeY == 8`, `amp_enabled_flag == 1`, the
///   four asymmetric PART_2NxnU/2NxnD/nLx2N/nRx2N shapes competing in
///   the inter CU ladder); the `pyramid` option (a power of two in
///   2..=16) switches to hierarchical-B coding — dyadic mini-GOPs
///   coded out of display order with per-layer QP offsets — the
///   `pyramidstep` option (0..=6, default 1) sets the per-layer step
///   of that hierarchical allocation (`SliceQpY = base + layer *
///   step`, composing with `aq`'s per-CTB deltas on top); packets
///   then arrive in bursts per mini-GOP (dts trails pts by
///   `log2(pyramid)` frames) and `flush()` emits the tail. `pyramid`
///   excludes the `gop` / `bslices` options.
///
/// The `"intra"` and `"inter"` modes accept the §8.7 in-loop filter
/// options `deblock` and `sao` (`"1"` / `"true"` to enable): the
/// encoder then signals the filters, elects them per slice / CTB
/// against distortion, and reconstructs through them (the reference
/// path a conforming decoder holds).
///
/// The `bitrate` option (bits per second, optional `k` / `M` suffix)
/// switches the `"intra"` / `"inter"` modes from constant QP to
/// average-bitrate coding: [`rate::RateControlCfg`] semantics, with
/// the `fps` option (`"25"` or `"30000/1001"`, default 25) fixing the
/// frame rate the budget is spread over and an explicit `qp` option
/// seeding the starting QP. `fps` also sets the packet time base.
/// `bufsize` (bits; requires `bitrate`) adds a VBV constraint: no
/// access unit may exceed the modelled decoder buffer (frames are
/// re-encoded at a higher QP when needed) — on the low-delay, intra
/// AND pyramid paths, the last with per-access-unit accounting at
/// each decode instant across the mini-GOP burst.
///
/// The `aq` option (1..=3, `"intra"` / `"inter"` modes) enables
/// spatial adaptive quantization: per-CTB QP offsets from luma
/// activity, signalled through §7.3.8.10 `cu_qp_delta`.
///
/// The `hrd` option (`"1"` / `"true"`; requires `bitrate`, `bufsize`
/// AND an explicit `fps`) declares and enforces HRD conformance: the
/// SPS VUI gains a §E.2.2 `hrd_parameters( )` delivery schedule (NAL
/// HRD, one CPB at the target rate and VBV size, VBR, fixed picture
/// rate), every IRAP access unit carries a §D.2.2 buffering-period
/// SEI, every access unit a §D.2.3 pic-timing SEI (the pyramid's
/// `pic_dpb_output_delay` carries its reorder schedule), and coded
/// sizes are additionally capped by an exact Annex C CPB replay so
/// the emitted stream satisfies the §C.4 conformance conditions.
/// The `cbr` option (requires `hrd`) switches the schedule to
/// constant-bit-rate delivery (`cbr_flag == 1`): back-to-back
/// eq. C-3 arrivals, mid-stream initial delays held to the
/// two-sided eq. C-19 bound, and §7.3.4 filler-data NAL units
/// padding underruns so the CPB cannot overflow (needs a `bufsize`
/// of at least two frame intervals of the bitrate).
///
/// The `still` option (`"1"` / `"true"`; `"pcm"` / `"intra"` modes)
/// signals every access unit as an Annex A.3.4 **Main Still Picture**
/// bitstream — `general_profile_idc == 3` with the Main / Main 10 /
/// Main Still Picture compatibility flags and
/// `general_one_picture_only_constraint_flag`, a one-picture DPB
/// (`sps_max_dec_pic_buffering_minus1 == 0`) — the form HEIF `hvc1`
/// image items carry (each access unit is already a self-contained
/// `VPS + SPS + PPS + IDR` single-picture CVS in those modes).
///
/// A `YuvJ420P` (full-range) input is accepted as the twin of
/// `Yuv420P` — same sample path — and, absent an explicit `range`
/// option, signals `video_full_range_flag == 1` on its own. The
/// frames' trailing side-channel records (a colour signal, palette,
/// significant bits, layer identity) are not picture planes
/// (`VideoFrame::image_planes`); absent explicit options
/// the stream's [`CodecParameters::color_signal`] range and colour
/// code points default the VUI block, and on the `pcm` / `intra`
/// modes (an SPS per picture) a frame's own colour-signal record
/// refines them.
///
/// Every other HEIC sample layout — `Yuv420P10Le` / `Yuv420P12Le`,
/// `Yuv422P(J)` / `Yuv422P10Le` / `Yuv422P12Le`, `Yuv444P(J)` /
/// `Yuv444P10Le` / `Yuv444P12Le`, `Gray8` / `Gray10Le` / `Gray12Le`
/// (little-endian 16-bit planes above 8 bits, one plane for grey) —
/// codes on the `"pcm"` mode (lossless; `Gray16Le` too) AND the
/// `"intra"` mode: lossy through the quadtree coder (`ctb` defaults
/// to 64 there; every quadtree tool, filter, rate-control and VUI
/// option applies), `qp` reaching down to `−QpBdOffsetY` (−12 at 10
/// bits, −24 at 12), the SPS carrying the chroma format and bit
/// depths and the PTL the layout's Annex A row (Main 10 / Main 10
/// Still Picture, or `general_profile_idc == 4` with the Table A.2
/// constraint flags — plus the intra / one-picture-only flags under
/// `still`). The inter modes stay 8-bit 4:2:0. `cqpoffset` (−12..=12,
/// the quadtree intra coder) writes `pps_cb_qp_offset ==
/// pps_cr_qp_offset` and quantizes / deblocks chroma at it (default
/// 0).
///
/// The `range` option (`"full"` / `"limited"`) and the H.273 code
/// points `colorprim` / `transfer` / `matrix` (0..=255; any given one
/// enables the colour description, the others defaulting to 2 =
/// unspecified) write the §E.2.1 `video_signal_type` block into the
/// SPS VUI — an image reader takes the sample range from there, so a
/// full-range still MUST say so. `vpsid` / `spsid` / `ppsid` (0..=15 /
/// 0..=15 / 0..=63) set the parameter-set ids, letting a container
/// give sibling streams (an image and its alpha plane) distinct
/// parameter sets. All default off / 0 (byte-stable).
///
/// 4:2:0 8-bit input of ANY nonzero size: the coded picture is the
/// size rounded up to a multiple of 16 (edge-replicated padding) and
/// a §7.4.3.2.1 conformance window crops it back — to the even
/// rounding of an odd size, since 4:2:0 crops are in units of two
/// luma samples (a container's clean aperture expresses the odd last
/// column / row). `general_level_idc` follows Table A.8 by picture
/// size and side length.
pub struct H265Encoder {
    codec_id: CodecId,
    output_params: CodecParameters,
    /// The caller's picture size (the output size after cropping).
    width: usize,
    height: usize,
    /// `pic_width_in_luma_samples` / `pic_height_in_luma_samples`:
    /// the caller's size rounded up to a multiple of 16 (the coders'
    /// CTB-friendly geometry); input planes are edge-replicated into
    /// the padding.
    coded_width: usize,
    coded_height: usize,
    /// The §7.4.3.2.1 window cropping the coded picture back to the
    /// caller's size (right / bottom offsets in chroma units), `None`
    /// when no padding was needed.
    crop: Option<(u32, u32)>,
    /// The input sample layout (8-bit 4:2:0 unless another planar
    /// input format was declared): a PCM still layout under `mode =
    /// "pcm"`, the quadtree intra coder's [`sample::SampleFmt`] under
    /// `mode = "intra"`.
    layout: pcm::PcmLayout,
    /// [`Self::layout`] as the coder's sample format.
    fmt: sample::SampleFmt,
    /// The `cqpoffset` option (PPS chroma QP offsets, intra mode).
    chroma_qp_offset: i32,
    /// `true` when the caller fixed the `range` option (a per-frame
    /// colour-signal record then never overrides the VUI range).
    range_explicit: bool,
    /// `true` when the caller gave any `colorprim` / `transfer` /
    /// `matrix` code point.
    colour_explicit: bool,
    /// The `still` option: Main Still Picture profile signalling on
    /// every (single-picture) access unit.
    still: bool,
    /// The `range` / `colorprim` / `transfer` / `matrix` options.
    video_signal: Option<intra::VideoSignal>,
    /// The `vpsid` / `spsid` / `ppsid` options.
    ids: intra::ParameterSetIds,
    mode: EncodeMode,
    ready: VecDeque<Packet>,
    frame_index: i64,
    /// Packet time base (`fps_den / fps_num` from the `fps` option;
    /// default 1/25).
    time_base: TimeBase,
    /// The [`ExecutionContext`] worker budget (1 until the host sets
    /// one): the quadtree coder decides the tiles of a picture on up
    /// to this many threads. Serial by default; the bytes never
    /// depend on it.
    threads: usize,
}

/// Former name of [`H265Encoder`] (from when the registry encoder was
/// PCM-only).
pub type H265PcmEncoder = H265Encoder;

impl std::fmt::Debug for H265Encoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H265Encoder")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("mode", &self.mode)
            .field("ready", &self.ready.len())
            .finish()
    }
}

/// Direct factory endpoint: construct the software H.265 encoder.
/// Codec options: `mode` (`"pcm"` lossless bootstrap, the default,
/// `"intra"` real CABAC intra coding, or `"inter"` low-delay P GOPs),
/// `qp` (`SliceQpY` 0..=51 for the intra / inter modes, default 26),
/// `gop` (inter mode IDR period, default 0 = single leading IDR),
/// `amp` (inter mode: asymmetric motion partitions), the in-loop
/// filter switches `deblock` / `sao` (intra / inter modes; default
/// off), the ABR pair `bitrate` / `fps` (intra / inter modes:
/// per-frame QP elected against a target average bitrate), and `aq`
/// (intra / inter modes: spatial adaptive quantization via per-CTB
/// `cu_qp_delta`, strength 1..=3), plus `still` (pcm / intra modes:
/// Main Still Picture profile signalling), and the quadtree-coder
/// tools `sdh` / `rdoq` / `tudepth` / `sl` / `wp` / `wpp` / `tiles=CxR`
/// / `rd` / `cqpoffset` (all require `ctb`; `tiles` is the pass-1 fan-out unit under
/// [`oxideav_core::Encoder::set_execution_context`]; `rd` 0..=2 is the
/// intra mode-decision effort — 0 the historical SAD search, 1 a
/// SATD + signalling-bins rough decision with chroma-mode election,
/// 2 additionally a full coding pass over a short list of luma modes
/// — defaulting to 2 for a `still` and 0 otherwise).
///
/// # Errors
/// [`Error::InvalidData`] when width / height are missing or zero,
/// the pixel format is not one of the planar layouts above (or is
/// not 8-bit 4:2:0 on the inter modes, or is 16-bit grey on the intra
/// mode), or a codec option is malformed.
pub fn make_encoder(params: &CodecParameters) -> Result<Box<dyn Encoder>> {
    make_encoder_impl(params, false)
}

/// Open a low-delay or intra encoder with its Annex B VPS/SPS/PPS available
/// before the first input picture, for containers that require global headers.
pub fn make_movie_encoder(params: &CodecParameters) -> Result<Box<dyn Encoder>> {
    make_encoder_impl(params, true)
}

fn make_encoder_impl(params: &CodecParameters, global_headers: bool) -> Result<Box<dyn Encoder>> {
    let width = params
        .width
        .ok_or_else(|| Error::InvalidData("h265 encode: width is required".into()))?
        as usize;
    let height = params
        .height
        .ok_or_else(|| Error::InvalidData("h265 encode: height is required".into()))?
        as usize;
    if width == 0 || height == 0 {
        return Err(Error::InvalidData(format!(
            "h265 encode: dimensions must be nonzero, got {width}x{height}"
        )));
    }
    // `YuvJ420P` is the full-range alias of `Yuv420P` (same planar
    // layout): accepted as its twin, and its range is preserved in
    // the VUI unless the caller says otherwise (see `video_signal`).
    // The 4:2:2 / 4:4:4 `YuvJ*` twins wait for those coders.
    let full_range_input = matches!(
        params.pixel_format,
        Some(PixelFormat::YuvJ420P | PixelFormat::YuvJ422P | PixelFormat::YuvJ444P)
    );
    // Every other planar layout — monochrome, 4:2:2, 4:4:4, 10 / 12 /
    // 16-bit — codes as a lossless PCM still (`mode = "pcm"`) or through
    // the quadtree intra coder (`mode = "intra"`, 8..=12 bits); the
    // inter coders are 8-bit 4:2:0 only.
    let layout = match params.pixel_format {
        None | Some(PixelFormat::Yuv420P | PixelFormat::YuvJ420P) => pcm::PcmLayout::default(),
        Some(pf) => {
            let (chroma_format_idc, bit_depth) = match pf {
                PixelFormat::Gray8 => (0, 8),
                PixelFormat::Gray10Le => (0, 10),
                PixelFormat::Gray12Le => (0, 12),
                PixelFormat::Gray16Le => (0, 16),
                PixelFormat::Yuv420P10Le => (1, 10),
                PixelFormat::Yuv420P12Le => (1, 12),
                PixelFormat::Yuv422P | PixelFormat::YuvJ422P => (2, 8),
                PixelFormat::Yuv422P10Le => (2, 10),
                PixelFormat::Yuv422P12Le => (2, 12),
                PixelFormat::Yuv444P | PixelFormat::YuvJ444P => (3, 8),
                PixelFormat::Yuv444P10Le => (3, 10),
                PixelFormat::Yuv444P12Le => (3, 12),
                other => {
                    return Err(Error::InvalidData(format!(
                    "h265 encode: unsupported pixel format {other:?} (planar YUV 4:2:0 / 4:2:2 / \
                         4:4:4 at 8 / 10 / 12 bits or grey at 8 / 10 / 12 / 16 bits)"
                )))
                }
            };
            if params.options.get("mode") == Some("inter") {
                return Err(Error::InvalidData(format!(
                    "h265 encode: {pf:?} input is supported by modes \"pcm\" and \"intra\" (the \
                     inter coders take yuv420p)"
                )));
            }
            pcm::PcmLayout {
                chroma_format_idc,
                bit_depth,
            }
        }
    };
    // The coders work on CTB-friendly pictures (multiples of 16);
    // anything else is padded by edge replication and cropped back by
    // a §7.4.3.2.1 conformance window. The window offsets are in
    // chroma units (SubWidthC / SubHeightC luma samples), so a 4:2:0
    // odd size outputs one extra column / row (the container's
    // clean-aperture is the place for odd sizes).
    let (sub_w, sub_h) = layout.sub_wh();
    let coded_width = width.div_ceil(16) * 16;
    let coded_height = height.div_ceil(16) * 16;
    let out_width = width.div_ceil(sub_w) * sub_w;
    let out_height = height.div_ceil(sub_h) * sub_h;
    let crop = (coded_width != out_width || coded_height != out_height).then(|| {
        (
            ((coded_width - out_width) / sub_w) as u32,
            ((coded_height - out_height) / sub_h) as u32,
        )
    });
    // `qp` — SliceQpY: 0..=51, or −QpBdOffsetY..=51 on a deep layout
    // coded by the intra mode (e.g. −12..=51 at 10 bits).
    let qp_min = if params.options.get("mode") == Some("intra") {
        -6 * (i32::from(layout.bit_depth.min(12)) - 8)
    } else {
        0
    };
    let parse_qp = |params: &CodecParameters| -> Result<i32> {
        match params.options.get("qp") {
            None => Ok(26),
            Some(v) => v
                .parse::<i32>()
                .ok()
                .filter(|q| (qp_min..=51).contains(q))
                .ok_or_else(|| {
                    Error::InvalidData(format!("h265 encode: qp must be {qp_min}..=51, got {v:?}"))
                }),
        }
    };
    let parse_flag = |params: &CodecParameters, key: &str| -> Result<bool> {
        match params.options.get(key) {
            None | Some("0") | Some("false") => Ok(false),
            Some("1") | Some("true") => Ok(true),
            Some(v) => Err(Error::InvalidData(format!(
                "h265 encode: {key} must be 0/1/true/false, got {v:?}"
            ))),
        }
    };
    let parse_lf = |params: &CodecParameters| -> Result<loopfilter::LoopFilterCfg> {
        let sao = parse_flag(params, "sao")?;
        Ok(loopfilter::LoopFilterCfg {
            deblocking: parse_flag(params, "deblock")?,
            sao_luma: sao,
            sao_chroma: sao,
        })
    };
    // `bitrate` — bits per second, optional `k` / `M` suffix.
    let parse_bitrate = |params: &CodecParameters| -> Result<Option<u64>> {
        let Some(v) = params.options.get("bitrate") else {
            return Ok(None);
        };
        let (digits, mult) = match v.as_bytes().last() {
            Some(b'k' | b'K') => (&v[..v.len() - 1], 1_000u64),
            Some(b'M') => (&v[..v.len() - 1], 1_000_000),
            _ => (v, 1),
        };
        digits
            .parse::<u64>()
            .ok()
            .map(|n| n.saturating_mul(mult))
            .filter(|&b| b >= 1_000)
            .map(Some)
            .ok_or_else(|| {
                Error::InvalidData(format!(
                    "h265 encode: bitrate must be an integer >= 1000 bits/s \
                     (optional k/M suffix), got {v:?}"
                ))
            })
    };
    // `fps` — `"25"` or `"30000/1001"`, default 25.
    let parse_fps = |params: &CodecParameters| -> Result<(u32, u32)> {
        let Some(v) = params.options.get("fps") else {
            return Ok((25, 1));
        };
        let parsed = match v.split_once('/') {
            None => v.parse::<u32>().ok().map(|n| (n, 1)),
            Some((n, d)) => n.parse::<u32>().ok().zip(d.parse::<u32>().ok()),
        };
        parsed.filter(|&(n, d)| n > 0 && d > 0).ok_or_else(|| {
            Error::InvalidData(format!(
                "h265 encode: fps must be a positive integer or num/den ratio, got {v:?}"
            ))
        })
    };
    // `aq` — spatial adaptive-quantization strength 0..=3.
    let parse_aq = |params: &CodecParameters| -> Result<u8> {
        match params.options.get("aq") {
            None => Ok(0),
            Some(v) => v.parse::<u8>().ok().filter(|&a| a <= 3).ok_or_else(|| {
                Error::InvalidData(format!("h265 encode: aq must be 0..=3, got {v:?}"))
            }),
        }
    };
    // `ctb` — quadtree-coder CTB size (16 / 32 / 64): routes the
    // intra / inter modes through the recursive coding-quadtree coder
    // (encoder::ctu) instead of the fixed one-CU-per-CTB bootstrap.
    let parse_ctb = |params: &CodecParameters| -> Result<Option<ctu::TreeCfg>> {
        match params.options.get("ctb") {
            None => Ok(None),
            Some(v) => v
                .parse::<usize>()
                .ok()
                .and_then(ctu::TreeCfg::new)
                .map(Some)
                .ok_or_else(|| {
                    Error::InvalidData(format!("h265 encode: ctb must be 16, 32 or 64, got {v:?}"))
                }),
        }
    };
    let mut tree = parse_ctb(params)?;
    // Deep layouts (anything but 8-bit 4:2:0) code lossy through the
    // quadtree coder only (the fixed-geometry bootstrap coder is
    // 8-bit 4:2:0): `ctb` defaults to 64 there, and the depth is
    // capped at 12 bits (the format range extensions profiles above
    // are the 16-bit Intra / Still Picture rows, which need the
    // extended-precision tools).
    let deep_intra =
        layout != pcm::PcmLayout::default() && params.options.get("mode") == Some("intra");
    if deep_intra {
        if layout.bit_depth > 12 {
            return Err(Error::InvalidData(format!(
                "h265 encode: {:?} input is supported by mode \"pcm\" only (the intra coder \
                 codes 8..=12-bit samples)",
                params.pixel_format.unwrap_or(PixelFormat::Gray16Le)
            )));
        }
        if tree.is_none() {
            tree = ctu::TreeCfg::new(64);
        }
    }
    let fmt = sample::SampleFmt::from_layout(layout);
    // Quadtree-coder tools (each requires `ctb`): `sdh` — sign data
    // hiding; `rdoq` — rate-distortion optimised quantization.
    let sdh = parse_flag(params, "sdh")?;
    let rdoq = parse_flag(params, "rdoq")?;
    // `tudepth` — max_transform_hierarchy_depth_intra / _inter (0..=3).
    let tudepth = match params.options.get("tudepth") {
        None => None,
        Some(v) => Some(v.parse::<u32>().ok().filter(|d| *d <= 3).ok_or_else(|| {
            Error::InvalidData(format!("h265 encode: tudepth must be 0..=3, got {v:?}"))
        })?),
    };
    // `sl` — scaling lists (0 off, 1 default, 2 flattened, 3
    // steepened).
    let sl = match params.options.get("sl") {
        None => None,
        Some(v) => Some(v.parse::<u8>().ok().filter(|m| *m <= 3).ok_or_else(|| {
            Error::InvalidData(format!("h265 encode: sl must be 0..=3, got {v:?}"))
        })?),
    };
    // `wp` — explicit weighted prediction (fade estimation).
    let wp = parse_flag(params, "wp")?;
    // `wpp` — entropy_coding_sync_enabled_flag; `tiles=CxR` — a
    // uniform tile grid (1..=8 columns / rows, more than one tile in
    // total; the pass-1 fan-out unit under `set_execution_context`).
    let wpp = parse_flag(params, "wpp")?;
    let tiles = match params.options.get("tiles") {
        None => None,
        Some(v) => {
            let grid = v
                .split_once('x')
                .and_then(|(c, r)| Some((c.parse::<u8>().ok()?, r.parse::<u8>().ok()?)))
                .filter(|&(c, r)| (1..=8).contains(&c) && (1..=8).contains(&r) && c * r > 1);
            Some(grid.ok_or_else(|| {
                Error::InvalidData(format!(
                    "h265 encode: tiles must be CxR with 1..=8 columns / rows and more than one tile, got {v:?}"
                ))
            })?)
        }
    };
    // `rd` — intra mode-decision effort (0..=2; default 2 for a still,
    // 0 otherwise — the historical streams stay byte-stable).
    let rd = match params.options.get("rd") {
        None => None,
        Some(v) => Some(v.parse::<u8>().ok().filter(|d| *d <= 2).ok_or_else(|| {
            Error::InvalidData(format!("h265 encode: rd must be 0..=2, got {v:?}"))
        })?),
    };
    if (sdh
        || rdoq
        || tudepth.is_some()
        || sl.is_some()
        || wp
        || wpp
        || tiles.is_some()
        || rd.is_some())
        && tree.is_none()
    {
        return Err(Error::InvalidData(
            "h265 encode: the sdh / rdoq / tudepth / sl / wp / wpp / tiles / rd options require the ctb option".into(),
        ));
    }
    if let Some(t) = tree.as_mut() {
        *t = t
            .with_sign_hiding(sdh)
            .with_rdoq(rdoq)
            .with_weighted_pred(wp)
            .with_wpp(wpp);
        if let Some(d) = tudepth {
            *t = t.with_tu_depth(d, d);
        }
        if let Some(m) = sl {
            *t = t.with_scaling_lists(m);
        }
        if let Some((c, r)) = tiles {
            *t = t.with_tiles(ctu::TileLayout::uniform(c, r));
        }
        *t = t.with_intra_rd(rd.unwrap_or(u8::from(parse_flag(params, "still")?) * 2));
    }
    // `cqpoffset` — pps_cb_qp_offset == pps_cr_qp_offset (−12..=12;
    // the quadtree intra coder).
    let chroma_qp_offset = match params.options.get("cqpoffset") {
        None => 0,
        Some(v) => {
            let off = v
                .parse::<i32>()
                .ok()
                .filter(|o| (-12..=12).contains(o))
                .ok_or_else(|| {
                    Error::InvalidData(format!(
                        "h265 encode: cqpoffset must be -12..=12, got {v:?}"
                    ))
                })?;
            if tree.is_none() || params.options.get("mode") != Some("intra") {
                return Err(Error::InvalidData(
                    "h265 encode: cqpoffset requires mode \"intra\" on the quadtree coder (ctb)"
                        .into(),
                ));
            }
            off
        }
    };
    // `cturc` — CTU-level rate feedback (requires bitrate + ctb).
    let ctu_rc = parse_flag(params, "cturc")?;
    if ctu_rc && (params.options.get("bitrate").is_none() || tree.is_none()) {
        return Err(Error::InvalidData(
            "h265 encode: cturc requires the bitrate and ctb options".into(),
        ));
    }
    // `tmvp` — temporal motion-vector prediction (inter mode).
    let tmvp = parse_flag(params, "tmvp")?;
    // `refs` — active references per list, 1..=4 (inter mode).
    let refs = match params.options.get("refs") {
        None => None,
        Some(v) => Some(
            v.parse::<usize>()
                .ok()
                .filter(|n| (1..=4).contains(n))
                .ok_or_else(|| {
                    Error::InvalidData(format!("h265 encode: refs must be 1..=4, got {v:?}"))
                })?,
        ),
    };
    if (tmvp || refs.is_some()) && params.options.get("mode") != Some("inter") {
        return Err(Error::InvalidData(
            "h265 encode: the tmvp / refs options require mode \"inter\"".into(),
        ));
    }
    let bitrate = parse_bitrate(params)?;
    // `bufsize` — VBV buffer size in bits, optional `k` / `M` suffix
    // (requires `bitrate`).
    let bufsize = match params.options.get("bufsize") {
        None => None,
        Some(v) => {
            if bitrate.is_none() {
                return Err(Error::InvalidData(
                    "h265 encode: bufsize requires the bitrate option".into(),
                ));
            }
            let (digits, mult) = match v.as_bytes().last() {
                Some(b'k' | b'K') => (&v[..v.len() - 1], 1_000u64),
                Some(b'M') => (&v[..v.len() - 1], 1_000_000),
                _ => (v, 1),
            };
            Some(
                digits
                    .parse::<u64>()
                    .ok()
                    .map(|n| n.saturating_mul(mult))
                    .filter(|&b| b >= 1_000)
                    .ok_or_else(|| {
                        Error::InvalidData(format!(
                            "h265 encode: bufsize must be an integer >= 1000 bits                              (optional k/M suffix), got {v:?}"
                        ))
                    })?,
            )
        }
    };
    let fps = parse_fps(params)?;
    // Declare the frame rate in the SPS VUI only when the caller
    // stated it (an explicit `fps` option).
    let fps_declared = params.options.get("fps").is_some();
    // `hrd` — HRD signalling + Annex C enforcement (requires
    // bitrate + bufsize + an explicit fps).
    let hrd_on = parse_flag(params, "hrd")?;
    if hrd_on && (bitrate.is_none() || bufsize.is_none() || !fps_declared) {
        return Err(Error::InvalidData(
            "h265 encode: hrd requires the bitrate, bufsize and fps options".into(),
        ));
    }
    // `cbr` — constant-bit-rate HRD delivery (requires `hrd`).
    let cbr_on = parse_flag(params, "cbr")?;
    if cbr_on && !hrd_on {
        return Err(Error::InvalidData(
            "h265 encode: cbr requires the hrd option".into(),
        ));
    }
    if params.options.get("pyramidstep").is_some() && params.options.get("pyramid").is_none() {
        return Err(Error::InvalidData(
            "h265 encode: pyramidstep requires the pyramid option".into(),
        ));
    }
    // `adaptivegop` — close mini-GOPs at scene cuts (requires `pyramid`).
    let adaptive_gop = parse_flag(params, "adaptivegop")?;
    if adaptive_gop && params.options.get("pyramid").is_none() {
        return Err(Error::InvalidData(
            "h265 encode: adaptivegop requires the pyramid option".into(),
        ));
    }
    // ABR configuration when `bitrate` is set: an explicit `qp`
    // `range` (`full` / `limited`) + `colorprim` / `transfer` /
    // `matrix` (H.273 code points 0..=255) — the §E.2.1
    // video_signal_type VUI block; missing colour code points default
    // to 2 (unspecified) when any is given.
    let video_signal = {
        let range = match params.options.get("range") {
            None => None,
            Some("full") | Some("pc") => Some(true),
            Some("limited") | Some("tv") => Some(false),
            Some(v) => {
                return Err(Error::InvalidData(format!(
                    "h265 encode: range must be \"full\" or \"limited\", got {v:?}"
                )))
            }
        };
        let code = |key: &str| -> Result<Option<u8>> {
            match params.options.get(key) {
                None => Ok(None),
                Some(v) => v.parse::<u8>().map(Some).map_err(|_| {
                    Error::InvalidData(format!(
                        "h265 encode: {key} must be an H.273 code point 0..=255, got {v:?}"
                    ))
                }),
            }
        };
        let (cp, tc, mc) = (code("colorprim")?, code("transfer")?, code("matrix")?);
        let colour = (cp.is_some() || tc.is_some() || mc.is_some())
            .then(|| (cp.unwrap_or(2), tc.unwrap_or(2), mc.unwrap_or(2)));
        // Without explicit options the stream's `ColorSignal` (the
        // container-level description) supplies the range and, when
        // any code point is specified, the colour description; a
        // `YuvJ*` frame declares full range by itself. An explicit
        // option always wins; a per-frame record refines these on the
        // per-picture-SPS modes (see `send_frame`).
        let stream_signal = &params.color_signal;
        let range = range
            .or(stream_signal.range.full_range_flag())
            .or(full_range_input.then_some(true));
        let colour = colour.or_else(|| {
            let any = !stream_signal.primaries.is_unspecified()
                || !stream_signal.transfer.is_unspecified()
                || !stream_signal.matrix.is_unspecified();
            any.then(|| {
                (
                    stream_signal.primaries.code_point(),
                    stream_signal.transfer.code_point(),
                    stream_signal.matrix.code_point(),
                )
            })
        });
        (range.is_some() || colour.is_some()).then(|| intra::VideoSignal {
            full_range: range.unwrap_or(false),
            colour,
        })
    };
    // Whether the `range` option was given: a per-frame `ColorSignal`
    // record may otherwise refine the VUI range on the modes that
    // write an SPS per picture.
    let range_explicit = params.options.get("range").is_some();
    let colour_explicit = ["colorprim", "transfer", "matrix"]
        .iter()
        .any(|k| params.options.get(k).is_some());
    // `vpsid` / `spsid` / `ppsid` — the parameter-set ids (0..=15 /
    // 0..=15 / 0..=63).
    let ids = {
        let id = |key: &str, max: u8| -> Result<u8> {
            match params.options.get(key) {
                None => Ok(0),
                Some(v) => v.parse::<u8>().ok().filter(|i| *i <= max).ok_or_else(|| {
                    Error::InvalidData(format!("h265 encode: {key} must be 0..={max}, got {v:?}"))
                }),
            }
        };
        intra::ParameterSetIds::new(id("vpsid", 15)?, id("spsid", 15)?, id("ppsid", 63)?)
    };
    // `still` — Annex A.3.4 Main Still Picture signalling; every
    // access unit of the two intra modes is a self-contained
    // single-picture CVS, which is exactly what the profile
    // describes. Meaningless for the inter GOPs.
    let still = parse_flag(params, "still")?;
    if still && params.options.get("mode") == Some("inter") {
        return Err(Error::InvalidData(
            "h265 encode: the still option requires mode \"pcm\" or \"intra\"".into(),
        ));
    }
    // option seeds the controller's starting QP.
    let rc_cfg = |params: &CodecParameters, qp: i32| -> rate::RateControlCfg {
        let mut cfg = rate::RateControlCfg::new(bitrate.unwrap_or(0), fps.0, fps.1);
        if params.options.get("qp").is_some() {
            cfg.initial_qp = Some(qp);
        }
        cfg.vbv_buffer_bits = bufsize;
        cfg
    };
    let mode = match params.options.get("mode") {
        None | Some("pcm") => {
            if parse_lf(params)?.any() {
                return Err(Error::InvalidData(
                    "h265 encode: deblock/sao options require mode \"intra\" or \"inter\"".into(),
                ));
            }
            if parse_flag(params, "amp")? {
                return Err(Error::InvalidData(
                    "h265 encode: the amp option requires mode \"inter\"".into(),
                ));
            }
            if bitrate.is_some() {
                return Err(Error::InvalidData(
                    "h265 encode: the bitrate option requires mode \"intra\" or \"inter\" \
                     (PCM coding is lossless fixed-rate)"
                        .into(),
                ));
            }
            if parse_aq(params)? != 0 {
                return Err(Error::InvalidData(
                    "h265 encode: the aq option requires mode \"intra\"".into(),
                ));
            }
            if tree.is_some() {
                return Err(Error::InvalidData(
                    "h265 encode: the ctb option requires mode \"intra\" or \"inter\"".into(),
                ));
            }
            EncodeMode::Pcm
        }
        Some("intra") => {
            if parse_flag(params, "amp")? {
                return Err(Error::InvalidData(
                    "h265 encode: the amp option requires mode \"inter\"".into(),
                ));
            }
            let qp = parse_qp(params)?;
            EncodeMode::Intra {
                qp,
                tree,
                ctu_rc,
                lf: parse_lf(params)?,
                rc: bitrate.map(|_| {
                    rate::RateController::new(&rc_cfg(params, qp), coded_width, coded_height)
                }),
                aq: parse_aq(params)?,
                timing: fps_declared.then_some((fps.1, fps.0)),
                hrd: match hrd_on {
                    false => None,
                    true => {
                        let signal = hrd::HrdSignalCfg::for_rate(
                            bitrate.unwrap_or(64),
                            bufsize.unwrap_or(16),
                        )
                        .with_cbr(cbr_on);
                        if cbr_on {
                            let tick_bits = signal.bit_rate.saturating_mul(u64::from(fps.1))
                                / u64::from(fps.0.max(1));
                            if signal.cpb_size < tick_bits.saturating_mul(2) {
                                return Err(Error::InvalidData(format!(
                                    "h265 encode: {}",
                                    intra::IntraEncodeError::CbrCpbTooSmall
                                )));
                            }
                        }
                        Some((signal, hrd::HrdClock::new(signal, fps.0, fps.1)))
                    }
                },
            }
        }
        Some("inter") => {
            let qp = parse_qp(params)?;
            if let Some(v) = params.options.get("pyramid") {
                if params.options.get("gop").is_some() || params.options.get("bslices").is_some() {
                    return Err(Error::InvalidData(
                        "h265 encode: pyramid excludes the gop / bslices options".into(),
                    ));
                }
                let g = v
                    .parse::<usize>()
                    .ok()
                    .filter(|g| (2..=16).contains(g))
                    .ok_or_else(|| {
                        Error::InvalidData(format!(
                            "h265 encode: pyramid must be in 2..=16, got {v:?}"
                        ))
                    })?;
                // `pyramidstep` — the per-layer QP step of the
                // hierarchical rate allocation (SliceQpY = base +
                // layer * step; default 1).
                let step = match params.options.get("pyramidstep") {
                    None => 1i32,
                    Some(v) => v
                        .parse::<i32>()
                        .ok()
                        .filter(|s| (0..=6).contains(s))
                        .ok_or_else(|| {
                            Error::InvalidData(format!(
                                "h265 encode: pyramidstep must be 0..=6, got {v:?}"
                            ))
                        })?,
                };
                let mut enc = pyramid::PyramidEncoder::new(coded_width, coded_height, qp, g)
                    .map_err(|e| Error::InvalidData(format!("h265 encode: {e}")))?
                    .with_layer_qp_step(step)
                    .with_amp(parse_flag(params, "amp")?)
                    .with_loop_filters(parse_lf(params)?)
                    .with_aq(parse_aq(params)?);
                if let Some(t) = tree {
                    enc = enc.with_tree(t);
                }
                if let Some(n) = refs {
                    enc = enc.with_refs(n);
                }
                enc = enc
                    .with_temporal_mvp(tmvp)
                    .with_adaptive_gop(adaptive_gop)
                    .with_ctu_rate_control(ctu_rc);
                if fps_declared {
                    enc = enc.with_frame_rate(fps.0, fps.1);
                }
                if bitrate.is_some() {
                    enc = enc.with_rate_control(&rc_cfg(params, qp));
                }
                enc = enc.with_hrd(hrd_on).with_cbr(cbr_on);
                if let Some((r, b)) = crop {
                    enc = enc.with_conformance_window(r, b);
                }
                if let Some(vs) = video_signal {
                    enc = enc.with_video_signal(vs);
                }
                enc = enc.with_parameter_set_ids(ids);
                let delay = i64::from(enc.reorder_delay());
                EncodeMode::Pyramid {
                    enc,
                    delay,
                    pts_by_display: Vec::new(),
                    decode_count: 0,
                }
            } else {
                let gop = match params.options.get("gop") {
                    None => 0usize,
                    Some(v) => v.parse::<usize>().map_err(|_| {
                        Error::InvalidData(format!(
                            "h265 encode: gop must be a non-negative integer, got {v:?}"
                        ))
                    })?,
                };
                let b_slices = parse_flag(params, "bslices")?;
                let mut enc = inter::LowDelayPEncoder::new(coded_width, coded_height, qp, gop)
                    .map_err(|e| Error::InvalidData(format!("h265 encode: {e}")))?
                    .with_b_slices(b_slices)
                    .with_amp(parse_flag(params, "amp")?)
                    .with_loop_filters(parse_lf(params)?)
                    .with_aq(parse_aq(params)?);
                if let Some(t) = tree {
                    enc = enc.with_tree(t);
                }
                if let Some(n) = refs {
                    enc = enc.with_refs(n);
                }
                enc = enc.with_temporal_mvp(tmvp).with_ctu_rate_control(ctu_rc);
                if fps_declared {
                    enc = enc.with_frame_rate(fps.0, fps.1);
                }
                if bitrate.is_some() {
                    enc = enc.with_rate_control(&rc_cfg(params, qp));
                }
                enc = enc.with_hrd(hrd_on).with_cbr(cbr_on);
                if let Some((r, b)) = crop {
                    enc = enc.with_conformance_window(r, b);
                }
                if let Some(vs) = video_signal {
                    enc = enc.with_video_signal(vs);
                }
                enc = enc.with_parameter_set_ids(ids);
                EncodeMode::Inter(enc)
            }
        }
        Some(other) => {
            return Err(Error::InvalidData(format!(
                "h265 encode: unknown mode {other:?} (expected \"pcm\", \"intra\" or \"inter\")"
            )))
        }
    };
    let mut output_params = params.clone();
    output_params.media_type = oxideav_core::MediaType::Video;
    output_params.pixel_format = Some(match params.pixel_format {
        Some(pf) if layout != pcm::PcmLayout::default() => pf,
        _ if full_range_input => PixelFormat::YuvJ420P,
        _ => PixelFormat::Yuv420P,
    });
    // Ordinary elementary output carries its parameter sets in band.
    output_params.extradata.clear();
    let mut encoder = H265Encoder {
        codec_id: params.codec_id.clone(),
        output_params,
        width,
        height,
        coded_width,
        coded_height,
        crop,
        still,
        video_signal,
        ids,
        layout,
        fmt,
        chroma_qp_offset,
        range_explicit,
        colour_explicit,
        mode,
        ready: VecDeque::new(),
        frame_index: 0,
        time_base: TimeBase::new(i64::from(fps.1), i64::from(fps.0)),
        threads: 1,
    };
    if global_headers {
        let units = match &encoder.mode {
            EncodeMode::Inter(enc) => enc.parameter_sets(),
            EncodeMode::Intra { lf, ctu_rc: false, .. } => intra::idr_parameter_sets(
                encoder.coded_width, encoder.coded_height, &encoder.intra_cfg(), lf
            ),
            _ => return Err(Error::InvalidData("h265 global headers require low-delay inter or intra mode without CTU rate feedback".into())),
        };
        encoder.output_params.extradata = nal::annexb(&units);
    }
    Ok(Box::new(encoder))
}

impl H265Encoder {
    fn intra_cfg(&self) -> intra::SpsCfg {
        let EncodeMode::Intra {
            tree,
            aq,
            timing,
            hrd,
            ..
        } = &self.mode
        else {
            unreachable!("intra configuration on a non-intra encoder")
        };
        intra::SpsCfg {
            cu_qp_delta: *aq > 0,
            timing: *timing,
            hrd: hrd.as_ref().map(|(signal, _)| *signal),
            min_cb_log2: if tree.is_some() { 3 } else { 4 },
            tree: *tree,
            threads: self.threads,
            conformance_window: self.crop,
            still: self.still,
            video_signal: self.video_signal,
            ids: self.ids,
            fmt: self.fmt,
            chroma_qp_offset: self.chroma_qp_offset,
            ..intra::SpsCfg::legacy(u32::from(!self.still))
        }
    }

    /// One `mode = "intra"` frame: the (ABR-elected) QP, the VBV / HRD
    /// re-encode loop and the HRD SEI / filler splicing around the
    /// intra coder — the 8-bit 4:2:0 planes through the historical
    /// entry, every other layout through the quadtree coder's wide
    /// entry.
    fn intra_frame(&mut self, planes: IntraPlanes<'_>) -> Result<Vec<u8>> {
        let (coded_width, coded_height) = (self.coded_width, self.coded_height);
        let mut cfg = self.intra_cfg();
        let EncodeMode::Intra {
            qp,
            tree,
            ctu_rc,
            lf,
            rc,
            aq,
            hrd,
            ..
        } = &mut self.mode
        else {
            unreachable!("intra_frame on an intra encoder")
        };
        let mut frame_qp = match rc {
            Some(rc) => rc.pick_qp(rate::FrameClass::Intra),
            None => *qp,
        };
        let budget = if *ctu_rc && tree.is_some() {
            rc.as_ref().and_then(|r| r.last_budget_bits())
        } else {
            None
        };
        cfg.cu_qp_delta |= budget.is_some();
        // The HRD SEI prefix: every frame is an IRAP access
        // unit, so each carries a §D.2.2 buffering period
        // beside its §D.2.3 pic timing (no output delay:
        // decode order == display order).
        let sei = hrd.as_mut().map(|(_, clock)| {
            let (delay, offset) = clock.begin_buffering_period();
            let payloads = [
                (
                    hrd::SEI_BUFFERING_PERIOD,
                    hrd::buffering_period_payload(delay, offset),
                ),
                (
                    hrd::SEI_PIC_TIMING,
                    hrd::pic_timing_payload(clock.au_cpb_removal_delay_minus1(), 0),
                ),
            ];
            let mut framed = vec![0, 0, 0, 1];
            framed.extend(hrd::sei_prefix_nal(&payloads));
            framed
        });
        let sei_bits = sei.as_ref().map_or(0, |s| s.len() as u64 * 8);
        let code = |frame_qp: i32| -> Result<Vec<u8>> {
            match planes {
                IntraPlanes::Narrow([y, cb, cr]) => intra::encode_idr_intra_au_full(
                    y,
                    cb,
                    cr,
                    coded_width,
                    coded_height,
                    frame_qp,
                    &cfg,
                    lf,
                    *aq,
                    budget,
                )
                .map(|a| a.au),
                IntraPlanes::Wide(p) => intra::encode_idr_intra_au_wide(
                    p,
                    coded_width,
                    coded_height,
                    frame_qp,
                    &cfg,
                    lf,
                    *aq,
                    budget,
                )
                .map(|a| a.au),
            }
            .map_err(|e| Error::InvalidData(format!("h265 encode: {e}")))
        };
        let mut au = code(frame_qp)?;
        // VBV (`bufsize`) / HRD constraint: re-encode at a
        // higher QP until the whole AU (SEI included) fits
        // the modelled decoder buffer and the Annex C
        // arrival window.
        let cbr = hrd.as_ref().is_some_and(|(signal, _)| signal.cbr);
        let cap = match (
            rc.as_ref().and_then(|r| r.vbv_frame_cap()),
            hrd.as_ref().map(|(_, clock)| clock.frame_cap()),
        ) {
            (Some(v), Some(h)) => Some(v.min(h)),
            (v, h) => v.or(h),
        }
        // CBR: reserve the filler quantum under the cap.
        .map(|c| if cbr { c.saturating_sub(56) } else { c });
        if let Some(cap) = cap {
            let ceiling = rc.as_ref().map_or(51, |r| r.max_qp());
            while au.len() as u64 * 8 + sei_bits > cap && frame_qp < ceiling {
                frame_qp = (frame_qp + 3).min(ceiling);
                au = code(frame_qp)?;
            }
        }
        if let Some(sei) = &sei {
            hrd::splice_sei_before_vcl(&mut au, sei);
        }
        if let Some((_, clock)) = &*hrd {
            // CBR underrun padding after the VCL NAL.
            let pad_bits = clock.cbr_filler_bits(au.len() as u64 * 8);
            if pad_bits > 0 {
                au.extend(hrd::filler_data_nal_framed((pad_bits as usize).div_ceil(8)));
            }
        }
        if let Some(rc) = rc {
            rc.update(rate::FrameClass::Intra, frame_qp, au.len() as u64 * 8);
        }
        if let Some((_, clock)) = hrd {
            clock.push_au(au.len() as u64 * 8);
        }
        Ok(au)
    }

    /// A per-frame colour-signal record refines the VUI
    /// `video_signal_type` block on the modes whose every access unit
    /// carries its own SPS (`pcm` / `intra`): its range unless the
    /// caller fixed the `range` option, its colour description unless
    /// the caller gave any code point (the inter GOP coders keep the
    /// stream-level description they were built with).
    fn refine_video_signal(&mut self, v: &oxideav_core::VideoFrame) {
        if !matches!(self.mode, EncodeMode::Pcm | EncodeMode::Intra { .. }) {
            return;
        }
        let Some(signal) = v.color_signal() else {
            return;
        };
        let mut vs = self.video_signal.unwrap_or_default();
        let mut touched = false;
        if !self.range_explicit {
            if let Some(full) = signal.range.full_range_flag() {
                vs.full_range = full;
                touched = true;
            }
        }
        if !self.colour_explicit {
            let any = !signal.primaries.is_unspecified()
                || !signal.transfer.is_unspecified()
                || !signal.matrix.is_unspecified();
            if any {
                vs.colour = Some((
                    signal.primaries.code_point(),
                    signal.transfer.code_point(),
                    signal.matrix.code_point(),
                ));
                touched = true;
            }
        }
        if touched {
            self.video_signal = Some(vs);
        }
    }

    /// Queue one keyframe packet for the frame.
    fn push_keyframe(&mut self, v: &oxideav_core::VideoFrame, au: Vec<u8>) {
        let mut pkt = Packet::new(0, self.time_base, au);
        pkt.pts = v.pts.or(Some(self.frame_index));
        pkt.dts = pkt.pts;
        pkt.flags.keyframe = true;
        self.frame_index += 1;
        self.ready.push_back(pkt);
    }

    /// Every layout other than 8-bit 4:2:0: the planes (one byte per
    /// sample at 8 bits, little-endian 16-bit otherwise; one plane for
    /// monochrome) are edge-padded to the coded size and written
    /// through [`pcm::encode_idr_pcm_au_wide`] (`mode = "pcm"`,
    /// lossless) or the quadtree intra coder (`mode = "intra"`).
    fn send_frame_wide(&mut self, v: &oxideav_core::VideoFrame) -> Result<()> {
        let layout = self.layout;
        let (sub_w, sub_h) = layout.sub_wh();
        let planes_needed = if layout.chroma_format_idc == 0 { 1 } else { 3 };
        let image = v.image_planes();
        if image.len() < planes_needed {
            return Err(Error::InvalidData(format!(
                "h265 encode: expected {planes_needed} planes for {:?}, got {}",
                self.output_params.pixel_format,
                image.len()
            )));
        }
        let wide = layout.bit_depth > 8;
        let bps = if wide { 2 } else { 1 };
        let pack = |idx: usize, w: usize, h: usize, cw: usize, ch: usize| -> Result<Vec<u16>> {
            let plane = &image[idx];
            if plane.stride < w * bps || plane.data.len() < plane.stride * (h - 1) + w * bps {
                return Err(Error::InvalidData(format!(
                    "h265 encode: plane {idx} too small (stride {}, len {})",
                    plane.stride,
                    plane.data.len()
                )));
            }
            let mut out = Vec::with_capacity(cw * ch);
            for row in 0..ch {
                let src_row = row.min(h - 1);
                let line = &plane.data[src_row * plane.stride..src_row * plane.stride + w * bps];
                if wide {
                    out.extend(
                        line.chunks_exact(2)
                            .map(|c| u16::from_le_bytes([c[0], c[1]])),
                    );
                } else {
                    out.extend(line.iter().map(|&b| u16::from(b)));
                }
                let last = out[out.len() - 1];
                out.resize(out.len() + (cw - w), last);
            }
            Ok(out)
        };
        let y = pack(
            0,
            self.width,
            self.height,
            self.coded_width,
            self.coded_height,
        )?;
        let (cb, cr) = if layout.chroma_format_idc == 0 {
            (Vec::new(), Vec::new())
        } else {
            let (cw, ch) = (self.width.div_ceil(sub_w), self.height.div_ceil(sub_h));
            (
                pack(
                    1,
                    cw,
                    ch,
                    self.coded_width / sub_w,
                    self.coded_height / sub_h,
                )?,
                pack(
                    2,
                    cw,
                    ch,
                    self.coded_width / sub_w,
                    self.coded_height / sub_h,
                )?,
            )
        };
        if matches!(self.mode, EncodeMode::Intra { .. }) {
            // The intra coder does not range-check sample values (an
            // out-of-range source sample would only skew the residual):
            // refuse them here, as the PCM writer does.
            let max = (1u32 << layout.bit_depth) - 1;
            for (name, plane) in [("y", &y), ("cb", &cb), ("cr", &cr)] {
                if plane.iter().any(|&s| u32::from(s) > max) {
                    return Err(Error::InvalidData(format!(
                        "h265 encode: {name} plane holds samples above {max} ({}-bit input)",
                        layout.bit_depth
                    )));
                }
            }
            let au = self.intra_frame(IntraPlanes::Wide([&y, &cb, &cr]))?;
            self.push_keyframe(v, au);
            return Ok(());
        }
        let au = pcm::encode_idr_pcm_au_wide(
            &y,
            &cb,
            &cr,
            self.coded_width,
            self.coded_height,
            pcm::PcmAuOptions {
                conformance_window: self.crop,
                still: self.still,
                video_signal: self.video_signal,
                ids: self.ids,
                layout,
                ..pcm::PcmAuOptions::default()
            },
        )
        .map_err(|e| Error::InvalidData(format!("h265 encode: {e}")))?;
        let mut pkt = Packet::new(0, self.time_base, au);
        pkt.pts = v.pts.or(Some(self.frame_index));
        pkt.dts = pkt.pts;
        pkt.flags.keyframe = true;
        self.frame_index += 1;
        self.ready.push_back(pkt);
        Ok(())
    }
}

impl Encoder for H265Encoder {
    fn codec_id(&self) -> &CodecId {
        &self.codec_id
    }

    fn output_params(&self) -> &CodecParameters {
        &self.output_params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let v = match frame {
            Frame::Video(v) => v,
            _ => return Err(Error::InvalidData("h265 encode: video frames only".into())),
        };
        self.refine_video_signal(v);
        if self.layout != pcm::PcmLayout::default() {
            return self.send_frame_wide(v);
        }
        let image = v.image_planes();
        if image.len() != 3 {
            return Err(Error::InvalidData(format!(
                "h265 encode: expected 3 planes (yuv420p), got {}",
                image.len()
            )));
        }
        // Repack each plane row-by-row (strides may exceed the width)
        // into the coded geometry, replicating the last column / row
        // into the padding a conformance window crops away again.
        let pack = |idx: usize, w: usize, h: usize, cw: usize, ch: usize| -> Result<Vec<u8>> {
            let plane = &image[idx];
            if plane.stride < w || plane.data.len() < plane.stride * (h - 1) + w {
                return Err(Error::InvalidData(format!(
                    "h265 encode: plane {idx} too small (stride {}, len {})",
                    plane.stride,
                    plane.data.len()
                )));
            }
            let mut out = Vec::with_capacity(cw * ch);
            for row in 0..ch {
                let src_row = row.min(h - 1);
                let line = &plane.data[src_row * plane.stride..src_row * plane.stride + w];
                out.extend_from_slice(line);
                out.resize(out.len() + (cw - w), line[w - 1]);
            }
            Ok(out)
        };
        let (cw, ch) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let y = pack(
            0,
            self.width,
            self.height,
            self.coded_width,
            self.coded_height,
        )?;
        let cb = pack(1, cw, ch, self.coded_width / 2, self.coded_height / 2)?;
        let cr = pack(2, cw, ch, self.coded_width / 2, self.coded_height / 2)?;
        if matches!(self.mode, EncodeMode::Intra { .. }) {
            let au = self.intra_frame(IntraPlanes::Narrow([&y, &cb, &cr]))?;
            self.push_keyframe(v, au);
            return Ok(());
        }

        let (au, keyframe) = match &mut self.mode {
            EncodeMode::Pcm => (
                pcm::encode_idr_pcm_au_opts(
                    &y,
                    &cb,
                    &cr,
                    self.coded_width,
                    self.coded_height,
                    pcm::PcmAuOptions {
                        conformance_window: self.crop,
                        still: self.still,
                        video_signal: self.video_signal,
                        ids: self.ids,
                        ..pcm::PcmAuOptions::default()
                    },
                )
                .map_err(|e| Error::InvalidData(format!("h265 encode: {e}")))?,
                true,
            ),
            EncodeMode::Intra { .. } => unreachable!("intra frames take intra_frame"),
            EncodeMode::Inter(enc) => {
                let f = enc
                    .encode_frame(&inter::YuvFrame {
                        y: &y,
                        cb: &cb,
                        cr: &cr,
                    })
                    .map_err(|e| Error::InvalidData(format!("h265 encode: {e}")))?;
                (f.au, f.keyframe)
            }
            EncodeMode::Pyramid {
                enc,
                delay,
                pts_by_display,
                decode_count,
            } => {
                pts_by_display.push(v.pts);
                let aus = enc
                    .encode_frame(&inter::YuvFrame {
                        y: &y,
                        cb: &cb,
                        cr: &cr,
                    })
                    .map_err(|e| Error::InvalidData(format!("h265 encode: {e}")))?;
                self.frame_index += 1;
                let (delay, decode_count) = (*delay, decode_count);
                let time_base = self.time_base;
                let mut packets =
                    Self::pyramid_packets(aus, pts_by_display, delay, decode_count, time_base);
                for pkt in packets.drain(..) {
                    self.ready.push_back(pkt);
                }
                return Ok(());
            }
        };
        let mut pkt = Packet::new(0, self.time_base, au);
        pkt.pts = v.pts.or(Some(self.frame_index));
        pkt.dts = pkt.pts;
        pkt.flags.keyframe = keyframe;
        self.frame_index += 1;
        self.ready.push_back(pkt);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        self.ready.pop_front().ok_or(Error::NeedMore)
    }

    fn set_execution_context(&mut self, ctx: &ExecutionContext) {
        self.threads = ctx.threads.max(1);
        match &mut self.mode {
            EncodeMode::Inter(enc) => enc.set_threads(self.threads),
            EncodeMode::Pyramid { enc, .. } => enc.set_threads(self.threads),
            EncodeMode::Pcm | EncodeMode::Intra { .. } => {}
        }
    }

    fn flush(&mut self) -> Result<()> {
        // Only the pyramid mode buffers: emit its low-delay tail.
        if let EncodeMode::Pyramid {
            enc,
            delay,
            pts_by_display,
            decode_count,
        } = &mut self.mode
        {
            let aus = enc.flush();
            let (delay, decode_count) = (*delay, decode_count);
            let time_base = self.time_base;
            let mut packets =
                Self::pyramid_packets(aus, pts_by_display, delay, decode_count, time_base);
            for pkt in packets.drain(..) {
                self.ready.push_back(pkt);
            }
        }
        Ok(())
    }
}

impl H265Encoder {
    /// Turn a burst of decode-ordered pyramid access units into
    /// packets: pts = the pushed frame's pts (default: its display
    /// index), dts = the decode counter minus the reorder delay (a
    /// dts never after its pts on the dyadic schedule).
    fn pyramid_packets(
        aus: Vec<pyramid::PyramidAu>,
        pts_by_display: &[Option<i64>],
        delay: i64,
        decode_count: &mut i64,
        time_base: TimeBase,
    ) -> Vec<Packet> {
        aus.into_iter()
            .map(|au| {
                let mut pkt = Packet::new(0, time_base, au.au);
                pkt.pts = Some(
                    pts_by_display
                        .get(au.display_order)
                        .copied()
                        .flatten()
                        .unwrap_or(au.display_order as i64),
                );
                pkt.dts = Some(*decode_count - delay);
                *decode_count += 1;
                pkt.flags.keyframe = au.keyframe;
                pkt
            })
            .collect()
    }
}
