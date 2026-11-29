//! Opt-in qualification of Rust picture decoders, independent of registry selection.
//! Emit one hash per tightly packed fixed-size picture, in presentation order.
use std::io::Write;
use std::path::Path;
use wedeo::PixelLayout;

use oxideav_core as ox;
use sha2::{Digest, Sha256};
use wedeo::core::traits::DemuxItem;
use wedeo::{CodecId, Error, ErrorPolicy, FileSource, RecvStatus, Registry, Result, StreamParams};

const USAGE: &str = "Usage: wedeo codec-trial [--raw] <pixel-format> <file>\nPrints one SHA-256 and decoder PTS per picture, then EOS and frame count. --raw writes only the native plane bytes to stdout.";

fn invalid(detail: impl ToString) -> Error {
    Error::invalid_data("codec-trial", detail.to_string())
}

pub(crate) fn run(reg: &Registry, args: &[String]) -> Result<()> {
    if matches!(args, [arg] if arg == "--help" || arg == "-h") {
        println!("{USAGE}");
        return Ok(());
    }
    let (raw, args) = match args.split_first() {
        Some((flag, rest)) if flag == "--raw" => (true, rest),
        _ => (false, args),
    };
    let [layout, path] = args else {
        return Err(Error::invalid_argument("codec-trial", USAGE));
    };
    let (wl, ol) = match layout.as_str() {
        "yuv420p" => (PixelLayout::YUV420P, ox::PixelFormat::Yuv420P),
        "yuv420p10le" => (PixelLayout::YUV420P10LE, ox::PixelFormat::Yuv420P10Le),
        "yuv422p10le" => (PixelLayout::YUV422P10LE, ox::PixelFormat::Yuv422P10Le),
        "yuv444p12le" => (PixelLayout::YUV444P12LE, ox::PixelFormat::Yuv444P12Le),
        "yuva444p12le" => (PixelLayout::YUVA444P12LE, ox::PixelFormat::Yuva444P12Le),
        _ => return Err(Error::invalid_argument("codec-trial", USAGE)),
    };
    let mut demux = wedeo::open_demuxer(
        reg,
        Box::new(FileSource::open(path)?),
        Path::new(path).extension().and_then(|e| e.to_str()),
        ErrorPolicy::Strict,
    )?;
    let track = demux
        .header()
        .tracks
        .iter()
        .find(|t| matches!(t.params, StreamParams::Video(_)))
        .ok_or_else(|| invalid("no video track"))?
        .clone();
    let StreamParams::Video(video) = &track.params else {
        unreachable!()
    };
    let (w, h) = (video.width as usize, video.height as usize);
    if w == 0 || h == 0 || u64::from(video.width) * u64::from(video.height) > 32 * 1024 * 1024 {
        return Err(invalid(
            "trial requires declared fixed geometry up to 32 megapixels",
        ));
    }
    let mut params = ox::CodecParameters::video(ox::CodecId::new(track.codec_id.name()));
    params.width = Some(video.width);
    params.height = Some(video.height);
    params.extradata.clone_from(&video.extradata);
    params.limits.max_pixels_per_frame = 32 * 1024 * 1024;
    let mut decoder = match track.codec_id {
        CodecId::Prores => {
            params.pixel_format = Some(ol);
            oxideav_prores::decoder::make_decoder(&params)
        }
        CodecId::Mpeg4 => oxideav_mpeg4video::decoder::make_decoder(&params),
        CodecId::Mpeg1video | CodecId::Mpeg2video => oxideav_mpeg12video::make_decoder(&params),
        CodecId::Vp8 => oxideav_vp8::decoder::make_decoder(&params),
        CodecId::Vp9 => oxideav_vp9::make_decoder(&params),
        CodecId::Hevc => oxideav_h265::make_decoder(&params),
        _ => {
            return Err(invalid(
                "trial supports MPEG-1/2/4, VP8, VP9, HEVC and ProRes",
            ));
        }
    }
    .map_err(invalid)?;
    // MOV stores timestamps in media time. Apply the track's presentation edit
    // just as the FFprobe packet reporter does. Complex edit sequences need a timeline.
    let shift = track.single_media_edit().map_or(0, |(delay, edit)| {
        delay.saturating_sub(edit.media_time.raw())
    });
    if !track.edit_list.is_empty() && track.single_media_edit().is_none() {
        return Err(invalid("trial does not support complex edit lists"));
    }
    if !raw {
        println!("TIME_BASE {}/{}", track.time_base.num, track.time_base.den);
    }
    let mut count = 0u64;
    loop {
        let eof = match DemuxItem::next_packet(&mut *demux)? {
            RecvStatus::Ready(p) => {
                if p.track_id != track.id {
                    continue;
                }
                let base =
                    ox::TimeBase::new(i64::from(p.time_base.num), i64::from(p.time_base.den));
                if track.time_base != p.time_base {
                    return Err(invalid("trial requires a stable packet clock"));
                }
                let mut packet = ox::Packet::new(p.track_id.0, base, p.data.data().to_vec());
                packet.pts = (!p.pts.is_none()).then(|| p.pts.raw().saturating_add(shift));
                packet.dts = (!p.dts.is_none()).then(|| p.dts.raw().saturating_add(shift));
                packet.duration = Some(p.duration);
                packet.flags.keyframe = p.flags.contains(wedeo::PacketFlags::KEY);
                decoder.send_packet(&packet).map_err(invalid)?;
                false
            }
            RecvStatus::NeedMore => continue,
            RecvStatus::Eof => {
                decoder.flush().map_err(invalid)?;
                true
            }
        };
        loop {
            match decoder.receive_frame() {
                Ok(ox::Frame::Video(pic)) => {
                    let planes = pic.image_planes();
                    if planes.len() != wl.plane_count() {
                        return Err(invalid("unexpected plane count"));
                    }
                    let mut hash = Sha256::new();
                    for (idx, plane) in planes.iter().enumerate() {
                        let (width, height) = wl
                            .plane_dims(video.width, video.height, idx)
                            .ok_or_else(|| invalid("invalid plane index"))?;
                        let (stride, rows) = if track.codec_id == CodecId::Mpeg4 {
                            wl.plane_dims(
                                video.width.next_multiple_of(16),
                                video.height.next_multiple_of(16),
                                idx,
                            )
                            .ok_or_else(|| invalid("invalid padded MPEG-4 geometry"))?
                        } else {
                            (width, height)
                        };
                        if plane.stride != stride || plane.data.len() != rows * stride {
                            return Err(invalid("plane size differs from the fixed trial layout"));
                        }
                        let mut output = std::io::stdout().lock();
                        for row in plane.data.chunks_exact(stride).take(height) {
                            if raw {
                                output.write_all(&row[..width]).map_err(invalid)?;
                            } else {
                                hash.update(&row[..width]);
                            }
                        }
                    }
                    if !raw {
                        println!(
                            "{:x} {}",
                            hash.finalize(),
                            pic.pts.map_or_else(|| "N/A".into(), |n| n.to_string())
                        );
                    }
                    count += 1;
                }
                Ok(_) => return Err(invalid("unexpected media kind")),
                Err(ox::Error::NeedMore) if !eof => break,
                Err(ox::Error::Eof) if eof && count > 0 => {
                    if !raw {
                        println!("EOS {count}");
                    }
                    return Ok(());
                }
                Err(e) => return Err(invalid(e)),
            }
        }
    }
}
