use super::{InspectReport, JsonValue, ProbeClock, file_size, seconds};

pub(super) fn matrix_data(m: [i32; 9]) -> JsonValue {
    use std::fmt::Write;
    let mut text = String::from("\n");
    for (i, row) in m.as_chunks::<3>().0.iter().enumerate() {
        writeln!(text, "{i:08}: {:12}{:12}{:12}", row[0], row[1], row[2])
            .expect("writing to String");
    }
    let rotation = -(f64::from(m[1]).atan2(f64::from(m[0])).to_degrees().round() as i64);
    JsonValue::Arr(vec![JsonValue::obj(vec![
        ("side_data_type", JsonValue::Str("Display Matrix".into())),
        ("displaymatrix", JsonValue::Str(text)),
        ("rotation", JsonValue::Int(rotation)),
    ])])
}
pub(super) fn metadata_json(
    rep: &InspectReport,
    show_streams: bool,
    show_format: bool,
    show_chapters: bool,
    selected: &[bool],
    clocks: &[ProbeClock],
    counts: Option<&[u64]>,
) -> JsonValue {
    let mut root = Vec::new();

    if show_streams {
        let mut streams = Vec::new();
        for (index, t) in rep.tracks.iter().enumerate() {
            if !selected[index] {
                continue;
            }
            let clock = &clocks[index];
            let mut obj = vec![
                ("index".into(), JsonValue::Int(index as i64)),
                (
                    "codec_name".into(),
                    JsonValue::Str(if rep.format_name == "loas" {
                        "aac_latm".into()
                    } else {
                        t.codec.clone()
                    }),
                ),
                ("codec_type".into(), JsonValue::Str(t.media_type.clone())),
                ("time_base".into(), JsonValue::Str(clock.output.to_string())),
            ];
            if let Some(matrix) = clock.display_matrix {
                obj.push(("side_data_list".into(), matrix_data(matrix)));
            }
            if let Some(id) = clock.container_id {
                obj.push(("id".into(), JsonValue::Str(format!("0x{id:x}"))));
            }
            if rep.format_name == "mpeg" {
                obj.push(("id".into(), JsonValue::Str(format!("0x{:x}", t.id))));
            }
            if let Some(tag) = clock.ts_type {
                obj.push(("id".into(), JsonValue::Str(format!("0x{:x}", t.id))));
                obj.push(("codec_tag".into(), JsonValue::Str(format!("0x{tag:04x}"))));
            }
            if let Some(w) = t.width {
                obj.push(("width".into(), JsonValue::Int(i64::from(w))));
            }
            if let Some(h) = t.height {
                obj.push(("height".into(), JsonValue::Int(i64::from(h))));
            }
            if let Some(ref pix) = t.pixel_layout {
                let name = if t.codec == "mjpeg"
                    && t.color_range.as_deref() == Some("full")
                    && matches!(pix.as_str(), "yuv420p" | "yuv422p" | "yuv444p")
                {
                    pix.replacen("yuv", "yuvj", 1)
                } else {
                    pix.clone()
                };
                obj.push(("pix_fmt".into(), JsonValue::Str(name)));
            }
            let tag = clock.fourcc.or_else(|| {
                (t.codec == "rawvideo").then(|| {
                    t.pixel_layout
                        .as_ref()
                        .and_then(|p| crate::ops::parse_pixel_layout(p))
                        .and_then(|l| l.raw_fourcc())
                        .unwrap_or_default()
                })
            });
            if let Some(tag) = tag {
                let label = tag
                    .iter()
                    .map(|&b| {
                        if b.is_ascii_graphic() {
                            char::from(b).to_string()
                        } else {
                            format!("[{b}]")
                        }
                    })
                    .collect::<String>();
                obj.push(("codec_tag_string".into(), JsonValue::Str(label)));
                obj.push((
                    "codec_tag".into(),
                    JsonValue::Str(format!("0x{:04x}", u32::from_le_bytes(tag))),
                ));
            }
            if rep.format_name == "hevc" {
                let fallback = clock.output.invert().to_string();
                obj.push((
                    "r_frame_rate".into(),
                    JsonValue::Str(t.avg_frame_rate.clone().unwrap_or(fallback)),
                ));
                obj.push(("avg_frame_rate".into(), JsonValue::Str("25/1".into())));
            } else if let Some(ref fps) = t.avg_frame_rate {
                if rep.format_name != "gif" {
                    obj.push((
                        "r_frame_rate".into(),
                        JsonValue::Str(
                            clock.ps_rate.map_or_else(|| fps.clone(), |r| r.to_string()),
                        ),
                    ));
                }
                obj.push((
                    "avg_frame_rate".into(),
                    JsonValue::Str(if rep.format_name == "rawvideo" {
                        "0/0".into()
                    } else {
                        fps.clone()
                    }),
                ));
            }
            if rep.format_name == "gif"
                && t.avg_frame_rate.is_none()
                && let Some(count) = t.nb_frames
            {
                // The GIF demuxer counts delays in graphics control extensions.
                // A file with no extensions can still present pictures every 10 cs.
                obj.push((
                    "avg_frame_rate".into(),
                    JsonValue::Str(if count > 1 { "1/0" } else { "0/0" }.into()),
                ));
            }
            if rep.format_name == "avi" && t.media_type == "audio" {
                obj.push(("r_frame_rate".into(), JsonValue::Str("0/0".into())));
                obj.push(("avg_frame_rate".into(), JsonValue::Str("0/0".into())));
            }
            if rep.format_name == "avi"
                && let Some(sar) = &t.sar
            {
                obj.push((
                    "sample_aspect_ratio".into(),
                    JsonValue::Str(sar.replace('/', ":")),
                ));
            }
            if let Some(sr) = t.sample_rate {
                obj.push(("sample_rate".into(), JsonValue::Str(sr.to_string())));
            }
            if let Some(ch) = t.channels {
                obj.push(("channels".into(), JsonValue::Int(i64::from(ch))));
            }
            if t.channel_layout_declared
                && let Some(ref layout) = t.channel_layout
            {
                let display = if wedeo::ChannelLayout::parse(layout)
                    .is_some_and(|l| l.standard_name().is_some())
                {
                    layout.clone()
                } else {
                    format!("{} channels ({layout})", t.channels.unwrap_or(0))
                };
                obj.push(("channel_layout".into(), JsonValue::Str(display)));
            }
            if let Some(ref sf) = t.sample_format {
                let reported = if t.bits_per_raw_sample.is_some_and(|n| n <= 16) {
                    "s16"
                } else {
                    sf.as_str()
                };
                obj.push(("sample_fmt".into(), JsonValue::Str(reported.into())));
            }
            if let Some(bits) = t.bits_per_raw_sample {
                obj.push((
                    "bits_per_raw_sample".into(),
                    JsonValue::Str(bits.to_string()),
                ));
            }
            if let Some(pts) = t.start_pts.or_else(|| {
                matches!(rep.format_name.as_str(), "ogg" | "aiff" | "flac").then_some(0)
            }) {
                obj.push(("start_pts".into(), JsonValue::Int(pts)));
                obj.push(("start_time".into(), seconds(pts, clock.output)));
            }
            if let Some(ticks) = clock
                .duration
                .or_else(|| (rep.format_name == "gif" && t.nb_frames.is_some()).then_some(0))
            {
                obj.push(("duration_ts".into(), JsonValue::Int(ticks)));
                obj.push(("duration".into(), seconds(ticks, clock.output)));
            }
            if let Some(rate) = t.bit_rate {
                obj.push(("bit_rate".into(), JsonValue::Str(rate.to_string())));
            }
            if let Some(frames) = t.nb_frames.filter(|&n| n > 0) {
                obj.push(("nb_frames".into(), JsonValue::Str(frames.to_string())));
            }
            if let Some(n) = counts.map(|c| c[index]).filter(|&n| n > 0) {
                obj.push(("nb_read_packets".into(), JsonValue::Str(n.to_string())));
            }
            let mut tags = Vec::new();
            if let Some(ref lang) = t.language {
                tags.push(("language".into(), JsonValue::Str(lang.clone())));
            }
            for (k, v) in &t.metadata {
                tags.push((k.clone(), JsonValue::Str(v.clone())));
            }
            if !tags.is_empty() {
                obj.push(("tags".into(), JsonValue::Obj(tags)));
            }
            streams.push(JsonValue::Obj(obj));
        }
        root.push(("streams".into(), JsonValue::Arr(streams)));
    }

    if show_chapters {
        let chaps = rep
            .chapters
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                JsonValue::Obj(vec![
                    ("id".into(), JsonValue::Int(idx as i64)),
                    (
                        "start_time".into(),
                        JsonValue::Str(format!("{:.6}", c.start_sec.unwrap_or(0.0))),
                    ),
                    (
                        "end_time".into(),
                        JsonValue::Str(format!("{:.6}", c.end_sec.unwrap_or(0.0))),
                    ),
                    (
                        "tags".into(),
                        JsonValue::Obj(vec![(
                            "title".into(),
                            JsonValue::Str(c.title.clone().unwrap_or_default()),
                        )]),
                    ),
                ])
            })
            .collect();
        root.push(("chapters".into(), JsonValue::Arr(chaps)));
    }

    if show_format {
        let size_bytes = file_size(&rep.input);
        let fmt_name = match rep.format_name.as_str() {
            "mp4" => "mov,mp4,m4a,3gp,3g2,mj2",
            "matroska" => "matroska,webm",
            other => other,
        };
        let mut fmt_obj = vec![
            ("filename".into(), JsonValue::Str(rep.input.clone())),
            ("nb_streams".into(), JsonValue::Int(rep.tracks.len() as i64)),
            ("format_name".into(), JsonValue::Str(fmt_name.to_string())),
        ];
        if let Some(size) = size_bytes {
            fmt_obj.push(("size".into(), JsonValue::Str(size.to_string())));
        }
        if let Some(t) = rep.start_sec {
            fmt_obj.push(("start_time".into(), JsonValue::Str(format!("{t:.6}"))));
        }
        if let Some(d) = rep.duration_sec {
            fmt_obj.push(("duration".into(), JsonValue::Str(format!("{d:.6}"))));
        }
        if rep.format_name == "rawvideo"
            && let Some(size) = file_size(&rep.input)
            && let Some(duration) = rep.duration_sec
        {
            let us = (duration * 1_000_000.).round() as u64;
            if us > 0 {
                fmt_obj.push((
                    "bit_rate".into(),
                    JsonValue::Str((u128::from(size) * 8_000_000 / u128::from(us)).to_string()),
                ));
            }
        }
        if !rep.metadata.is_empty() {
            let tags = rep
                .metadata
                .iter()
                .map(|(k, v)| (k.clone(), JsonValue::Str(v.clone())))
                .collect();
            fmt_obj.push(("tags".into(), JsonValue::Obj(tags)));
        }
        root.push(("format".into(), JsonValue::Obj(fmt_obj)));
    }

    JsonValue::Obj(root)
}
