use super::{JsonValue, seconds};
use sha2::{Digest, Sha224, Sha256, Sha384, Sha512};
use wedeo::core::*;
use wedeo::formats::wav::raw_pcm::RawPcm;

pub(super) struct ProbeClock {
    pub(super) display_matrix: Option<[i32; 9]>,
    pub(super) container_id: Option<u32>,
    pub(super) fourcc: Option<[u8; 4]>,
    pub(super) output: Rational,
    pub(super) ps_rate: Option<Rational>,
    pub(super) duration: Option<i64>,
    shift: i64,
    media_start: i64,
    cursor: i64,
    pub(super) raw: bool,
    matroska: bool,
    pub(super) ts_type: Option<u32>,
    reordered_pts: Vec<Option<i64>>,
    vorbis_comments: bool,
    matroska_vorbis: Option<wedeo::syntax::vorbis::PacketClock>,
    first: bool,
}

impl ProbeClock {
    pub(super) fn new(
        format: &str,
        t: &TrackDescriptor,
        raw_clock_rate: Option<u32>,
        size: Option<u64>,
    ) -> Self {
        let raw = RawPcm::named(format).is_some();
        let output = if raw && let Some(rate) = raw_clock_rate {
            Rational::new(1, rate as i32)
        } else if matches!(format, "aac" | "loas") {
            wedeo::syntax::aac::ELEMENTARY_TIME_BASE
        } else {
            t.time_base
        };
        let edit = t.single_media_edit();
        let media_start = edit.map_or(0, |(_, e)| e.media_time.raw());
        let delay = edit.map_or(0, |(d, _)| d);
        let duration = if raw {
            size.filter(|&n| n > 0).and_then(|n| {
                let a = t.params.audio()?;
                Some(rescale(
                    n.try_into().ok()?,
                    i64::from(output.den),
                    i64::from(a.block_align) * i64::from(a.sample_rate),
                ))
            })
        } else if t.indexed_gapless().is_some() {
            Some(t.duration)
        } else if let Some((d, e)) = edit {
            Some(t.duration.min(d.saturating_add(e.duration)))
        } else if format == "matroska"
            || (format == "avi" && t.params.audio().is_some())
            || t.duration <= 0
        {
            None
        } else {
            Some(t.duration)
        };
        let reorder = if format == "matroska" && t.codec_id == CodecId::H264 {
            t.params
                .video()
                .map_or(0, |v| wedeo::syntax::h264::avcc_reorder_delay(&v.extradata))
        } else {
            0
        };
        Self {
            display_matrix: t.params.video().and_then(|v| v.display_matrix),
            container_id: t.container_id,
            fourcc: matches!(format, "avi" | "mp4").then(|| {
                if format == "mp4" || t.params.video().is_some() {
                    t.codec_tag.to_be_bytes()
                } else {
                    t.codec_tag.to_le_bytes()
                }
            }),
            output,
            ps_rate: if format == "mpeg" {
                wedeo::formats::ts::program::probe_rate(t)
            } else {
                None
            },
            duration,
            shift: delay.saturating_sub(media_start),
            // The MOV reader supplies Layer II/III skip side data itself.
            // An empty initialization segment does not trigger mov_fix_index.
            media_start: if format == "mp4"
                && (matches!(t.codec_id, CodecId::Mp2 | CodecId::Mp3)
                    || t.codec_id != CodecId::Aac
                        && t.nb_frames.is_none()
                        && t.indexed_gapless().is_none())
            {
                0
            } else {
                media_start
            },
            cursor: 0,
            raw,
            first: true,
            matroska: format == "matroska",
            ts_type: (format == "mpegts").then_some(t.codec_tag),
            reordered_pts: vec![None; reorder],
            matroska_vorbis: if format == "matroska" && t.codec_id == CodecId::Vorbis {
                t.params
                    .audio()
                    .and_then(|a| wedeo::syntax::vorbis::Headers::parse(&a.extradata).ok())
                    .and_then(|h| wedeo::syntax::vorbis::PacketClock::new(&h).ok())
            } else {
                None
            },
            vorbis_comments: format == "ogg" && t.codec_id == CodecId::Vorbis,
        }
    }

    pub(super) fn packet(
        &mut self,
        pkt: &Packet,
        t: &TrackDescriptor,
        index: usize,
        hash: Option<&str>,
        data: bool,
    ) -> JsonValue {
        let mut pts = pkt
            .pts
            .get()
            .map(|ts| rescale_q(ts, pkt.time_base, self.output).saturating_add(self.shift));
        let mut dts = pkt
            .dts
            .get()
            .map(|ts| rescale_q(ts, pkt.time_base, self.output).saturating_add(self.shift));
        let mut duration = rescale_q_rnd(
            pkt.duration,
            pkt.time_base,
            self.output,
            Rounding::Down,
            false,
        );
        let mut bytes = pkt.data.data();
        let mut pos = pkt.pos;
        let mut flags = pkt.flags;
        let (mut skip, mut discard) = (0, 0);
        for side in &pkt.side_data {
            match side {
                SideData::SampleTrim {
                    skip_start,
                    skip_end,
                } => {
                    skip = skip.max(*skip_start);
                    discard = discard.max(*skip_end);
                }
                SideData::OriginalLoasFrame { wire, .. } => bytes = wire.data(),
                SideData::OriginalAdtsFrame(original) if self.ts_type.is_some() => {
                    bytes = original.data()
                }
                SideData::OriginalAdtsFrame(original) => {
                    // libavformat's raw AAC parser reports one core frame
                    // per ADTS packet, including packets with several RDBs.
                    duration =
                        rescale_q_rnd(1024, pkt.time_base, self.output, Rounding::Down, false);
                    bytes = original.data();
                    let blocks = (bytes[6] & 3) + 1;
                    let footers = if bytes[1] & 1 == 0 && blocks > 1 {
                        2 * usize::from(blocks)
                    } else {
                        0
                    };
                    let prefix = bytes
                        .len()
                        .saturating_sub(pkt.len())
                        .saturating_sub(footers);
                    pos = pos.and_then(|p| p.checked_sub(prefix as u64));
                    pts = Some(self.cursor);
                    dts = pts;
                    self.cursor = self.cursor.saturating_add(duration);
                }
                _ => {}
            }
        }
        if self.raw {
            // pcm_read_packet clears CORRUPT even for an incomplete last block.
            flags.remove(PacketFlags::CORRUPT);
            pts = (pkt.duration > 0).then_some(self.cursor);
            dts = pts;
            if pkt.duration > 0 {
                // demux.c uses av_add_stable starting at RELATIVE_TS_BASE.
                let base = i64::MAX - (1_i64 << 48);
                let step = Rational::new(pkt.duration as i32, pkt.time_base.den);
                let current = base.saturating_add(self.cursor);
                if i64::from(step.num) * i64::from(self.output.den) >= i64::from(step.den) {
                    let old = rescale_q(current, self.output, step);
                    self.cursor = rescale_q(old.saturating_add(1), step, self.output)
                        .saturating_sub(rescale_q(old, step, self.output))
                        .saturating_add(self.cursor);
                }
            }
        }
        if self.media_start > 0 {
            // mov_fix_index accumulates skip_samples in edit-list track ticks.
            if self.first
                && skip == 0
                && t.params.audio().is_some()
                && t.codec_id != CodecId::Vorbis
            {
                skip = self
                    .media_start
                    .saturating_sub(pkt.pts.get().unwrap_or(0))
                    .clamp(0, i64::from(u32::MAX)) as u32;
            }
        }
        if self.matroska
            && duration == 0
            && t.codec_id == CodecId::Aac
            && let Some(a) = t.params.audio()
        {
            duration = rescale_q_rnd(
                i64::from(a.frame_size),
                Rational::new(1, a.sample_rate as i32),
                self.output,
                Rounding::Down,
                false,
            );
        }
        if !self.reordered_pts.is_empty() {
            dts = crate::input_clock::reordered_dts(&mut self.reordered_pts, pts);
        }
        // Vorbis block duration depends on the preceding packet, even when
        // an integral container duration happened to be supplied for that packet.
        if let Some(clock) = &mut self.matroska_vorbis
            && let Ok(n) = clock.duration(pkt.data.data())
            && duration == 0
            && let Some(a) = t.params.audio()
        {
            duration = rescale_q_rnd(
                n,
                Rational::new(1, a.sample_rate as i32),
                self.output,
                Rounding::Down,
                false,
            );
        }
        if self.first
            && self.matroska
            && t.codec_id == CodecId::Vorbis
            && let Some(audio) = t.params.audio()
        {
            skip = skip.max(audio.initial_padding);
        }
        let replacement = pkt.side_data.iter().find_map(|sd| match sd {
            SideData::OggLink { header, .. } => header.tracks.first(),
            _ => None,
        });
        let tags = replacement
            .map(|t| &t.metadata)
            .or_else(|| (self.first && self.vorbis_comments).then_some(&t.metadata));
        self.first = false;
        let mut fields = vec![
            (
                "codec_type",
                JsonValue::Str(t.params.media_type().to_string()),
            ),
            ("stream_index", JsonValue::Int(index as i64)),
        ];
        for (k, kt, ts) in [
            ("pts", "pts_time", pts),
            ("dts", "dts_time", dts),
            (
                "duration",
                "duration_time",
                (duration != 0).then_some(duration),
            ),
        ] {
            fields.push((k, ts.map_or(JsonValue::Null, JsonValue::Int)));
            fields.push((kt, ts.map_or(JsonValue::Null, |n| seconds(n, self.output))));
        }
        fields.push(("size", JsonValue::Str(bytes.len().to_string())));
        fields.push((
            "pos",
            pos.map_or(JsonValue::Null, |n| JsonValue::Str(n.to_string())),
        ));
        fields.push((
            "flags",
            JsonValue::Str(
                [
                    (PacketFlags::KEY, 'K'),
                    (PacketFlags::DISCARD, 'D'),
                    (PacketFlags::CORRUPT, 'C'),
                ]
                .into_iter()
                .map(|(f, c)| if flags.contains(f) { c } else { '_' })
                .collect(),
            ),
        ));
        if data {
            fields.push(("data", JsonValue::Str(hex_dump(bytes))));
        }
        if let Some(hash) = hash {
            let digest = match hash {
                "SHA224" => format!("{:x}", Sha224::digest(bytes)),
                "SHA384" => format!("{:x}", Sha384::digest(bytes)),
                "SHA512" => format!("{:x}", Sha512::digest(bytes)),
                _ => format!("{:x}", Sha256::digest(bytes)),
            };
            fields.push(("data_hash", JsonValue::Str(format!("{hash}:{digest}"))));
        }
        let mut side_data = Vec::new();
        if let Some(id) = pkt.side_data.iter().find_map(|s| match s {
            SideData::MpegTsStreamId(id) if self.ts_type.is_some() => Some(*id),
            _ => None,
        }) {
            side_data.push(JsonValue::obj(vec![
                ("side_data_type", JsonValue::Str("MPEGTS Stream ID".into())),
                ("id", JsonValue::Int(id.into())),
            ]));
        }
        if skip != 0 || discard != 0 {
            let side = JsonValue::obj(vec![
                ("side_data_type", JsonValue::Str("Skip Samples".into())),
                ("skip_samples", JsonValue::Int(skip.into())),
                ("discard_padding", JsonValue::Int(discard.into())),
                ("skip_reason", JsonValue::Int(0)),
                ("discard_reason", JsonValue::Int(0)),
            ]);
            side_data.push(side);
        }
        if let Some(tags) = tags {
            fields.push((
                "tags",
                JsonValue::Obj(
                    tags.iter()
                        .map(|(k, v)| (k.into(), JsonValue::Str(v.into())))
                        .collect(),
                ),
            ));
            side_data.push(JsonValue::obj(vec![(
                "side_data_type",
                JsonValue::Str("Strings Metadata".into()),
            )]));
        }
        if replacement.is_some() && t.codec_id == CodecId::Vorbis {
            side_data.push(JsonValue::obj(vec![(
                "side_data_type",
                JsonValue::Str("New Extradata".into()),
            )]));
        }
        if !side_data.is_empty() {
            fields.push(("side_data_list", JsonValue::Arr(side_data)));
        }
        JsonValue::obj(fields)
    }
}

fn hex_dump(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut output = String::from("\n");
    for (n, row) in bytes.chunks(16).enumerate() {
        write!(output, "{:08x}: ", n * 16).unwrap();
        for i in 0..16 {
            if let Some(v) = row.get(i) {
                write!(output, "{v:02x}").unwrap();
            } else {
                output.push_str("  ");
            }
            if i % 2 == 1 {
                output.push(' ');
            }
        }
        output.push(' ');
        output.extend(row.iter().map(|&v| {
            if (32..127).contains(&v) {
                v as char
            } else {
                '.'
            }
        }));
        output.push('\n');
    }
    output
}
