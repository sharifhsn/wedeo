//! Ogg packet-copy seeks retain the preroll of the physical page chosen by
//! libavformat/oggdec.c. Playback seeks separately trim to the sample.
use super::*;

impl Reader {
    pub(super) fn copy_seek(&mut self, movie_us: i64) -> Result<bool> {
        let [track] = self.header.tracks.as_slice() else {
            return Ok(false);
        };
        let seekable = self.src.is_seekable();
        if !seekable && !self.unread {
            return Ok(false);
        }
        let tick = rescale_q(movie_us, TIME_BASE_Q, track.time_base);
        let codec = track.codec_id;
        let rate = i64::from(track.time_base.den);
        self.unread = false;
        if let Some(window) = self.seek_window.take() {
            return self.seek_forward(tick, codec, &window);
        }
        if seekable && codec == CodecId::Flac && self.seek_flac_page(tick)? {
            return Ok(true);
        }
        // A forward input has no final length for a byte-position search.
        // Walk complete pages, retaining only the anchor and its lookahead.
        let mut bisected = seekable && self.position_before(tick, rate, codec == CodecId::Opus)?;
        let mut anchor = VecDeque::new();
        loop {
            if let Some(first) = self.pending.front_mut() {
                // Opus and Vorbis reconstruct a page start by subtracting its
                // coded duration from its granule. A trimmed EOS granule cannot
                // independently anchor that page after a demuxer reset.
                let state = self.tracks.values().next().unwrap();
                let unanchored_eos = codec != CodecId::Flac && state.eos;
                // vorbis_packet resets the overlap history when starting on
                // a new page. Its first packet can change duration while the
                // second packet's timestamp stays anchored to the granule.
                let mut duration = first.duration;
                if !state.eos
                    && let Some(mut clock) = state.clock.clone()
                {
                    clock.reset();
                    duration = clock.duration(first.data.data())?;
                }
                let start = first.pts.raw().saturating_add(first.duration - duration);
                if start > tick || unanchored_eos {
                    if !anchor.is_empty() {
                        break;
                    }
                    if bisected {
                        // A long page may span the whole bisection preroll.
                        self.rewind()?;
                        bisected = false;
                        continue;
                    }
                }
                first.duration = duration;
                first.pts = Timestamp::new(start);
                first.dts = first.pts;
                anchor = std::mem::take(&mut self.pending);
            }
            if !self.page()? {
                break;
            }
        }
        anchor.append(&mut self.pending);
        if !seekable && self.tracks.values().all(|t| t.eos) {
            let end = anchor
                .back()
                .and_then(|p| super::super::ogg_chain::presented_end(p, codec))
                .unwrap_or(0);
            self.header.tracks[0].duration = end;
            self.header.duration =
                Some(rescale_q(end, self.header.tracks[0].time_base, TIME_BASE_Q));
        }
        self.pending = anchor;
        Ok(true)
    }

    fn seek_flac_page(&mut self, tick: i64) -> Result<bool> {
        let Some(size) = self.src.size_hint() else {
            return Ok(false);
        };
        self.rewind()?;
        while self.pending.is_empty() {
            if !self.page()? {
                return Ok(true);
            }
        }
        let first = self.pending.front().unwrap();
        let Some(pos) = first.pos else {
            return Ok(false);
        };
        let serial = *self.tracks.keys().next().unwrap();
        let low = Anchor {
            pos,
            pts: first.pts.raw(),
        };
        if tick <= low.pts {
            return Ok(true);
        }
        let Some(anchor) = self.find_flac_anchor(size, serial, low, tick)? else {
            return Ok(false);
        };
        self.src.seek_abs(anchor.pos).map_err(bad)?;
        self.reset_at_page(serial, anchor.pts);
        Ok(true)
    }
}

#[derive(Clone, Copy)]
struct Anchor {
    pos: u64,
    pts: i64,
}

const PAGE_MAX: u64 = super::super::ogg_chain::MAX_PAGE_BYTES as u64;

impl Reader {
    // From the middle of a page, locate the next complete CRC-checked page.
    // Two maximum page lengths cover the suffix and the next complete page.
    fn capture(&mut self, start: u64, size: u64, serial: u32) -> Result<Option<u64>> {
        self.src.seek_abs(start).map_err(bad)?;
        let mut bytes = vec![0; (size - start).min(2 * PAGE_MAX) as usize];
        self.src.read_exact(&mut bytes).map_err(bad)?;
        Ok(bytes.windows(5).enumerate().find_map(|(at, magic)| {
            let page = &bytes[at..];
            (magic == b"OggS\0"
                && page.get(14..18) == Some(&serial.to_le_bytes())
                && checked_page_size(page).is_some())
            .then_some(start + at as u64)
        }))
    }

    // In Ogg FLAC the last completed packet on a page supplies the timestamp
    // for the next packet. Replay the same lacing and continuation state as
    // normal demuxing, including packets which span several maximum-size pages.
    fn flac_probe(
        &mut self,
        start: u64,
        size: u64,
        serial: u32,
        first: Anchor,
        last: bool,
    ) -> Result<Option<Anchor>> {
        let offset = if start <= first.pos {
            first.pos
        } else if let Some(pos) = self.capture(start, size, serial)? {
            pos
        } else {
            return Ok(None);
        };
        self.src.seek_abs(offset).map_err(bad)?;
        self.reset_at_page(serial, 0);
        let mut pts = (offset == first.pos).then_some(first.pts);
        let mut found = None;
        while let RecvStatus::Ready(pkt) = self.read_packet()? {
            if let (Some(pts), Some(pos)) = (pts.take(), pkt.pos) {
                found = Some(Anchor { pos, pts });
                if !last {
                    break;
                }
            }
            pts = pkt.side_data.iter().find_map(|side| match side {
                SideData::OggPage {
                    end_granule: Some(gp),
                } => i64::try_from(*gp).ok(),
                _ => None,
            });
        }
        Ok(found)
    }

    // ff_gen_search interpolates byte positions and bisects when a probe
    // repeats the upper bound. This can retain a whole extra page of preroll.
    fn find_flac_anchor(
        &mut self,
        size: u64,
        serial: u32,
        first: Anchor,
        tick: i64,
    ) -> Result<Option<Anchor>> {
        let mut low = first;
        let mut span = PAGE_MAX * 2;
        let mut high = loop {
            let start = size.saturating_sub(span).max(first.pos);
            if let Some(hit) = self.flac_probe(start, size, serial, first, true)? {
                break hit;
            }
            if start == first.pos {
                return Ok(None);
            }
            span = span.saturating_mul(2);
        };
        if high.pts <= tick {
            return Ok(Some(high));
        }
        let mut limit = high.pos;
        let mut repeats = 0;
        while low.pos < limit && low.pts < tick && tick < high.pts {
            let start = match repeats {
                0 => {
                    let span = i128::from(high.pts) - i128::from(low.pts);
                    let ratio =
                        (i128::from(tick) - i128::from(low.pts)) * i128::from(high.pos - low.pos);
                    (low.pos + ((ratio + span / 2) / span) as u64).saturating_sub(high.pos - limit)
                }
                1 => low.pos.midpoint(limit),
                _ => low.pos,
            }
            .clamp(low.pos + 1, limit);
            let Some(hit) = self.flac_probe(start, size, serial, first, false)? else {
                return Ok(None);
            };
            if hit.pos <= low.pos || hit.pos > high.pos || hit.pts < low.pts || hit.pts > high.pts {
                return Ok(None);
            }
            repeats = if hit.pos == high.pos { repeats + 1 } else { 0 };
            if tick <= hit.pts {
                limit = start - 1;
                high = hit;
            }
            if tick >= hit.pts {
                low = hit;
            }
        }
        Ok(Some(low))
    }
}
